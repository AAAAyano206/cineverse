"""Short calibrated camera moves over disjoint, local 3DRealCar development views."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import time

import rgbd187 as rgbd  # Sets native thread limits before loading NumPy and OpenCV.
import cv2
import numpy as np

cv2.ocl.setUseOpenCL(False)
PUBLIC = rgbd.ROOT / "research/338"
LOCAL = rgbd.ROOT / ".local/b338"
W, H, FPS = 1280, 720, 24
# key, frames, principal framing point and field width at half source size,
# camera-centre displacement in the levelled optical frame (right, down, forward), metres.
SHOTS = [
    ("00195", 48, (539, 326), 748, (0.210, -0.012, 0.180)),
    ("00144", 40, (655, 350), 494, (0.254, -0.010, 0.046)),
    ("00091", 56, (526, 366), 768, (0.180, -0.024, 0.155)),
]
# Hand-aligned visibility boundaries (half-size pixel edges). Geometry within
# each surface comes from depth, not the silhouette. Never used for evaluation.
EDGES = {
    "00195": [
        (259,398),(266,383),(261,365),(261,352),(264,344),(264,334),(270,330),
        (321,311),(352,284),(382,259),(403,249),(417,245),(416,239),(423,236),
        (434,238),(467,228),(506,218),(548,212),(590,208),(612,208),(630,210),
        (649,214),(675,222),(714,237),(738,235),(791,234),(816,236),(835,241),
        (841,250),(845,263),(852,271),(851,289),(847,307),(832,320),(827,337),
        (818,351),(807,359),(794,362),(780,361),(761,353),(750,352),(736,349),
        (540,410),(521,425),(511,426),(509,438),(501,454),(486,466),(468,473),
        (454,474),(439,471),(424,463),(413,454),(409,465),(401,458),(372,459),
        (327,465),(307,462),(283,453),(271,443),(262,422),
    ],
    "00144": [
        (161,357),(166,342),(172,335),(217,321),(263,286),(296,267),(338,251),
        (339,244),(350,242),(356,244),(397,236),(452,228),(495,224),(519,224),
        (539,227),(566,235),(651,267),(677,263),(759,265),(812,270),(849,278),
        (864,286),(875,299),(882,317),(889,328),(889,353),(883,371),(873,387),
        (850,399),(813,406),(803,404),(794,429),(783,442),(761,451),(737,454),
        (712,450),(696,443),(683,431),(672,414),(665,435),(658,421),(642,421),
        (380,441),(357,448),(347,438),(339,456),(326,470),(310,478),(287,481),
        (270,477),(254,468),(247,458),(233,462),(227,447),(181,440),(170,433),
        (160,407),(164,393),
    ],
    "00091": [
        (215,319),(220,310),(225,304),(239,298),(257,276),(276,256),(291,245),
        (313,236),(352,229),(406,221),(453,215),(493,211),(510,211),(533,214),
        (555,222),(591,238),(609,247),(621,246),(626,255),(641,264),(656,269),
        (705,272),(751,278),(789,285),(818,294),(834,303),(846,316),(863,340),
        (878,356),(875,386),(875,444),(851,444),(841,454),(817,468),(797,475),
        (785,485),(746,498),(701,512),(625,517),(614,510),(603,528),(588,538),
        (563,544),(549,542),(528,534),(506,518),(494,505),(485,489),(472,491),
        (465,467),(314,427),(300,437),(277,444),(264,442),(253,435),(242,417),
        (236,390),(227,380),(219,361),
    ],
}


def grow_nearest(field, support):
    """Extend known samples to the opposite side of a visibility boundary."""
    dist, labels = cv2.distanceTransformWithLabels(
        (~support).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    values = np.empty((int(labels.max()) + 1, *field.shape[2:]), field.dtype)
    values[labels[support]] = field[support]
    return values[labels], dist


def smooth(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma)


def road_extension(half, gap, previous, key):
    # Carry painted lines along their measured image direction, into the
    # newly visible sliver only. Other hidden areas keep the nearest support.
    slope = {"00144": -.12, "00195": -.11, "00091": -.095}[key]
    y, x = np.indices(gap.shape, np.float32)
    sy = y + (x - 480) * slope
    blocked = cv2.remap(gap, x, sy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    blocked = cv2.dilate(blocked, np.ones((5, 5), np.uint8)) > 0
    left = np.maximum.accumulate(np.where(blocked, -1000, x), axis=1)
    right = np.minimum.accumulate(np.where(blocked, 2000, x)[:, ::-1], axis=1)[:, ::-1]
    u = np.where(x-left < right-x, left, right)
    v = y + (u - 480) * slope
    extended = cv2.remap(half, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    weight = np.clip((66 - np.abs(u - x)) / 18, 0, 1) * np.clip((336 - sy) / 36, 0, 1)
    dy = y - (x - 480) * slope
    weight = cv2.remap(weight, x, dy, cv2.INTER_LINEAR)
    extended = cv2.remap(extended, x, dy, cv2.INTER_LINEAR)
    return cv2.blendLinear(extended, previous, weight, 1 - weight)


def surfaces(cam, color):
    edge = np.asarray(EDGES[cam.key], np.int32) * 2
    mask = cv2.fillPoly(np.zeros(color.shape[:2], np.uint8), [edge], 255, cv2.LINE_AA)
    if cam.key == "00195":
        # Keep the white road marking out of the sharp rear glass silhouette.
        area = mask[494:618, 660:821]
        area[:] = cv2.erode(area, np.ones((5, 5), np.uint8))
    # 256 x 192 depth samples are pixel centred, with exactly 7.5 colour pixels per sample.
    small = cv2.resize(mask, (256, 192), interpolation=cv2.INTER_AREA)
    inside = cv2.erode(small, np.ones((7, 7), np.uint8)) > 220
    outside = cv2.dilate(small, np.ones((7, 7), np.uint8)) < 24
    valid = (cam.depth > 1.0) & (cam.depth < 26.0)
    inverse = 1.0 / np.clip(cam.depth, 1.0, 26.0)
    fg_ok = inside & valid & (cam.conf > 0) & (cam.depth < 6.0)
    fg, _ = grow_nearest(cv2.medianBlur(inverse, 5), fg_ok)
    fg = smooth(fg, 3.2)

    # At disocclusions, constrain the support plane by the observed camera height.
    up = (rgbd.GRID @ np.linalg.inv(cam.K).T) @ cam.R[1]
    height = np.median((-up * cam.depth)[(rgbd.Y > 149) & valid & (cam.conf > 0)])
    ground = np.clip(-up / height, 1 / 24, 1.0).astype(np.float32)
    observed = outside & valid & (cam.conf > 0)
    bg, dist = grow_nearest(inverse, observed)
    blend = np.clip(1.0 - dist / 12, 0, 1) * np.clip(ground * 7, .2, .88)
    bg = smooth(ground + blend * (bg - ground), 2.4)
    # Tyre contact is a continuous join. At the bottom of each tyre, the
    # independently extended depth fields must coincide with the observed road.
    x0, y0, x1, y1 = {"00195": (465, 475, 795, 362), "00144": (286, 481, 736, 454),
                      "00091": (272, 444, 557, 545)}[cam.key]
    tyre_base = y0 + np.clip(((rgbd.X + .5)*3.75 - x0)/(x1-x0), 0, 1) * (y1-y0)
    contact = np.clip(((rgbd.Y + .5)*3.75 - tyre_base + 62) / 46, 0, 1).astype(np.float32)
    contact = contact * contact * (3 - 2 * contact)
    fg = fg + contact * (bg - fg)
    # Keep real road texture and extend only a narrow, otherwise unseen margin.
    half = cv2.resize(color, (960, 720), interpolation=cv2.INTER_AREA)
    gap = cv2.resize(mask, (960, 720), interpolation=cv2.INTER_AREA)
    extended, _ = grow_nearest(half, cv2.dilate(gap, np.ones((7, 7), np.uint8)) == 0)
    extended = road_extension(half, gap, smooth(extended, 1.5), cam.key)
    extension = cv2.resize(extended, (1920, 1440))
    background = color.copy()
    missing = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0
    replace = (1 - cv2.resize(contact, (1920, 1440))) * missing
    background = cv2.blendLinear(extension, color, replace, 1 - replace)
    # Reduce the visibility of distant road furniture, preserving the contact patch.
    blur = np.clip((.27 - bg) * 5.0, .0, .90)
    blur = cv2.resize(blur, (1920, 1440))[:, :, None]
    background = cv2.convertScaleAbs(background + blur * (
        smooth(background, 3.5).astype(np.float32) - background))
    return fg, bg, smooth(mask, 1.4), background, float(height)


def calibration(cam, center, width):
    roll = np.arctan2(cam.R[1, 0], -cam.R[1, 1])
    c, s = np.cos(roll), np.sin(roll)
    level = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    k = cam.K.copy()
    k[:2, 2] += .5
    k[:2] *= 7.5
    k[:2, 2] -= .5
    # A shifted image gate; keep the optical axis and roll independent of the crop.
    middle = np.array([W / 2 - .5, H / 2 - .5])
    kt = k.copy()
    kt[:2, :2] *= W / (2 * width)
    shift = (np.array(center) * 2 - .5 - k[:2, 2]) / np.diag(k)[:2]
    kt[:2, 2] = middle - np.diag(kt)[:2] * (level[:2, :2].T @ shift)
    return k, kt, level


def rays(kt, level):
    # A regular 4-pixel inverse-warp grid. Interpolate displacements only.
    y, x = np.indices((H // 4 + 2, W // 4 + 2), np.float32)
    grid = np.stack([x * 4 - 2.5, y * 4 - 2.5, np.ones_like(x)], axis=-1)
    return (grid @ np.linalg.inv(kt).T @ level.T)[:, :, :2].astype(np.float32)


def inverse_map(ray, k, offset, inv_z):
    """Intersect a virtual ray with z(u,v) in the source camera, in metres."""
    f = np.diag(k)[:2].astype(np.float32)
    origin = ray * f + k[:2, 2].astype(np.float32)
    delta = (offset[:2].astype(np.float32) - ray * np.float32(offset[2])) * f
    uv = origin
    for _ in range(4):
        disparity = cv2.remap(inv_z, (uv + .5) / 7.5 - .5, None,
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        uv = origin + delta * disparity[:, :, None]
    if (np.min(uv) < 3 or np.max(uv[:, :, 0]) > 1916 or np.max(uv[:, :, 1]) > 1436):
        raise ValueError("insufficient image-gate margin")
    return cv2.resize(uv, (W + 8, H + 8), interpolation=cv2.INTER_LINEAR)[4:-4, 4:-4]


def control(cam, k, kt, level, travel, ray, fg, bg, alpha):
    xyz = rgbd.unproject(cam)
    back = rgbd.project(cam, xyz)
    err = np.max(np.abs(back[:, :, :2] - rgbd.GRID[:, :, :2])) * 7.5
    uv = ray * np.diag(k)[:2] + k[:2, 2]
    small = ((uv + .5) / 7.5 - .5).astype(np.float32)
    body = cv2.remap(alpha, uv.astype(np.float32), None, cv2.INTER_LINEAR) > 128
    inv = np.where(body, cv2.remap(fg, small, None, cv2.INTER_LINEAR),
                   cv2.remap(bg, small, None, cv2.INTER_LINEAR))
    near, far = np.percentile(1 / inv, [10, 90])
    # Matched rays at two depths separate because the camera physically translates.
    def track(z):
        p = np.array([0., 0., z])
        def position(factor):
            projected = kt @ (level.T @ (p - factor * travel))
            return projected[:2] / projected[2]
        return position(.5) - position(-.5)
    separation = np.linalg.norm(track(near) - track(far))
    if err >= .01 or separation < 4:
        raise ValueError("control rejected")
    return dict(source_closure_px=float(err), z10_z90_m=[near, far],
                matched_ray_difference_px=separation, single_plane_difference_px=0.,
                baseline_m=np.linalg.norm(travel), start_world_m=cam.t-cam.R@travel*.5,
                end_world_m=cam.t+cam.R@travel*.5, K=kt, R=cam.R@level)


def positions(count):
    t = np.linspace(0., 1., count)
    return t - .5 - .29 * np.sin(2 * np.pi * t) / (2 * np.pi)


def frames(shot, records):
    key, count, center, width, path = shot
    if key not in rgbd.DEV:
        raise ValueError("development views only")
    cam = rgbd.load(key)
    color = rgbd.image(f"frame_{key}.jpg", cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    # Gentle fixed contrast curve. No tone adaptation from one frame to another.
    v = np.arange(256, dtype=np.float32) / 255
    lut = np.clip(255 * (.012 + .966 * v + .034 * np.sin((v - .49) * np.pi * 2)), 0, 255)
    color = cv2.LUT(color, np.rint(lut).astype(np.uint8))
    fg, bg, alpha, background, height = surfaces(cam, color)
    k, kt, level = calibration(cam, center, width)
    ray = rays(kt, level)
    travel = level @ path
    records.append(dict(key=key, count=count, ground_height_m=height,
                        **control(cam, k, kt, level, travel, ray, fg, bg, alpha)))
    for amount in positions(count):
        offset = amount * travel
        near = inverse_map(ray, k, offset, fg)
        far = inverse_map(ray, k, offset, bg)
        surface = cv2.remap(color, near, None, cv2.INTER_CUBIC)
        support = cv2.remap(background, far, None, cv2.INTER_LINEAR)
        opacity = cv2.remap(alpha, near, None, cv2.INTER_LINEAR).astype(np.float32) / 255
        yield cv2.blendLinear(surface, support, opacity, 1 - opacity)


def decode(path):
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(path), "-filter_threads", "1",
           "-f", "framemd5", "-threads", "1", "-"]
    raw = subprocess.check_output(cmd)
    hashes = [row.split(b",")[-1].strip() for row in raw.splitlines() if not row.startswith(b"#")]
    if len(set(hashes)) != len(hashes) or len(hashes) != sum(s[1] for s in SHOTS):
        raise ValueError("repeated or missing video frame")
    return hashlib.sha256(b"".join(hashes)).hexdigest()


def render(path):
    records = []
    args = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-threads", "1", "-f", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-framerate", str(FPS), "-i", "pipe:0",
            "-filter_threads", "1", "-vf", "scale=out_color_matrix=bt709,format=yuv420p",
            "-an", "-c:v", "libx264", "-threads", "1", "-x264-params", "lookahead-threads=1",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-crf", "15", "-preset", "veryfast", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        try:
            for shot in SHOTS:
                for frame in frames(shot, records):
                    encoder.stdin.write(memoryview(frame))
        finally:
            encoder.stdin.close()
    if encoder.returncode:
        raise RuntimeError("video encode failed")
    return dict(shots=records, mp4_sha256=rgbd.sha(path), bytes=path.stat().st_size,
                decoded_sha256=decode(path), frame_count=sum(s[1] for s in SHOTS),
                fps=FPS, width=W, height=H)


def inputs():
    files = [rgbd.SPLIT, Path(rgbd.__file__), rgbd.ROOT / "tools/source187.py",
             PUBLIC / "protocol.md"]
    for key, *_ in SHOTS:
        if key not in rgbd.DEV:
            raise ValueError("forbidden source")
        files.extend(rgbd.BASE / fmt.format(key) for fmt in
                     ("frame_{}.jpg", "frame_{}.json", "depth_{}.png", "conf_{}.png"))
    return {str(p.relative_to(rgbd.ROOT)): rgbd.sha(p) for p in files}


def run(name):
    LOCAL.mkdir(exist_ok=True)
    source = name.removesuffix("-replay")
    if source == "repair" and not (PUBLIC / "repair.md").exists():
        raise ValueError("repair requires a recorded defect and changed variable")
    frozen = dict(inputs=inputs(), script=rgbd.sha(__file__), shots=SHOTS)
    if name != source:
        prev = json.loads((LOCAL / f"{source}-reserve.json").read_bytes())
        if json.loads(json.dumps(frozen)) != prev["frozen"]:
            raise ValueError("replay parameters changed")
    start = time.monotonic()
    rgbd.write(LOCAL / f"{name}-reserve.json", dict(utc=time.time(), frozen=frozen))
    path = LOCAL / f"{name}.mp4"
    try:
        result = render(path)
        if name != source:
            prior = json.loads((LOCAL / f"{source}-result.json").read_bytes())
            if prior != json.loads(json.dumps(result, default=lambda x: x.tolist())):
                raise ValueError("replay mismatch")
        rgbd.write(LOCAL / f"{name}-result.json", result)
    except Exception as exc:
        rgbd.write(LOCAL / f"{name}-time.json", dict(ok=False, seconds=time.monotonic()-start,
                                                     error=type(exc).__name__))
        raise
    rgbd.write(LOCAL / f"{name}-time.json", dict(ok=True, seconds=time.monotonic()-start))
    print(path, result["mp4_sha256"], round(time.monotonic()-start, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=["trial", "trial-replay", "repair", "repair-replay"])
    run(parser.parse_args().run)
