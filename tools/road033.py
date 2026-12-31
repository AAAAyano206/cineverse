"""Deterministic CPU road environment with the cloud011 pinhole camera layout."""
import ctypes as C
from hashlib import sha256
from operator import index
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
import weakref

import numpy as np


def _camera_array(cam):
    cam = np.ascontiguousarray(cam, dtype=np.float64)
    if cam.shape != (15,) or not np.isfinite(cam).all() or cam[12] <= 0:
        raise ValueError('expected cloud011 camera with a positive focal length')
    return cam


class Scene:
    """Road along +X, centre Y=0, road surface Z=0. Size is (width, height)."""

    def __init__(self, scratch: Path, size=(1024, 576)):
        self.width, self.height = map(index, size)
        if min(self.width, self.height) < 1:
            raise ValueError('width and height must be positive')

        source = Path(__file__).with_suffix('.cpp')
        build_key = sha256(source.read_bytes()).hexdigest()[:16]
        scratch = Path(scratch).resolve()
        scratch.mkdir(parents=True, exist_ok=True)
        library = scratch / f'road033-{build_key}.so'
        if not library.is_file():
            with NamedTemporaryFile(dir=scratch, suffix='.so', delete=False) as temporary:
                compiled = Path(temporary.name)
            try:
                subprocess.run(
                    ['c++', '-std=c++17', '-O3', '-fPIC', '-shared', str(source),
                     '-o', str(compiled)], check=True)
                compiled.replace(library)
            finally:
                compiled.unlink(missing_ok=True)

        self._library = C.CDLL(str(library))
        self._library.road033_create.argtypes = []
        self._library.road033_create.restype = C.c_void_p
        self._library.road033_destroy.argtypes = [C.c_void_p]
        self._library.road033_destroy.restype = None
        self._library.road033_render.argtypes = [
            C.c_void_p, C.c_void_p, C.c_int, C.c_int, C.c_bool, C.c_void_p,
        ]
        self._library.road033_render.restype = None
        self._scene = self._library.road033_create()
        if not self._scene:
            raise MemoryError('could not create road environment')
        self._close = weakref.finalize(self, self._library.road033_destroy, self._scene)

    def render(self, cam, detail=True):
        """Render one BGR uint8 frame. Flat control omits wet-asphalt texture and reflections."""
        cam = _camera_array(cam)
        output = np.empty((self.height, self.width, 3), np.uint8)
        self._library.road033_render(
            self._scene, cam.ctypes.data, self.width, self.height, bool(detail),
            output.ctypes.data)
        return output


def _ramp_height(s, entry, grade):
    return np.where(s < entry, grade * s**2 / (2 * entry), grade * (s - entry / 2))


def _divide(numerator, denominator):
    out = np.full(np.shape(denominator), np.inf)
    return np.divide(numerator, denominator, out=out, where=np.abs(denominator) > 1e-10)


def _ramp_hit(rays, eye, bounds, entry, grade):
    """Intersect pinhole rays with the exact curved entry, tangent deck, and side plates."""
    x0, x1, y0, y1 = bounds
    dx, dy, dz = rays
    ex, ey, ez = eye
    offset, length = ex - x0, x1 - x0
    depth = np.full(dx.shape, 1e6)
    face = np.zeros(dx.shape, np.uint8)

    def hit(t, inside, surface):
        closer = inside & (t > .01) & (t < depth)
        depth[closer] = t[closer]
        face[closer] = surface

    def deck(t, minimum, maximum):
        finite = np.where(np.isfinite(t), t, -1e5)
        s = offset + finite * dx
        y = ey + finite * dy
        hit(t, (s >= minimum) & (s <= maximum) & (y >= y0) & (y <= y1), 1)

    k = grade / (2 * entry)
    a = k * dx**2
    b = 2 * k * offset * dx - dz
    c = k * offset**2 - ez
    discriminant = b**2 - 4 * a * c
    q = -.5 * (b + np.copysign(np.sqrt(np.maximum(discriminant, 0)), b))
    deck(np.where(discriminant >= 0, _divide(q, a), np.inf), 0, entry)
    deck(np.where(discriminant >= 0, _divide(c, q), np.inf), 0, entry)
    deck(_divide(grade * (offset - entry / 2) - ez, dz - grade * dx), entry, length)

    for y, side in ((y0, 2), (y1, 3)):
        t = _divide(y - ey, dy)
        finite = np.where(np.isfinite(t), t, -1e5)
        s, z = offset + finite * dx, ez + finite * dz
        hit(t, (s >= 0) & (s <= length) & (z >= 0) & (z <= _ramp_height(s, entry, grade)), side)

    t = _divide(x1 - ex, dx)
    finite = np.where(np.isfinite(t), t, -1e5)
    y, z = ey + finite * dy, ez + finite * dz
    hit(t, (y >= y0) & (y <= y1) & (z >= 0) & (z <= _ramp_height(length, entry, grade)), 4)
    return depth, face


def _ramp_colour(x, y, z, face, bounds, entry, grade):
    """Display-space BGR colours for painted steel, textured deck, and endplate."""
    x0, x1, y0, y1 = bounds
    s = x - x0
    length = x1 - x0
    height = _ramp_height(s, entry, grade)
    surface = np.stack([s, (y - y0) + z], axis=-1)
    coarse = np.sin(surface @ [72.1, 39.7] + 2.1 * np.sin(surface @ [23.7, -58.6]))
    fine = np.sin(surface @ [570.3, -628.9] + 2.4 * np.sin(surface @ [-319.0, 422.8]))
    oxide = np.clip(.37 + .28 * np.sin(15.1 * s + 23.9 * z) + .14 * coarse, 0, 1)
    charcoal = np.array([58., 56., 51.])
    yellow = np.array([43., 137., 174.])
    stripe = np.clip((np.abs(np.remainder((s - .65 * z) / .36 + .5, 1) - .5) - .221) * 21, 0, 1)
    dark_flange = (z < .033) | (height - z < .025)
    side_paint = np.where(dark_flange[..., None], charcoal, charcoal + stripe[..., None] * (yellow - charcoal))
    sided_light = np.where(face == 3, .89, .69) - .30 * np.clip((.064 - z) / .066, 0, 1)
    panels = side_paint * sided_light[..., None]
    seam = np.abs(np.remainder(s + .143, .305) - .1525) < .0055
    panels *= np.where(seam, .72, 1)[..., None]
    rim = ((height - z >= .025) & (height - z < .030)) | ((z > .033) & (z < .038))
    panels += rim[..., None] * np.array([19., 18., 15.])
    stud = ((np.remainder(s + .14, .279) - .1395)**2 + (height - z - .051)**2) < .0062**2
    panels = np.where(stud[..., None], [124., 123., 110.], panels)

    rib = np.abs(np.remainder(s + .0505, .101) - .0505)
    relief = (np.clip(1 - rib / .006, 0, 1) - np.clip(1 - np.abs(rib - .007) / .003, 0, 1) * .35)
    edge = np.minimum(y - y0, y1 - y)
    top = np.where((edge < .028)[..., None], [.58, .79, .86] * yellow, [75., 73., 68.])
    top += (relief * 14 - .9 * oxide)[..., None]
    top *= (.94 + .11 * np.minimum(s / entry, 1))[..., None]

    rear_inset = np.minimum(y - y0, y1 - y) < .037
    back = np.where(rear_inset[..., None], [.51, .60, .62] * yellow, [52., 50., 45.])
    handles = (((np.abs(y - (y0 + y1) * .5) - .195) / .083)**2 + ((z - .24) / .017)**2) < 1
    back = np.where(handles[..., None], [30., 29., 28.], back)
    colour = np.where((face == 1)[..., None], top, np.where((face == 4)[..., None], back, panels))
    local = (3.0 * coarse + 2.4 * fine - 6.7 * oxide + .29 * (x - x1))[..., None]
    return np.clip(colour + local, 0, 255)


def ramp(frame, cam, trigger):
    """Composite the motion029 ramp and return BGR plus float32 camera-axis depth."""
    image = np.asarray(frame)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('expected a uint8 BGR frame')
    cam = _camera_array(cam)
    output = image.copy()
    depth = np.full(image.shape[:2], 1e6, np.float32)
    if trigger is None:
        return output, depth

    bounds = [float(trigger[k]) for k in ('x0', 'x1', 'y0', 'y1')]
    x0, x1, y0, y1 = bounds
    entry, grade = float(trigger['entry_length']), float(trigger['grade'])
    if not np.isfinite([*bounds, entry, grade]).all() or not (0 < entry <= x1 - x0 and y0 < y1 and grade > 0):
        raise ValueError('invalid ramp geometry')
    height = float(_ramp_height(x1 - x0, entry, grade))
    eye, right, down, forward = cam[:12].reshape(4, 3)
    f, cx, cy = cam[12:]
    h, w = image.shape[:2]
    shadow_padding = .53
    corners = np.array([[x, y, z] for x in (x0 - shadow_padding, x1 + shadow_padding)
                        for y in (y0 - shadow_padding, y1 + shadow_padding) for z in (0, height)])
    rel = corners - eye
    axis = rel @ forward
    if np.max(axis) <= .01:
        return output, depth
    if np.min(axis) > .01:
        xs, ys = f * (rel @ right) / axis + cx, f * (rel @ down) / axis + cy
        left, top = np.maximum(0, np.floor([xs.min() - 1, ys.min() - 1]).astype(int))
        stop, bottom = np.minimum([w, h], np.ceil([xs.max() + 2, ys.max() + 2]).astype(int))
    else:
        left, top, stop, bottom = 0, 0, w, h
    if left >= stop or top >= bottom:
        return output, depth

    v, u = np.ogrid[top:bottom, left:stop]
    rays = (forward[:, None, None]
            + right[:, None, None] * ((u - cx) / f)
            + down[:, None, None] * ((v - cy) / f))
    base = image[top:bottom, left:stop].astype(np.float32)
    ground = _divide(-eye[2], rays[2])
    finite = np.where(np.isfinite(ground), ground, -1e5)
    gx, gy = eye[0] + rays[0] * finite, eye[1] + rays[1] * finite
    gap_x = np.maximum(0, np.maximum(x0 - gx, gx - x1))
    gap_y = np.maximum(0, np.maximum(y0 - gy, gy - y1))
    shadow_x = np.maximum(0, np.maximum(x0 + .052 - gx, gx - x1 - .052))
    shadow_y = np.maximum(0, np.maximum(y0 + .075 - gy, gy - y1 - .075))
    cast_h = _ramp_height(np.clip(gx - x0, 0, x1 - x0), entry, grade)
    footing = .32 * np.exp(-213 * (gap_x**2 + gap_y**2))
    diffuse = .26 * np.exp(-58 * (shadow_x**2 + shadow_y**2)) * (.32 + .68 * cast_h / height)
    base *= (1 - np.where(ground > .01, footing + diffuse, 0))[..., None]
    center_depth, _ = _ramp_hit(rays, eye, bounds, entry, grade)
    sum_colour = np.zeros_like(base)
    covered_depth = np.full(center_depth.shape, 1e6)
    for sy, sx in ((-.25, -.25), (-.25, .25), (.25, -.25), (.25, .25)):
        sample_rays = rays + ((sx * right + sy * down) / f)[:, None, None]
        hit, surface = _ramp_hit(sample_rays, eye, bounds, entry, grade)
        covered_depth = np.minimum(covered_depth, hit)
        valid = surface != 0
        sample = base.copy()
        if valid.any():
            px, py, pz = eye[:, None] + sample_rays[:, valid] * hit[valid]
            sample[valid] = _ramp_colour(px, py, pz, surface[valid], bounds, entry, grade)
        sum_colour += sample
    output[top:bottom, left:stop] = (sum_colour * .25 + .5).astype(np.uint8)
    depth[top:bottom, left:stop] = np.where(center_depth < 1e6, center_depth, covered_depth)
    return output, depth
