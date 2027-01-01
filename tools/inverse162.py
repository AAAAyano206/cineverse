"""Single-threaded 3D wheel-pose audit for Cineverse 336, rounds 162–186."""
import argparse
import hashlib
import json
import math
import os
import re
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS",
                 "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import cv2
import numpy as np

from shell007 import AXLES, FRONT, observed

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "research/336/pose"
PRIVATE = ROOT / ".local/b336/pose"
DEFAULT_OLD = ROOT / ".local/006/screening/Cineverse-Rainline.mp4"
DEFAULT_NEW = ROOT / ".local/010/screening/Cineverse-Rainline-010.mp4"
GAUGE = ROOT / "research/007/measurements.json"
FRAMES = tuple(range(40, 76))
ANCHORS = tuple(f for f in AXLES if f in FRAMES)
HOLDOUT = (64, 72)
DEVELOP = tuple(f for f in ANCHORS if f not in HOLDOUT)
FOUR = tuple(range(48, 76))
FOCALS = (700, 1000, 1400, 1900)
OFFSETS = ((80, 45), (80, -45), (-80, 45), (-80, -45))
WIDTHS = (.48, .56, .64)
SIZE = (1344, 768)
VOL_MIN = np.array([-.56, -.235, -.04])
VOL_MAX = np.array([.56, .235, .24])
EXPECTED = ("921facbd2bcbab748972dfc2d2da07b5283c7558a643c6e09f2517f655713eaa",
            "cfbf091055a3429fd820809b546a4ea49ff2b5e5e82004f632aac3209e566d40")


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def write_new(path, value):
    with path.open("x", encoding="utf-8") as handle:
        handle.write(dump(value))
        handle.flush()
        os.fsync(handle.fileno())


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6) if math.isfinite(value) else None
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    return value


def intrinsics(focal=1000, offset=(0, 0)):
    return np.array([[focal, 0., 671.5 + offset[0]], [0., focal, 383.5 + offset[1]], [0., 0., 1.]])


def geometry(width=.56, travel=0., taper=0.):
    return np.array([[-.5, -(width-taper)/2, travel], [.5, -(width+taper)/2, -travel],
                     [-.5, (width-taper)/2, -travel], [.5, (width+taper)/2, travel]])


def project(obj, pose, camera):
    r, t = pose[:2]
    image = cv2.projectPoints(obj, r, t, camera, None)[0].reshape(-1, 2)
    depth = (obj @ cv2.Rodrigues(r)[0].T + t.reshape(1, 3))[:, 2]
    return image, depth


def residual(pred, obs):
    return np.linalg.norm(pred-obs, axis=1)


def rms(pred, obs):
    return float(np.sqrt(np.mean(residual(pred, obs)**2)))


def branches(obj, obs, camera, planar=True):
    solutions = []
    flags = [cv2.SOLVEPNP_SQPNP]
    if planar:
        flags.insert(0, cv2.SOLVEPNP_IPPE)
    for flag in flags:
        _, rotations, translations, _ = cv2.solvePnPGeneric(obj, obs, camera, None, flags=flag)
        for r, t in zip(rotations, translations):
            if flag == cv2.SOLVEPNP_SQPNP:
                r, t = cv2.solvePnPRefineLM(obj, obs, camera, None, r, t)
            image, depth = project(obj, (r, t), camera)
            if np.isfinite(image).all() and np.all(depth > 0):
                solutions.append((r, t, rms(image, obs), "IPPE" if flag == cv2.SOLVEPNP_IPPE else "SQPNP+LM"))
    return sorted(solutions, key=lambda p: p[2])


def fit(obj, obs, camera, planar=True):
    return branches(obj, obs, camera, planar)[0]


def label_case(model, image, camera, nominal_pose):
    alternatives = branches(model, image, camera)
    if not alternatives:
        return dict(positive_depth_solution=False, rmse_px=None, apparent_view_change_deg=None)
    best = alternatives[0]
    return dict(positive_depth_solution=True, rmse_px=best[2],
                apparent_view_change_deg=degrees(view(best), view(nominal_pose)))


def normalize(vector):
    return vector/np.linalg.norm(vector)


def camera_origin(pose):
    r, t = pose[:2]
    return (-cv2.Rodrigues(r)[0].T @ t).ravel()


def view(pose):
    return normalize(camera_origin(pose))


def degrees(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(normalize(a), normalize(b)), -1, 1))))


def rotation_delta(a, b):
    ra, rb = (cv2.Rodrigues(item[0])[0] for item in (a, b))
    return float(np.degrees(np.arccos(np.clip((np.trace(ra.T @ rb)-1)/2, -1, 1))))


def nominal_points():
    return {f: observed(AXLES, f) if f in FOUR else observed(FRONT, f)[:2] for f in FRAMES}


def read_video(path, count):
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-threads", "1", "-select_streams", "v:0",
        "-show_frames", "-show_streams", "-show_entries",
        "stream=width,height,sample_aspect_ratio,r_frame_rate,time_base:frame=pts",
        "-of", "json", str(path)], timeout=15))
    stream, = probe["streams"]
    clock = [Fraction(stream["time_base"])*int(row["pts"]) for row in probe["frames"]]
    if ((stream["width"], stream["height"]) != SIZE or stream["sample_aspect_ratio"] != "1:1"
            or Fraction(stream["r_frame_rate"]) != 24 or clock != [Fraction(f, 24) for f in range(count)]):
        raise ValueError("Video dimensions or native clock changed")
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-threads", "1", "-filter_threads", "1",
        "-protocol_whitelist", "file", "-noautorotate", "-i", str(path), "-map", "0:v:0", "-an",
        "-vf", f"select='between(n,{FRAMES[0]},{FRAMES[-1]})'", "-fps_mode", "passthrough",
        "-pix_fmt", "gray", "-threads", "1", "-f", "rawvideo", "pipe:1"], timeout=25)
    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(len(FRAMES), SIZE[1], SIZE[0])
    return dict(zip(FRAMES, pixels, strict=True)), hashlib.sha256(raw).hexdigest()


def patch_match(source, target, start, expected, search=26):
    x, y = np.rint(start).astype(int)
    u, v = np.rint(expected).astype(int)
    r = 10
    pattern = source[y-r:y+r+1, x-r:x+r+1]
    window = target[v-r-search:v+r+search+1, u-r-search:u+r+search+1]
    scores = cv2.matchTemplate(window, pattern, cv2.TM_CCOEFF_NORMED)
    _, top, _, (i, j) = cv2.minMaxLoc(scores)
    ii, jj = np.meshgrid(np.arange(scores.shape[1]), np.arange(scores.shape[0]))
    next_peak = float(scores[(i-ii)**2+(j-jj)**2 >= 4**2].max())
    return np.array([u+i-search, v+j-search]), top, top-next_peak


def hub_entries(frame, points):
    groups = (("near_rear_hub", "near_front_hub"),) if frame == 40 else (
        ("upper_rear_hub", "upper_front_hub"), ("lower_rear_hub", "lower_front_hub"))
    return [points[name] for group in groups for name in group]


def register(old, new, gauge):
    result = {}
    for f in (40, 56, 60, *HOLDOUT):
        raw = hub_entries(f, gauge["006"]["frames"][str(f)]["landmarks_xy_radius_px"])
        revised = hub_entries(f, gauge["007B"]["frames"][str(f)]["landmarks_xy_radius_px"])
        source, target = [im.astype(np.float32)-cv2.GaussianBlur(im.astype(np.float32), (0, 0), 2)
                          for im in (old[f], new[f])]
        row = []
        for (x, y, radius), (ux, uy, _) in zip(raw, revised, strict=True):
            xy = np.array([x, y])
            at, score, margin = patch_match(source, target, xy, xy)
            back, reverse_score, reverse_margin = patch_match(target, source, at, xy)
            identity, identity_score, _ = patch_match(source, source, xy, xy)
            error = np.linalg.norm(back-xy)
            accepted = bool(error <= 2.5 and min(score, reverse_score) >= .70
                            and min(margin, reverse_margin) >= .03 and np.array_equal(identity, xy))
            row.append(dict(source_radius_px=radius, source006_xy=xy,
                            manual007B_minus_006_xy=np.array([ux, uy])-xy,
                            registration010_minus_006_xy=at-xy if accepted else None,
                            roundtrip_px=error, ncc=min(score, reverse_score),
                            peak_margin=min(margin, reverse_margin), identity_ncc=identity_score,
                            transferred010_xy=at if accepted else None, clear_read=radius <= 4))
        result[f] = row
    return result


def flow_step(first, second, current):
    point = np.float32(current).reshape(1, 1, 2)
    result = []
    for window in (15, 25):
        forward, ok, _ = cv2.calcOpticalFlowPyrLK(first, second, point, None, winSize=(window, window), maxLevel=1)
        if not ok[0, 0]:
            return None
        backward, ok, _ = cv2.calcOpticalFlowPyrLK(second, first, forward, None, winSize=(window, window), maxLevel=1)
        if not ok[0, 0]:
            return None
        result.append((forward.ravel(), np.linalg.norm(backward.ravel()-point.ravel())))
    at, _ = result[0]
    differing = np.linalg.norm(at-result[1][0])
    return at, max(p[1] for p in result), differing


def track(frames, registration):
    candidates = {f: [] for f in FRAMES}
    flips = {}
    for origin in (40, 56, 60):
        for idx, item in enumerate(registration[origin]):
            at = item["transferred010_xy"]
            if at is None or not item["clear_read"]:
                continue
            for step in (1, -1):
                point = at
                for distance in range(1, 9):
                    f = origin+distance*step
                    if f not in candidates:
                        break
                    update = flow_step(frames[f-step], frames[f], point)
                    accepted = update is not None and update[1] <= 1.5 and update[2] <= 2.5
                    if origin == 40:
                        flips[(f, idx)] = dict(accepted=accepted, forward_back_px=None if update is None else update[1],
                                               dual_window_px=None if update is None else update[2])
                    if not accepted:
                        break
                    point = update[0]
                    candidates[f].append(dict(hub=idx, seed_frame=origin, age_frames=distance,
                                              xy=point, forward_back_px=update[1], dual_window_px=update[2]))
    return candidates, flips


def focal_identity(points, camera):
    matrix = cv2.getPerspectiveTransform(np.float32(geometry()[:, :2]), np.float32(points))
    pp = camera[:2, 2]
    a, b = matrix[:, 0], matrix[:, 1]
    if abs(a[2]*b[2]) < 1e-13:
        return None
    va, vb = a[:2]/a[2]-pp, b[:2]/b[2]-pp
    return -np.dot(va, vb)


def predict_fourth(obj, points, camera, removed):
    supporting = np.arange(4) != removed
    _, rr, tt = cv2.solveP3P(obj[supporting], points[supporting], camera, None, flags=cv2.SOLVEPNP_AP3P)
    selected = []
    for r, t in zip(rr, tt):
        image, depth = project(obj, (r, t), camera)
        if np.all(depth > 0) and rms(image[supporting], points[supporting]) < .01:
            selected.append(image[removed])
    if not selected:
        return dict(candidates=0, nearest_px=None, span_px=None)
    return dict(candidates=len(selected), nearest_px=min(np.linalg.norm(c-points[removed]) for c in selected),
                span_px=max(np.linalg.norm(a-b) for a in selected for b in selected))


def hinge_solutions(model, xy, camera):
    rays = np.linalg.solve(camera, np.column_stack((xy, np.ones(2))).T).T
    first, second = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    cosine = np.dot(first, second)
    output = []
    for distance in (1.75, 2.2, 2.5, 2.8, 3.):
        discriminant = 1-distance**2*(1-cosine**2)
        if discriminant <= 0:
            continue
        for root in (-1, 1):
            other_distance = cosine*distance+root*np.sqrt(discriminant)
            if other_distance <= 0:
                continue
            a, b = first*distance, second*other_distance
            x = normalize(b-a)
            y = normalize(np.cross((0, 0, 1), x))
            z = np.cross(x, y)
            for angle in range(0, 360, 15):
                theta = np.radians(angle)
                second_axis = np.cos(theta)*y + np.sin(theta)*z
                matrix = np.column_stack((x, second_axis, np.cross(x, second_axis)))
                pose = (cv2.Rodrigues(matrix)[0], (a-matrix@model[0]).reshape(3, 1))
                image, depth = project(model, pose, camera)
                if np.all(depth > 0):
                    output.append((pose, rms(image[:2], xy)))
    return output


def sphere_span(directions):
    pairwise = np.array(directions)@np.array(directions).T
    return float(np.degrees(np.arccos(np.clip(pairwise.min(), -1., 1.))))


def blocked(origin, wheel):
    low, high = 0., 1.
    for index, delta in enumerate(wheel-origin):
        if abs(delta) < 1e-12:
            if not VOL_MIN[index] <= origin[index] <= VOL_MAX[index]:
                return False
            continue
        bounds = (np.array([VOL_MIN[index], VOL_MAX[index]])-origin[index])/delta
        low, high = max(low, min(bounds)), min(high, max(bounds))
    return low < high


def held_errors(model, poses, registration, camera, frames):
    errors = {}
    for f in frames:
        pred, _ = project(model, poses[f], camera)
        errors[f] = {i: np.linalg.norm(pred[i]-row["transferred010_xy"])
                     for i, row in enumerate(registration[f])
                     if row["clear_read"] and row["transferred010_xy"] is not None}
    return errors


def average_of(groups):
    values = [x for row in groups.values() for x in row.values()]
    return float(np.mean(values)) if values else None


def bridge(f, previous, following, poses):
    a, b = poses[previous], poses[following]
    ra, rb = cv2.Rodrigues(a[0])[0], cv2.Rodrigues(b[0])[0]
    frac = (f-previous)/(following-previous)
    step = cv2.Rodrigues(rb @ ra.T)[0]*frac
    return cv2.Rodrigues(cv2.Rodrigues(step)[0] @ ra)[0], (1-frac)*a[1]+frac*b[1]


def select_path(solutions, cap=30):
    frames = sorted(solutions)
    best = {}
    for i, f in enumerate(frames):
        paths = {}
        for j, now in enumerate(solutions[f]):
            loss = now[2]**2
            if i == 0:
                paths[j] = (0, loss, [j])
                continue
            previous = frames[i-1]
            choices = []
            for k, (violations, cost, path) in best.items():
                over = rotation_delta(now, solutions[previous][k]) > cap*(f-previous)
                choices.append((violations+int(over), cost+loss, path+[j]))
            paths[j] = min(choices)
        best = paths
    violations, error2, indices = min(best.values())
    return violations, np.sqrt(error2/len(frames)), dict(zip(frames, indices, strict=True))


def synthetic(camera, model):
    truth = (np.array([.8, -.28, .12]), np.array([[.3], [-.45], [3.7]]))
    points, _ = project(model, truth, camera)
    estimated = fit(model, points, camera)
    return truth, points, estimated


def analyze(old, movie, clock_hashes):
    camera, model = intrinsics(), geometry()
    points = nominal_points()
    candidates = {f: branches(model, points[f], camera) for f in FOUR}
    poses = {f: p[0] for f, p in candidates.items()}
    registration = register(old, movie, json.loads(GAUGE.read_text()))
    tracking, track_early = track(movie, registration)
    protocol = (PUBLIC/"protocol.md").read_text()
    questions = {m[0]: m[1] for m in re.findall(r"^\|(\d{3})\|([^|]+)\|", protocol, re.M)}
    rounds = {}

    def log(number, passed, **metrics):
        key = str(number)
        rounds[key] = dict(question=questions[key], decision="通过局部假设" if passed else "未满足条件",
                           passed=bool(passed), measurement=metrics)

    anchor_error = {f: poses[f][2] for f in ANCHORS}
    areas = {f: cv2.contourArea(np.float32(points[f][[0,1,3,2]])) for f in FOUR}
    homography_errors = {}
    plane = np.ascontiguousarray(model[:, :2], dtype=np.float32)
    for f in ANCHORS:
        h = cv2.getPerspectiveTransform(plane, np.float32(points[f]))
        homography_errors[f] = rms(cv2.perspectiveTransform(plane[:, None, :], h)[:, 0], points[f])
    log(162, max(anchor_error.values()) <= 3, frame_rmse_px={f: p[2] for f, p in poses.items()},
        native_anchors=anchor_error, holdout={f: poses[f][2] for f in HOLDOUT},
        free_projective_control_rmse_px=homography_errors, quad_area_px2=areas)
    focal_solutions = {f: {fl: fit(model, points[f], intrinsics(fl)) for fl in FOCALS} for f in FOUR}
    shared = min(FOCALS, key=lambda fl: np.mean([focal_solutions[f][fl][2]**2 for f in DEVELOP]))
    shared_rms = np.sqrt(np.mean([focal_solutions[f][shared][2]**2 for f in DEVELOP]))
    free_rms = np.sqrt(np.mean([min(p[2]**2 for p in focal_solutions[f].values()) for f in DEVELOP]))
    log(163, shared_rms-free_rms <= 1, best_shared_focal_px=shared, shared_development_rms_px=shared_rms,
        free_development_rms_px=free_rms, shared_holdout_rms_px={f: focal_solutions[f][shared][2] for f in HOLDOUT},
        grid_px=FOCALS)
    focal_sq = {f: focal_identity(points[f], camera) for f in ANCHORS}
    physical = [np.sqrt(v) for v in focal_sq.values() if v is not None and v > 0]
    cv = np.std(physical)/np.mean(physical) if physical else None
    truth, synth_points, synth_pose = synthetic(camera, model)
    log(164, len(physical) == len(ANCHORS) and cv <= .2, focal_squared_by_anchor=focal_sq,
        positive_solution_count=len(physical), positive_only_cv=cv,
        synthetic_focal_px=np.sqrt(focal_identity(synth_points, camera)))

    offset_solutions = {f: [fit(model, points[f], intrinsics(offset=o)) for o in OFFSETS] for f in FOUR}
    width_solutions = {f: [fit(geometry(w), points[f], camera) for w in WIDTHS] for f in FOUR}
    pp_spans = {f: sphere_span([view(poses[f]), *map(view, pp)]) for f, pp in offset_solutions.items()}
    width_spans = {f: sphere_span(list(map(view, ww))) for f, ww in width_solutions.items()}
    log(165, max(pp_spans.values()) <= 15, max_angle_deg=max(pp_spans.values()),
        angular_span_deg=pp_spans, principal_point_offsets_px=OFFSETS)
    log(166, max(width_spans[f] for f in ANCHORS) <= 15, anchor_spans_deg={f: width_spans[f] for f in ANCHORS},
        model_width_ratios=WIDTHS, holdout={f: width_spans[f] for f in HOLDOUT})
    competitor = {
        f: [(degrees(view(p), view(ps[0])), p[2]-ps[0][2], p[3]) for p in ps[1:] if p[2]-ps[0][2] <= 3]
        for f, ps in candidates.items()}
    log(167, all(v[0] <= 15 for rr in competitor.values() for v in rr), competitors=competitor,
        competitor_tuple_fields=["view_delta_deg", "excess_rmse_px", "solver"])

    accel = {f: np.max(np.linalg.norm(points[f-1]-2*points[f]+points[f+1], axis=1)) for f in FOUR[1:-1]}
    mids = [f for f in accel if f not in ANCHORS]
    log(168, len(FOUR)-len(ANCHORS) < len(FOUR)/2 and
        sum(accel[f] for f in mids) >= .2*sum(accel.values()),
        native=len(ANCHORS), interpolated=len(FOUR)-len(ANCHORS), absent=len(FRAMES)-len(FOUR),
        anchor_acceleration_px_per_frame2={f: accel[f] for f in accel if f in ANCHORS},
        interpolated_max_acceleration_px_per_frame2=max(accel[f] for f in mids),
        interpolated_share_of_total_acceleration=sum(accel[f] for f in mids)/sum(accel.values()))
    p3p = {f: [predict_fourth(model, points[f], camera, j) for j in range(4)] for f in ANCHORS}
    log(169, all(p["candidates"] and p["nearest_px"] <= 10 and p["span_px"] <= 10 for row in p3p.values() for p in row),
        omitted_by_anchor=p3p, synthetic_omit_F1=predict_fourth(model, synth_points, camera, 3))

    shifts = [np.linalg.norm(r["registration010_minus_006_xy"]) for row in registration.values()
              for r in row if r["registration010_minus_006_xy"] is not None]
    log(170, bool(shifts) and max(shifts) <= 4, maximum_confirmed_shift_px=max(shifts, default=None),
        verified_transfers=len(shifts), registration=registration)
    hinge = {f: hinge_solutions(model, points[f], camera) for f in FRAMES if f not in FOUR}
    hinge_spans = {f: sphere_span([view(p) for p, err in pp if err < .01]) for f, pp in hinge.items()}
    log(171, max(hinge_spans.values()) <= 15, max_exact_two_hub_view_span_deg=hinge_spans,
        exact_positive_examples={f: sum(e < .01 for _, e in pp) for f, pp in hinge.items()})
    log(172, False, reprojection_px={
        scale: np.max(residual(project(scale*model, (truth[0], scale*truth[1]), camera)[0], synth_points))
        for scale in (.75, 1.25)}, distance_scale=(.75, 1.25))

    points40 = json.loads(GAUGE.read_text())["006"]["frames"]["40"]["landmarks_xy_radius_px"]
    hub40 = np.array(hub_entries(40, points40))[:, :2].astype(float)
    wheel = np.arange(360)*np.pi/180
    rim = .095*np.column_stack((np.cos(wheel), np.zeros(len(wheel)), np.sin(wheel)))
    rim_edges = np.array([[points40[f"{part}_rim_{edge}"][1] for edge in ("top", "bottom")]
                          for part in ("rear", "front")])
    witness = []
    for p, _ in hinge_solutions(model, hub40, camera):
        span = np.array([[np.min(values), np.max(values)] for values in
                         (project(c+rim, p, camera)[0][:, 1] for c in model[:2])])
        witness.append((np.sqrt(np.mean((span-rim_edges)**2)), view(p)))
    compatible = [v for e, v in witness if e <= 10]
    log(173, bool(compatible), synthetic_model_rim_radius_wb=.095,
        manual_rim_extrema_y_px=rim_edges, min_held_extrema_rms_px=min(e for e, _ in witness),
        plausible_count=len(compatible), plausible_view_span_deg=sphere_span(compatible) if compatible else None)
    registered_errors = held_errors(model, poses, registration, camera, (56, 60, *HOLDOUT))
    holdout_errors = {f: registered_errors[f] for f in HOLDOUT}
    log(174, all(holdout_errors.values()) and all(e <= 4 for row in holdout_errors.values() for e in row.values()),
        axis_prior_holdout_px=holdout_errors, same_shot_development_px={f: registered_errors[f] for f in (56, 60)})
    obstruction = {f: {i: track_early.get((f, i)) for i in (0, 1)} for f in (41, 42, 43, 44, 45)}
    log(175, all(obstruction[f][1] and obstruction[f][1]["accepted"] for f in (42, 43, 44)),
        propagation=obstruction, interpretation="纹理一致性，不能独立保证轮心身份")

    occult = {f: [j for j, w in enumerate(model) if blocked(camera_origin(poses[f]), w)] for f in FOUR}
    log(176, not any(occult.values()), body_box_bounds=[VOL_MIN, VOL_MAX], in_frame_but_self_blocked=occult,
        clear_gauge_hubs_self_blocked={f: [i for i in occult[f] if registration[f][i]["clear_read"]]
                                      for f in (56, 60, *HOLDOUT)})
    for number, parameter in ((177, "travel"), (178, "taper")):
        magnitude = .04 if parameter == "travel" else .06
        summaries = {}
        for amount in (-magnitude, 0., magnitude):
            altered = geometry(**{parameter: amount})
            comparison = poses if amount == 0. else {
                f: fit(altered, points[f], camera, planar=False) for f in (*DEVELOP, *HOLDOUT)}
            summaries[amount] = dict(native_rms_px=np.sqrt(np.mean([comparison[f][2]**2 for f in DEVELOP])),
                                     holdout_clear_px=held_errors(altered, comparison, registration, camera, HOLDOUT))
        keep = min(summaries, key=lambda v: summaries[v]["native_rms_px"])
        old_held = average_of(summaries[0.]["holdout_clear_px"])
        new_held = average_of(summaries[keep]["holdout_clear_px"])
        gain = summaries[0.]["native_rms_px"]-summaries[keep]["native_rms_px"]
        log(number, gain >= 2 and old_held is not None and new_held is not None and old_held-new_held >= 2,
            parameter=parameter, selected=keep, native_rms_gain_px=gain, alternatives=summaries)

    glass = {}
    for f in (40, 43, 46, 48, 50, 52):
        observed_body = observed(FRONT, f)
        glass[f] = []
        for h in (.20, .30, .40):
            assumed = np.vstack((model[:2], [[.24, -.235, h], [.24, .235, h]]))
            p = fit(assumed, observed_body[:4], camera, planar=False)
            # Approximate paired shoulders only, since the far landmark is a nose tip.
            lamp = np.array([[.72, -.28, .04], [.72, .28, .04]])
            glass[f].append(dict(glass_height=h, fit_rms_px=p[2], direction=view(p),
                                 lamp_pair_held_rms_px=rms(project(lamp, p, camera)[0], observed_body[4:])))
    glass_spans = {f: sphere_span([a["direction"] for a in row]) for f, row in glass.items()}
    log(179, max(glass_spans.values()) <= 15 and
        all(max(a["lamp_pair_held_rms_px"] for a in row) <= 10 for row in glass.values()),
        evidence=glass, shape_sensitive_direction_span_deg=glass_spans)

    path_options = {f: [p for p in candidates[f] if p[2] <= poses[f][2]+3] for f in FOUR if f not in HOLDOUT}
    violations, path_rms, path = select_path(path_options)
    default_step = {b: rotation_delta(poses[a], poses[b])/(b-a) for a, b in zip(path, list(path)[1:])}
    chosen_steps = {b: rotation_delta(path_options[a][path[a]], path_options[b][path[b]])/(b-a)
                    for a, b in zip(path, list(path)[1:])}
    bottoms = [view(path_options[f][i])[2] for f,i in path.items()]
    sign_changes = sum(a*b < 0 for a,b in zip(bottoms, bottoms[1:]))
    log(180, violations == 0 and sign_changes <= 1, independent_steps_deg_per_frame=default_step,
        selected_steps_deg_per_frame=chosen_steps, minimum_violations=violations, selected_rmse_px=path_rms,
        normal_view_side_sign_changes=sign_changes)
    bridged = {}
    for f in HOLDOUT:
        prev, following = max(x for x in DEVELOP if x < f), min(x for x in DEVELOP if x > f)
        bridged[f] = bridge(f, prev, following, poses)
    bridge_errors = held_errors(model, bridged, registration, camera, HOLDOUT)
    log(181, all(bridge_errors.values()) and all(e <= 10 for row in bridge_errors.values() for e in row.values()),
        held_wheel_projection_errors_px=bridge_errors)

    directions = {}
    sensitivity = {}
    faces = {}
    for f in FOUR:
        settings = [*focal_solutions[f].values(), *offset_solutions[f], *width_solutions[f]]
        vectors = [view(ps) for ps in settings] + [view(p) for p in candidates[f] if p[2] <= poses[f][2]+3]
        directions[f] = view(poses[f])
        sensitivity[f] = sphere_span(vectors)
        faces[f] = dict(ambiguous_y=min(v[1] for v in vectors) < 0 < max(v[1] for v in vectors),
                        ambiguous_z=min(v[2] for v in vectors) < 0 < max(v[2] for v in vectors),
                        y_bounds=[min(v[1] for v in vectors),max(v[1] for v in vectors)],
                        z_bounds=[min(v[2] for v in vectors),max(v[2] for v in vectors)])
    log(182, not any(p["ambiguous_y"] or p["ambiguous_z"] for p in faces.values()), face_support=faces)
    labels = {}
    for kind, order in (("both_axles_reversed", [1, 0, 3, 2]), ("both_sides_reversed", [2, 3, 0, 1]),
                        ("only_front_swapped", [0, 3, 2, 1])):
        labels[kind] = {}
        for f in ANCHORS:
            labels[kind][f] = label_case(model, points[f][order], camera, poses[f])
    plausible_mislabel = sum(r["positive_depth_solution"] and r["rmse_px"] <= 3 and r["apparent_view_change_deg"] > 15
                            for row in labels.values() for r in row.values())
    log(183, plausible_mislabel == 0, wrong_labels_through_error_gate=plausible_mislabel, label_swaps=labels)
    world_errors = {}
    for f in FRAMES:
        offset = np.array([np.cos(f/8), np.sin(f/6), (f-48)*.06])
        pose = poses[f] if f in poses else hinge[f][0][0]
        r, t = pose[:2]
        world_position = camera_origin(pose)
        transformed_t = (cv2.Rodrigues(r)[0] @ (-(world_position+offset))).reshape(3, 1)
        world_errors[f] = np.max(residual(project(model+offset, (r, transformed_t), camera)[0],
                                          project(model, (r, t), camera)[0]))
    log(184, False, world_motion_equivalence_max_px=max(world_errors.values()), equivalent_pose_frames=len(world_errors))

    perturb = {}
    for f, pp, base in [(f, points[f], poses[f]) for f in ANCHORS] + [(-1, synth_points, synth_pose)]:
        alternatives = []
        for j, v in enumerate((4., 4., 10., 10.) if f >= 0 else (4.,)*4):
            for xy in ((v, 0), (-v, 0), (0, v), (0, -v)):
                moved = pp.copy()
                moved[j] += xy
                alternatives.append(degrees(view(base), view(fit(model, moved, camera))))
        perturb[f] = max(alternatives)
    log(185, all(v <= 15 for f,v in perturb.items() if f >= 0),
        native_anchor_worst_span_deg={f: perturb[f] for f in ANCHORS},
        synthetic_known_focal_worst_delta_deg=perturb[-1])

    views = {}
    for f in FRAMES:
        num = sum(row["clear_read"] and row["transferred010_xy"] is not None for row in registration.get(f, ()))
        direction = directions.get(f)
        azim, elev = (None, None) if direction is None else (
            np.degrees(np.arctan2(direction[1], direction[0])),
            np.degrees(np.arctan2(direction[2], np.hypot(*direction[:2]))))
        view_span = sensitivity.get(f, hinge_spans.get(f))
        held = bridge_errors.get(f, {})
        allowed = bool(num == 4 and held and max(held.values()) <= 10 and poses[f][2] <= 4 and
                       max(view_span, perturb.get(f, 0)) <= 15)
        views[f] = dict(view_azimuth_deg=azim, view_elevation_deg=elev,
                        camera_direction_vehicle_xyz=direction,
                        direct_hub_count=num,
                        registered_weak_hub_count=sum(not entry["clear_read"] and entry["transferred010_xy"] is not None
                                                      for entry in registration.get(f, ())),
                        tracked_010_feature_count=len(set(x["hub"] for x in tracking[f])),
                        point_basis=("FRONT/AXLES same-side only" if direction is None else
                                     "AXLES key incl. hidden estimates" if f in ANCHORS else "AXLES interpolated incl. hidden estimates"),
                        condition="1000px centered pinhole, 0.56 track/wheelbase, best positive perspective branch",
                        confidence="independent" if allowed else "conditional prior-only" if direction is not None else "unidentified",
                        own_fit_rmse_px=poses[f][2] if f in poses else None,
                        sensitivity=dict(view_max_pairwise_deg=view_span, raw_point_jitter_max_delta_deg=perturb.get(f),
                                         side_or_top_ambiguous=faces.get(f), two_hub_gauge=direction is None),
                        use_for_coverage=allowed)
    eligible = [f for f in FRAMES if views[f]["use_for_coverage"]]
    log(186, bool(eligible), coverage_eligible_frames=eligible, two_hub_unidentified_frames=list(hinge),
        largest_direct_hub_count=max(v["direct_hub_count"] for v in views.values()),
        frame_count=len(FRAMES), synthetic_fully_calibrated_control=dict(
            direct_hub_count=4, fit_rmse_px=synth_pose[2], angle_error_deg=degrees(view(truth), view(synth_pose))))
    header = dict(native_fps=24, clock="zero based, frame t=f/24", image_size=SIZE,
                  decoded_gray_window_sha256=clock_hashes)
    results = dict(**header, rounds=rounds)
    orientation = dict(**header, convention="+x forward, +y across from initially visible side, +z=x×y assumed roof; "
                       "camera from vehicle center, azimuth atan2(y,x), elevation atan2(z,hypot(x,y))",
                       sensitivity_scope="frozen parameter and branch variation, not a confidence interval",
                       frames=views)
    return clean(results), clean(orientation)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("mode", choices=["measure", "replay", "retry", "recover-replay", "verify"])
    args.add_argument("--old", type=Path, default=DEFAULT_OLD)
    args.add_argument("--new", type=Path, default=DEFAULT_NEW)
    args.add_argument("--run-dir", type=Path, default=PRIVATE)
    a = args.parse_args()
    if a.mode == "verify":
        replay = a.run_dir/"replay"
        receipt = json.loads((replay/"receipt.json").read_bytes())
        assert receipt["status"] == "passed"
        for filename in ("results.json", "views.json"):
            assert digest(PUBLIC/filename) == receipt["output_sha256"][filename] == digest(replay/filename)
        print("Published files verified against the recorded local output")
        return
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    a.run_dir.mkdir(exist_ok=True, parents=True)
    inputs = [digest(a.old), digest(a.new)]
    if tuple(inputs) != EXPECTED:
        raise ValueError("Source hash mismatch")
    seal = dict(protocol_sha256=digest(PUBLIC/"protocol.md"), script_sha256=digest(Path(__file__)),
                seat_libraries=dict(opencv=cv2.__version__, numpy=np.__version__, python=sys.version.split()[0]),
                source_sha256=inputs, original_controls_sha256=[digest(GAUGE), digest(ROOT/"tools/shell007.py")])
    initial = a.run_dir/"measure"
    retry = a.run_dir/"retry"
    baseline = initial if (initial/"results.json").exists() else retry
    recovery = a.mode == "recover-replay"
    reservation = a.run_dir/("replay" if recovery else a.mode)
    if recovery:
        seal["recovery_decision_sha256"] = digest(PUBLIC/"replay-exception.md")
        for previous in (initial, retry):
            receipt = json.loads((previous/"receipt.json").read_bytes())
            if receipt["status"] != "technical_error" or receipt["output_sha256"]:
                raise ValueError("Recovery replay reserved only for both documented technical failures")
    if a.mode == "replay":
        receipt = json.loads((baseline/"receipt.json").read_bytes())
        reserved = json.loads((baseline/"reservation.json").read_bytes())
        if receipt["status"] != "passed" or reserved["seal"] != seal:
            raise ValueError("Replay requires completed run and frozen inputs")
    if a.mode == "retry":
        original = json.loads((initial/"receipt.json").read_bytes())
        if original["status"] != "technical_error":
            raise ValueError("One retry allowed after documented technical failure")
    reservation.mkdir()
    write_new(reservation/"reservation.json", dict(mode=a.mode, seal=seal, authorized=["one single-threaded pass"],
              parent_commit="9191932", timestamp=datetime.now(timezone.utc).isoformat()))
    start = time.monotonic()
    status, error = "passed", None
    try:
        earlier, old_hash = read_video(a.old, 96)
        newer, new_hash = read_video(a.new, 216)
        results, views = analyze(earlier, newer, [old_hash, new_hash])
        if recovery:
            results.update(evidence_status="exploratory_recovery_replay", verified_replay_pair=False,
                           first_completion_rounds=[183, 184, 185, 186])
            views.update(evidence_status="exploratory_recovery_replay", verified_replay_pair=False)
            for row in views["frames"].values():
                row["use_for_coverage"] = False
        for filename, data in (("results.json", results), ("views.json", views)):
            write_new(reservation/filename, data)
            if a.mode == "replay" and digest(reservation/filename) != digest(baseline/filename):
                raise ValueError("Replicated computation differs: "+filename)
    except Exception as exc:
        status, error = "technical_error", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_new(reservation/"receipt.json", clean(dict(
            status=status, error=error, elapsed_seconds=time.monotonic()-start,
            peak_parent_mib=peak/(1024**(2 if sys.platform == "darwin" else 1)),
            output_sha256={p.name: digest(p) for p in sorted(reservation.glob("*.json"))
                           if p.name != "reservation.json"})))
    print(status, a.mode)


if __name__ == "__main__":
    main()
