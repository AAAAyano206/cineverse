"""Local, material-space deformation of the overturned near-side cabin in 010."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import fcntl
from functools import lru_cache
from hashlib import sha256
import json
from math import cos, exp, sin
import os
from pathlib import Path
import resource
import sys
from time import monotonic

import cv2
import numpy as np

from body009 import DEPTH, relief
from cabin008 import HINGES, project
from cage008 import response
from slide009 import A, B, COUNT, CUT, STOP, sample, smooth


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / 'research/136/fold/protocol.md'
PROTOCOL_HASH = '9351feee70baf19ee683a1788f49cd25bad9970dada219ac5dce4279274e01c1'
SOURCE_HASH = 'cfbf091055a3429fd820809b546a4ea49ff2b5e5e82004f632aac3209e566d40'
SCRIPTS = ('fold077', 'body009', 'cabin008', 'cage008', 'shell007', 'slide009', 'finish007')
HOLDOUT = frozenset((58, 66, 72, 83, 91, 99, 123, 147, 173, 194, 207))
MEASURE = (0, 51, 52, 68, 69, 70, 71, *range(73, 83), 84, 88, *range(94, 99),
           100, 102, 110, 120, 126, 144, 150, 168, 174, 185, 186, 195, 206, 208, 215)
PREVIEW = (74, 79, 88, 95, 96, 126, 186, 215)
F = np.float32


@dataclass(frozen=True)
class Treatment:
    roof: bool = True
    door: bool = True
    abrasion: bool = True
    reflection: bool = True
    spray: bool = True
    early: bool = False
    spring: bool = False
    clamp: bool = False
    ringing: bool = False
    uniform: bool = False
    straight: bool = False
    narrow: bool = False
    free_edge: bool = False
    cubic: bool = False
    luma_only: bool = False
    flat_pose: bool = False
    flat_depth: bool = False
    speed_wear: bool = False
    fixed_wear: bool = False
    rigid_door: bool = False


MAIN = Treatment()


def amount(f, t=MAIN):
    start = f + (4 if t.early else 0)
    plastic, elastic = response(min(start, 79))
    load = plastic + elastic
    if t.spring and start > 75:
        load = exp(-(start - 75) / 3.8)
    if t.clamp and start >= 75:
        load = 1.
    if t.ringing and start >= 79:
        phase = start - 79
        load += .16 * sin(phase * 1.1) * exp(-phase / 7.)
    return load


@lru_cache(maxsize=1)
def relief_image():
    return relief((228, 373), 245, 90, DEPTH)


def follow(points, f, t):
    """Forward map 010's actual F95 roof atlas via its original relief camera."""
    if f <= CUT:
        return points.copy()
    m = sample(f)
    x, y = (points - [A, B]).T
    if not t.flat_pose:
        z = cv2.remap(relief_image(), F(points[:, 0] - 245).reshape(-1, 1),
                      F(points[:, 1] - 90).reshape(-1, 1), cv2.INTER_LINEAR).ravel()
        if t.flat_depth:
            z = np.full_like(z, z.mean())
        yaw, pitch, roll = m['yaw'], m['pitch'] + .327, m['roll']
        vertical = (y - z * sin(.327)) / cos(.327)
        xx = x * cos(yaw) - z * sin(yaw)
        yy = vertical * cos(pitch) + (z * cos(yaw) + x * sin(yaw)) * sin(pitch)
        x, y = xx * cos(roll) - yy * sin(roll), yy * cos(roll) + xx * sin(roll)
    return np.column_stack((x, y)) * m['scale'] + [m['x'], m['y']]


@lru_cache(maxsize=128)
def joints(f, t=MAIN):
    """Near side, rear-to-front. Rows contain belt and rail landmarks."""
    _, contact, _ = project(max(69, min(f, CUT)))
    # The intact rail must stay inside the old wet silhouette. During spray
    # the old track estimates its inner edge. The belt was readable in 010.
    if f <= CUT:
        return contact[:, (0, 2), :].copy()
    _, first, _ = project(CUT)
    return follow(first[:, (0, 2), :].reshape(-1, 2), f, t).reshape(3, 2, 2)


def interpolate(coordinates, u):
    """Quadratic with fixed material stations u = 0, .5, 1."""
    front = 2. * (coordinates[0] + coordinates[2] - 2. * coordinates[1])
    mid = coordinates[2] - coordinates[0] - front
    return coordinates[0] + u[..., None] * (mid + u[..., None] * front)


def position(nodes, u, v):
    belt = interpolate(nodes[:, 0], np.asarray(u, dtype=F))
    rail = interpolate(nodes[:, 1], np.asarray(u, dtype=F))
    return belt + np.asarray(v, dtype=F)[..., None] * (rail - belt)


def coordinates(nodes, xy):
    """Invert the continuously connected roof and door coordinates."""
    rear, front = nodes[(0, 2), 0]
    axis = front - rear
    u = F(((xy - rear) @ axis) / (axis @ axis))
    v = np.zeros_like(u)
    v_axis_min = .09
    for _ in range(5):
        here = position(nodes, u, v)
        vec = xy - here
        tangent = (position(nodes, u + .002, v) - here) * 500.
        across = interpolate(nodes[:, 1] - nodes[:, 0], u)
        det = tangent[..., 0] * across[..., 1] - tangent[..., 1] * across[..., 0]
        det = np.where(abs(det) > v_axis_min, det, 1.)
        u = F(np.clip(u + (vec[..., 0] * across[..., 1] - vec[..., 1] * across[..., 0]) / det,
                      -.35, 1.35))
        v = F(np.clip(v + (tangent[..., 0] * vec[..., 1] - tangent[..., 1] * vec[..., 0]) / det,
                      -1.6, 1.5))
    here = position(nodes, u, v)
    tangent = position(nodes, u + .002, v) - here
    across = interpolate(nodes[:, 1] - nodes[:, 0], u)
    signed_area = tangent[..., 0] * across[..., 1] - tangent[..., 1] * across[..., 0]
    valid = (np.linalg.norm(here - xy, axis=-1) < .05) & (signed_area > .04)
    return np.where(valid, u, -1.), np.where(valid, v, -1.)


def band(x, left, fade_in, fade_out, right):
    """Unit plateau with compact cubic shoulders."""
    a = np.clip((x - left) / (fade_in - left), 0., 1.)
    b = np.clip((right - x) / (right - fade_out), 0., 1.)
    return a * a * (3. - 2. * a) * b * b * (3. - 2. * b)


def distortion(u, v, f, t=MAIN):
    """Inverse displacement. Positive v samples the past uncompressed rail."""
    load = amount(f, t)
    if t.uniform:
        lengthwise = band(u, -.08, .21, .90, 1.10)
    elif t.narrow:
        lengthwise = band(u, .43, .49, .53, .61)
    else:
        lengthwise = band(u, .005, .41, .60, .99)
    # The interior alone may compress. Leave the visible touch lip in place.
    # A broad shoulder creates room for the contracted pane without a fold-over.
    roof_end = 1.23 if t.free_edge else 1.00
    roof_ridge = band(v, -.36, .52, .59, roof_end)
    fold = load * lengthwise * roof_ridge * t.roof
    _, baseline, _ = project(max(69, min(f, CUT)))
    belt = baseline[2, 0] - baseline[0, 0]
    slip = baseline[1, 1] - (baseline[1, 0] + HINGES[1] * (baseline[1, 2] - baseline[1, 0]))
    knee = np.clip(-(slip @ belt) / (belt @ belt), 0., .085)
    if t.straight:
        knee = 0.
    shift_u = fold * knee * band(v, .00, .28, .53, .96)
    shift_v = fold * .221
    if t.door:
        # Load travels into a short oblique dent through the belt. Sill is free.
        door_end = -1.30 if t.rigid_door else -.70
        shoulder = band(u + .16 * (v + .45), .15, .47, .53, .89)
        inset = band(v, door_end, -.37, -.28, .22)
        shift_u += -.030 * load * shoulder * inset
        shift_v += .093 * load * shoulder * inset
    return shift_u, shift_v


def wear_state(f, t=MAIN):
    permanent, _ = response(min(f, 79))
    slide = sample(f)
    return (slide['speed_mps'] / 17. if t.speed_wear else
            permanent * (.32 + .85 * smooth(slide['travel_m'] / 18.)))


def wear_center(nodes):
    return position(nodes, .66, .77)


def local_wear(u, v, f, nodes, t=MAIN):
    if t.fixed_wear and f > CUT:
        old = wear_center(joints(CUT))
        here = position(nodes, u, v)
        return .8 * np.exp(-((here[..., 0] - old[0]) / 11.)**2 - ((here[..., 1] - old[1]) / 3.)**2)
    # Contact imparts a short polish. Original mottled paint governs where
    # it can be seen and provides its amplitude and colour.
    return wear_state(f, t) * band(u, .27, .51, .68, .91) * band(v, .45, .62, .74, .99)


def _geometry(frame, f, t):
    nodes = joints(f, t)
    corners = position(nodes, np.tile([-.15, .0, .5, 1., 1.13], 2),
                       np.repeat([-1.52 if t.rigid_door else -1.0, 1.41], 5))
    x0, y0 = np.maximum(0, np.floor(corners.min(axis=0) - 10).astype(int))
    x1, y1 = np.minimum(frame.shape[1::-1], np.ceil(corners.max(axis=0) + 11).astype(int))
    y, x = np.mgrid[y0:y1, x0:x1].astype(F)
    coordinates_xy = np.stack((x, y), axis=-1)
    u, v = coordinates(nodes, coordinates_xy)
    du, dv = distortion(u, v, f, t)
    source = position(nodes, u + du, v + dv) - position(nodes, u, v)
    return nodes, (x0, y0, x1, y1), x, y, u, v, source


def _remap(patch, x, y, interpolation=cv2.INTER_LINEAR):
    return cv2.remap(patch, F(x), F(y), interpolation, borderMode=cv2.BORDER_REPLICATE)


def _render(frame, f, t=MAIN):
    nodes, bounds, x, y, u, v, movement = _geometry(frame, f, t)
    x0, y0, x1, y1 = bounds
    original = frame[y0:y1, x0:x1].astype(F)
    source_x, source_y = x - x0 + movement[..., 0], y - y0 + movement[..., 1]
    moved = _remap(original, source_x, source_y,
                   cv2.INTER_CUBIC if t.cubic else cv2.INTER_LINEAR)
    if t.luma_only:
        moved = original + (cv2.cvtColor(moved, cv2.COLOR_BGR2GRAY)
                            - cv2.cvtColor(original, cv2.COLOR_BGR2GRAY))[..., None]
    foreground = np.clip((original[..., 1] - 31.) / 24., 0., 1.)
    foreground *= np.clip((15. - (original.max(axis=2) - original.min(axis=2))) / 12., 0., 1.)
    foreground *= band(v, .52, .76, 1.2, 1.42)
    if f > CUT:
        foreground *= exp(-(f - CUT) / 31.)
    # A subpixel optical footprint prevents an isolated grain of mist from
    # leaving a hole in the warped reflection next to it.
    foreground = cv2.GaussianBlur(foreground, (0, 0), .76)
    visibility = 1. - (.94 * foreground if t.spray else np.zeros_like(foreground))
    result = original + (moved - original) * visibility[..., None]
    if t.roof and t.reflection:
        # Change the spacing of the existing wet highlight across the bend.
        # The contribution is measured from same-frame image gradients.
        ridge = band(u, .13, .43, .58, .85) * band(v, -.01, .26, .56, .88)
        side = np.clip((u - .52) * 8., -1., 1.)
        shifted = _remap(original, source_x - .38 * side, source_y + 1.65 * side)
        specular = np.clip(shifted - moved, -8., 8.)
        result += specular * (ridge * amount(f, t) * visibility)[..., None] * .78
    if t.abrasion:
        wear = local_wear(u, v, f, nodes, t)
        over = _remap(original, source_x + 1.25, source_y - .35)
        fine = over - cv2.GaussianBlur(over, (0, 0), 1.0)
        # A material-locked remnant of the original irregular wet highlight.
        result += (wear * visibility)[..., None] * np.clip(fine, -7., 7.) * 1.45
    return np.clip(np.rint(result), 0., 255.).astype(np.uint8), bounds, (
        original, moved, source_x, source_y, visibility, u, v, movement)


def apply(frame, f, *, roof=True, door=True, abrasion=True, reflection=True, spray=True):
    """Return an independent BGR uint8 frame. Before contact pixels are unchanged."""
    out = frame.copy()
    if frame.size == 0 or not 70 <= f < COUNT or not (roof or door or abrasion):
        return out
    treatment = replace(MAIN, roof=roof, door=door, abrasion=abrasion,
                        reflection=reflection, spray=spray)
    edit, (x0, y0, x1, y1), _ = _render(frame, f, treatment)
    out[y0:y1, x0:x1] = edit
    return out


def difference(a, b):
    return np.max(np.abs(a.astype(F) - b), axis=-1)


def max_distance(a, b):
    return float(np.linalg.norm(a - b, axis=-1).max())


def display(item):
    return np.round(np.asarray(item), 5).tolist()


def jacobian(u, v, f, treatment):
    du, dv = distortion(u, v, f, treatment)
    uy, ux = np.gradient(u + du, v[:, 0], u[0])
    vy, vx = np.gradient(v + dv, v[:, 0], u[0])
    return ux * vy - uy * vx


def mechanics():
    """Evaluate atlas constraints independently of the colour measurements."""
    values = {}
    frames = range(69, COUNT)
    loads = np.array([amount(f) for f in frames])
    free = amount(215, replace(MAIN, spring=True))
    values['078'] = {
        'retained': display(loads[150 - 69:].mean()), 'elastic_rounded': display(free),
        'pass': bool(loads[150 - 69:].mean() > .6 and round(free, 5) == 0.)}
    def displacement(u, v, f, t=MAIN):
        du, dv = distortion(np.asarray(u), np.asarray(v), f, t)
        nodes = joints(f, t)
        return position(nodes, u + du, v + dv) - position(nodes, u, v)
    grip = max_distance(displacement(np.array([.27, .50, .73]), 1.01, 75), 0.)
    unload = float(loads.max() - loads[-1])
    values['079'] = {'recovered': display(unload), 'locked_recovery': 0.,
                     'touch_anchor_px': display(grip), 'pass': .1 <= unload <= .3 and grip < .05}
    def reversals(x):
        d = np.diff(x)
        sign = np.sign(d[abs(d) > 1e-8])
        return int(np.count_nonzero(sign[1:] != sign[:-1]))
    still_main = reversals(loads[6:])
    ringing = reversals([amount(f, replace(MAIN, ringing=True)) for f in range(75, COUNT)])
    values['080'] = {'post_peak_reversals': still_main, 'with_ringing': ringing,
                     'pass': still_main == 0 and ringing > 0}
    u = np.array([0., .09, .50, .91, 1.])
    _, dv = distortion(u, np.full_like(u, .58), 75, replace(MAIN, door=False))
    _, flat = distortion(u, np.full_like(u, .58), 75,
                         replace(MAIN, door=False, uniform=True))
    ratio = float(dv[2] / max(dv[1], dv[-2]))
    values['081'] = {'compress_uv': display(dv), 'uniform_uv': display(flat),
                     'center_to_near_end': display(ratio),
                     'pass': bool(ratio > 1.8 and dv[0] == dv[-1] == 0.)}
    u, v = np.meshgrid(np.linspace(-.12, 1.12, 251), np.linspace(-1.30, 1.30, 261))
    minimum = min(float(jacobian(u, v, f, MAIN).min()) for f in (74, 75, 76, 79, 95, 186))
    pinched = float(jacobian(u, v, 75, replace(MAIN, narrow=True)).min())
    fold_u, fold_v = distortion(np.asarray(.50), np.asarray(.44), 75, MAIN)
    xlate = max_distance(position(joints(75), .50 + fold_u, .44 + fold_v),
                         position(joints(75), .50, .44 + fold_v))
    values['082'] = {'knee_displacement_px': display(xlate),
                     'straight_knee_px': 0., 'pass': xlate >= .8 and minimum > .12}
    values['083'] = {'min_det': display(minimum), 'pinched_min_det': display(pinched),
                     'pass': minimum > .12 and pinched < .12}

    cut = joints(CUT).reshape(-1, 2)
    m = sample(215)
    # Reuse independent 009 depth image and pose parameters for sampled stations.
    depth = cv2.remap(relief_image(), F(cut[:, 0] - 245).reshape(-1, 1),
                      F(cut[:, 1] - 90).reshape(-1, 1), cv2.INTER_LINEAR).ravel()
    x, y = (cut - [A, B]).T
    h = (y - depth * sin(.327)) / cos(.327)
    expected = np.column_stack((x * cos(m['yaw']) - depth * sin(m['yaw']),
                                h * cos(m['pitch'] + .327)
                                + (depth * cos(m['yaw']) + x * sin(m['yaw']))
                                * sin(m['pitch'] + .327))) * m['scale'] + [m['x'], m['y']]
    actual = joints(215).reshape(-1, 2)
    err_pose = max_distance(actual, expected)
    err_pose_off = max_distance(joints(215, replace(MAIN, flat_pose=True)).reshape(-1, 2), expected)
    err_depth_off = max_distance(joints(215, replace(MAIN, flat_depth=True)).reshape(-1, 2), expected)
    values['087'] = {'station_error_px': display(err_pose), 'without_pose_px': display(err_pose_off),
                     'pass': err_pose < .2 and err_pose_off >= .2}
    values['088'] = {'station_error_px': display(err_pose), 'constant_depth_px': display(err_depth_off),
                     'pass': err_pose < .2 and err_depth_off > 1.}
    cut_error = max_distance(position(joints(95), .5, .58), position(joints(96), .5, .58))
    # Illustrate the registration failure if 008 observations are reused untrimmed.
    original_f95, _, _ = project(95)
    wrong_cut = max_distance(position(original_f95[:, (0, 2), :], .5, .58),
                             position(joints(96), .5, .58))
    values['089'] = {'cut_step_px': display(cut_error), 'unregistered_step_px': display(wrong_cut),
                     'pass': cut_error <= 3.}
    progression = np.array([wear_state(f) for f in frames])
    speed = wear_state(215, replace(MAIN, speed_wear=True))
    wear_is_sticky = bool(np.all(np.diff(progression) >= -1e-8) and progression[-1] > progression[CUT-69])
    values['092'] = {'at_cut': display(progression[CUT-69]), 'at_stop': display(progression[-1]),
                     'with_speed_at_stop': display(speed), 'pass': wear_is_sticky and speed == 0.}
    cut_mark = wear_center(joints(95))
    stop_mark = wear_center(joints(215))
    stop_expected = position(expected.reshape(3, 2, 2), .66, .77)
    error = max_distance(stop_mark, stop_expected)
    stuck = max_distance(cut_mark, stop_expected)
    values['093'] = {'material_error_px': display(error), 'screen_lock_error_px': display(stuck),
                     'pass': error < .2 and stuck > 10.}
    ctrl = replace(MAIN, roof=False, abrasion=False)
    outer = max_distance(displacement(.51, -.70, 186, ctrl), 0.)
    interior = max_distance(displacement(.51, -.30, 186, ctrl), 0.)
    rigid = max_distance(displacement(.51, -.70, 186, replace(ctrl, rigid_door=True)), 0.)
    values['095'] = {'door_outer_px': display(outer), 'door_inner_px': display(interior),
                     'rigid_outer_px': display(rigid), 'pass': outer < .05 and interior > 1.}
    return values


def review_panel(source, patch, bounds, destination):
    """One small before/after region in private storage."""
    x0, y0, x1, y1 = bounds
    panels = np.concatenate((source[y0:y1, x0:x1], patch), axis=0)
    image = cv2.resize(panels, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    if not cv2.imwrite(str(destination), image):
        raise RuntimeError('preview write failed')


def probe(frame, f, edit, data):
    original, moved, x, y, _, u, v, movement = data
    diff = difference(edit, original)
    region = np.linalg.norm(movement, axis=-1) > .2
    ui, vi = np.floor(x).astype(int), np.floor(y).astype(int)
    ui = np.clip(ui, 0, original.shape[1] - 2)
    vi = np.clip(vi, 0, original.shape[0] - 2)
    points = [original[vi + di, ui + dj] for di, dj in ((0, 0), (0, 1), (1, 0), (1, 1))]
    lo, hi = np.minimum.reduce(points), np.maximum.reduce(points)
    cubic = _remap(original, x, y, cv2.INTER_CUBIC)
    def overshoot(im):
        return int((((im < lo - .01) | (im > hi + .01)).any(axis=-1) & region).sum())
    luma = cv2.cvtColor(moved, cv2.COLOR_BGR2GRAY) - cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    luma = original + luma[..., None]
    def colour_error(image):
        chroma = image[..., (0, 2)] - image[..., 1:2]
        target = moved[..., (0, 2)] - moved[..., 1:2]
        return float(np.abs(chroma - target)[region].sum())
    neutral = (original.max(axis=2) - original.min(axis=2) < 15.)
    spray = neutral & (original[..., 1] > 38.) & (v > .65) & (v < 1.0) & (u > .12) & (u < .88)
    no_spray, _, _ = _render(frame, f, replace(MAIN, spray=False))
    no_sheen, _, _ = _render(frame, f, replace(MAIN, reflection=False))
    no_wear, _, _ = _render(frame, f, replace(MAIN, abrasion=False))
    ridge = (u > .25) & (u < .75) & (v > .1) & (v < .73)
    def gradients(at):
        p = cv2.cvtColor(at, cv2.COLOR_BGR2GRAY).astype(F)
        a, b = np.gradient(p)
        return np.hypot(a, b)[ridge]
    paint = local_wear(u, v, f, joints(f), MAIN) > .3
    residual = edit.astype(F) - no_wear
    fine = moved - cv2.GaussianBlur(moved, (0, 0), 1.)
    ctrl = np.median(moved[paint], axis=0) if paint.any() else np.zeros(3)
    neutral_texture = np.full_like(moved, ctrl)
    no_texture = neutral_texture - cv2.GaussianBlur(neutral_texture, (0, 0), 1.)
    unguarded, _, unguarded_data = _render(frame, f, replace(MAIN, free_edge=True))
    return {
        'changed': int((diff > 0).sum()),
        'max_delta': int(diff.max()),
        'contact_changed': int(((diff > 0) & (v >= 1.)).sum()),
        'unguarded_contact_changed': int(((difference(unguarded, unguarded_data[0]) > 0)
                                         & (unguarded_data[6] >= 1.)).sum()),
        'linear_overshoot': overshoot(moved), 'cubic_overshoot': overshoot(cubic),
        'colour_main_error': colour_error(moved), 'colour_luma_error': colour_error(luma),
        'colour_count': int(region.sum()) * 2,
        'water_n': int(spray.sum()), 'water_main_delta': float(diff[spray].sum()),
        'water_control_delta': float(difference(no_spray, original)[spray].sum()),
        'ridge': gradients(edit), 'ridge_control': gradients(no_sheen),
        'max_extra_reflection': float(difference(edit, no_sheen).max()),
        'abrasion_texture': residual[paint].ravel(), 'abrasion_plate': fine[paint].ravel(),
        'abrasion_uniform_control': no_texture[paint].ravel(),
        'touched_max_px': display(np.linalg.norm(movement, axis=-1).max()),
        'contact_belt_px': display(position(joints(f), .50, 0.)),
        'abrasion_center_px': display(wear_center(joints(f))),
    }


def checksum(path):
    from hashlib import file_digest
    with path.open('rb') as source:
        return file_digest(source, 'sha256').hexdigest()


def reserve(mode, source, directory):
    if checksum(PROTOCOL) != PROTOCOL_HASH or checksum(source) != SOURCE_HASH:
        raise ValueError('Frozen input hash mismatch')
    if (set(MEASURE) | set(PREVIEW)) & HOLDOUT:
        raise ValueError('Holdout selected')
    allowed = ROOT / '.local/b136/fold'
    directory = directory.resolve()
    if not directory.is_relative_to(allowed.resolve()):
        raise ValueError('Output must stay in .local/b136/fold')
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {name: checksum(ROOT / 'tools' / (name + '.py')) for name in SCRIPTS}
    with (directory / 'reservations.jsonl').open('a+') as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        ledger.seek(0)
        prior = [json.loads(line) for line in ledger]
        wanted = 'run' if mode in ('run', 'retry-run') else 'replay'
        retry = mode.startswith('retry-')
        failed = (directory / (wanted + '-failed.json')).is_file()
        if any(row['mode'] == mode for row in prior) or (retry and not failed):
            raise RuntimeError('Experiment allowance exhausted')
        if retry and any(row['mode'].startswith('retry-') for row in prior):
            raise RuntimeError('Technical retry allowance exhausted')
        if wanted == 'replay':
            completed = (directory / 'run.json').is_file() or (directory / 'retry-run.json').is_file()
            if not completed or prior[-1]['scripts'] != hashes:
                raise RuntimeError('Replay needs the completed experimental code')
        ticket = {'attempt': len(prior) + 1, 'mode': mode, 'limit': {'run': 1, 'replay': 1, 'retry': 1},
                  'purpose': '077–096 fixed sparse evaluation', 'threads': 1,
                  'source': SOURCE_HASH, 'protocol': PROTOCOL_HASH, 'scripts': hashes,
                  'utc': datetime.now(timezone.utc).isoformat()}
        print(json.dumps(ticket), file=ledger)
        ledger.flush()
        os.fsync(ledger.fileno())
    return ticket


def paint_experiments(source, directory, mode):
    from finish007 import decode
    cv2.setNumThreads(1)
    width, height = 1344, 768
    results = mechanics()
    inventory = {}
    sample_sums = []
    digest = sha256()
    holdout_seen = []
    stopped = []
    before = early = None
    with decode(source, 'bgr24') as stream:
        for f in range(COUNT):
            raw = stream.read(width * height * 3)
            if len(raw) != width * height * 3:
                raise RuntimeError('Truncated source')
            if f not in MEASURE:
                continue
            if f in HOLDOUT:
                holdout_seen.append(f)
                raise RuntimeError('New holdout processing')
            frame = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            if f < 70:
                protected_delta = difference(apply(frame, f), frame).max()
                if protected_delta:
                    raise RuntimeError('Protected pixels changed')
                if f == 68:
                    before = int(protected_delta)
                    control, _, control_data = _render(frame, f, replace(MAIN, early=True))
                    early = int((difference(control, control_data[0]) > 0).sum())
                continue
            edit, bounds, data = _render(frame, f)
            x0, y0, x1, y1 = bounds
            full = apply(frame, f)
            if not np.array_equal(full[y0:y1, x0:x1], edit):
                raise RuntimeError('Public entry point and experiment differ')
            for slab in (slice(None, y0), slice(y1, None)):
                if np.any(full[slab] != frame[slab]):
                    raise RuntimeError('Spill outside patch')
            if np.any(full[y0:y1, :x0] != frame[y0:y1, :x0]) or np.any(full[y0:y1, x1:] != frame[y0:y1, x1:]):
                raise RuntimeError('Spill outside patch')
            digest.update(full.tobytes())
            metrics = probe(frame, f, edit, data)
            if f >= STOP:
                stopped.append((data[2].copy(), data[3].copy(), joints(f).copy(), sha256(raw).hexdigest()))
            if f in PREVIEW and mode in ('run', 'retry-run'):
                review_panel(frame, edit, bounds, directory / f'{mode}-{f:03}.png')
            inventory[str(f)] = {'changed': metrics['changed'], 'max_delta': metrics['max_delta'],
                                 'max_transport_px': metrics['touched_max_px'],
                                 'belt_b_px': metrics['contact_belt_px']}
            sample_sums.append(metrics)

    def total(key):
        return sum(r[key] for r in sample_sums)
    def joined(key):
        return np.concatenate([r[key] for r in sample_sums])
    def maximum(key):
        return max(r[key] for r in sample_sums)
    arrival = inventory['76']['changed']
    results['077'] = {'protected_f68': before, 'early_f68': early, 'new_pixels_f76': arrival,
                      'pass': before == 0 and early > 0 and arrival > 100}
    results['084'] = {'contact_changes': total('contact_changed'),
                      'unguarded_contact_changes': total('unguarded_contact_changed'),
                      'pass': total('contact_changed') == 0 and total('changed') > 0}
    results['085'] = {'linear_overshoot': total('linear_overshoot'),
                      'cubic_overshoot': total('cubic_overshoot'),
                      'pass': total('linear_overshoot') == 0 and total('cubic_overshoot') > 0}
    count = total('colour_count')
    main_match = total('colour_main_error') / count
    luma_match = total('colour_luma_error') / count
    results['086'] = {'bgr_mean_chroma_error': display(main_match),
                      'luma_mean_chroma_error': display(luma_match),
                      'pass': main_match < 1. and luma_match > main_match}
    water = 1. - total('water_main_delta') / max(1., total('water_control_delta'))
    results['090'] = {'foreground_water_pixels': total('water_n'),
                      'fewer_foreground_differences': display(water),
                      'pass': total('water_n') > 0 and water >= .30}
    ridge = float(np.quantile(joined('ridge'), .95))
    base_ridge = float(np.quantile(joined('ridge_control'), .95))
    extra = maximum('max_extra_reflection')
    results['091'] = {'gradient_p95': display(ridge), 'ablation_p95': display(base_ridge),
                      'local_extra_delta_max': extra, 'pass': ridge >= base_ridge * 1.03 and extra <= 12.}
    variance = float(np.var(joined('abrasion_texture')))
    original = float(np.var(joined('abrasion_plate')))
    uniform = float(np.var(joined('abrasion_uniform_control')))
    ratio = variance / max(.001, original)
    results['094'] = {'original_texture_variance': display(original),
                      'residual_abrasion_variance': display(variance), 'uniform_variance': display(uniform),
                      'ratio': display(ratio), 'pass': ratio >= .20}
    x0, y0, j0, _ = stopped[0]
    largest_map_change = max(float(np.max(np.hypot(x - x0, y - y0))) for x, y, _, _ in stopped)
    largest_anchor_change = max(max_distance(j, j0) for _, _, j, _ in stopped)
    unique = len({h for _, _, _, h in stopped})
    stale_plate_reset = max_distance(j0, joints(CUT))
    results['096'] = {'stopped_anchor_span_px': display(largest_anchor_change),
                      'stopped_sampling_span_px': display(largest_map_change),
                      'reset_to_cut_px': display(stale_plate_reset),
                      'distinct_plate_frames': unique,
                      'pass': max(largest_map_change, largest_anchor_change) < .05 and unique == len(stopped)}
    return {'measurements': dict(sorted(results.items())), 'changed_pixels_by_frame': inventory,
            'ordered_output_bgr_sha256': digest.hexdigest(), 'processed_holdouts': holdout_seen,
            'count_measured_frames': len(inventory), 'byte_exact_protected': [0, 51, 52, 68, 69]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('run', 'replay', 'retry-run', 'retry-replay'))
    parser.add_argument('source', type=Path)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    ticket = reserve(args.mode, args.source, args.directory)
    start = monotonic()
    try:
        observation = paint_experiments(args.source, args.directory, args.mode)
        if ticket['mode'] in ('replay', 'retry-replay'):
            runs = [args.directory / name for name in ('run.json', 'retry-run.json')]
            prior = json.loads(next(path for path in runs if path.is_file()).read_text())
            if observation != prior['observation']:
                raise RuntimeError('Replay differs')
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** (2 if sys.platform == 'darwin' else 1))
        result = {'reservation': ticket, 'observation': observation, 'wall_s': round(monotonic() - start, 4),
                  'parent_peak_mib': round(peak, 2)}
        packed = json.dumps(result, indent=2, allow_nan=False)
    except Exception as error:
        failure = args.directory / (ticket['mode'] + '-failed.json')
        with failure.open('x') as log:
            json.dump({'reservation': ticket, 'failure': str(error), 'wall_s': monotonic() - start}, log)
        raise
    with (args.directory / (ticket['mode'] + '.json')).open('x') as log:
        log.write(packed + '\n')
    print(observation['ordered_output_bgr_sha256'], result['wall_s'])


if __name__ == '__main__':
    main()
