"""Local Rainline 010 donor evidence, with a conservative integrated fallback."""
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'research/136/recover'
PRIVATE = ROOT / '.local/b136/recover'
SOURCE_HASH = 'cfbf091055a3429fd820809b546a4ea49ff2b5e5e82004f632aac3209e566d40'
PROTOCOL_HASH = '2a05835a74b665ce798e867d4f8bdbe9100cf26489d3c330aa4b1f5d21d47761'
SAMPLES = (55, 60, 64, 68, 70, 74, 79, 85, 89, 93)
HELD = (58, 66, 72, 83, 91, 99, 123, 147, 173, 194, 207)
WIDTH, HEIGHT = 1344, 768
X, Y, R, B = 272, 108, 840, 344
ROI = np.s_[Y:B, X:R]

# The landmarks enclose only the exposed exhaust path and shield, which are
# identifiable in old 010 stills. No tire or roof samples are requested.
LANDMARKS = {
    54: [(375, 287), (462, 256), (629, 262), (652, 285), (649, 310), (434, 322)],
    56: [(371, 272), (450, 241), (635, 246), (662, 280), (665, 302), (430, 308)],
    61: [(344, 237), (409, 213), (599, 231), (629, 254), (643, 292), (393, 300)],
    64: [(345, 224), (405, 205), (577, 229), (591, 249), (635, 298), (392, 308)],
    68: [(343, 210), (393, 171), (561, 193), (590, 215), (633, 263), (394, 282)],
    70: [(335, 202), (382, 162), (550, 176), (584, 195), (622, 234), (377, 264)],
    75: [(334, 196), (375, 161), (514, 177), (563, 184), (581, 209), (371, 226)],
    79: [(329, 191), (370, 173), (513, 184), (546, 193), (571, 211), (354, 223)],
    85: [(328, 164), (366, 156), (502, 178), (532, 191), (548, 210), (334, 187)],
    89: [(335, 164), (380, 149), (493, 176), (520, 188), (528, 207), (351, 184)],
    94: [(332, 158), (374, 148), (487, 176), (512, 188), (527, 203), (348, 176)],
}


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma)


def rms(image):
    return np.sqrt(blur(np.square(image), 2.3))


def detail(image):
    return blur(image, .55) - blur(image, 2.0)


def grid(shape):
    x, y = np.meshgrid(np.arange(shape[1], dtype=np.float32), np.arange(shape[0], dtype=np.float32))
    return np.stack((x, y), axis=-1)


def warp(image, coordinates):
    return cv2.remap(image, coordinates, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


@lru_cache(maxsize=44)
def mask(f):
    values = np.array(list(LANDMARKS.values())).reshape(-1, 12)
    vertices = [np.interp(f, list(LANDMARKS), component) for component in values.T]
    points = np.rint(np.reshape(vertices, (6, 2)) - (X, Y)).astype(np.int32)
    area = np.zeros((B - Y, R - X), np.uint8)
    cv2.fillConvexPoly(area, points, 1)
    distance = cv2.distanceTransform(area, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    # Taps near a wheel, cabin, or skyline are excluded in both frames.
    return np.clip((distance - 8.) / 4., 0., 1.)


def flow(a, b):
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return estimator.calc(a, b, None)


def determinant(coordinates):
    dy, dx = np.gradient(coordinates, axis=(0, 1))
    return dx[..., 0] * dy[..., 1] - dy[..., 0] * dx[..., 1]


def geom_gate(coordinates):
    jacobian = determinant(coordinates)
    return (jacobian >= .55) & (jacobian <= 1.65)


def cycle_gate(coordinates, reverse_flow, xy):
    error = np.linalg.norm(coordinates + warp(reverse_flow, coordinates) - xy, axis=-1)
    return error <= 1.


def source_gate(donor_mask, coordinates):
    inside = ((coordinates[..., 0] >= 0.) & (coordinates[..., 0] < donor_mask.shape[1] - 1)
              & (coordinates[..., 1] >= 0.) & (coordinates[..., 1] < donor_mask.shape[0] - 1))
    return (warp((donor_mask > 0).astype(np.float32), coordinates) > .999) & inside


def phase_error(target, donor):
    target = blur(target, 1.05)
    donor = blur(donor, 1.05)
    a_y, a_x = np.gradient(target)
    b_y, b_x = np.gradient(donor)
    cross = blur(a_y * b_y + a_x * b_x, 1.8)
    product = blur(a_y**2 + a_x**2, 1.8) * blur(b_y**2 + b_x**2, 1.8)
    return cross / np.sqrt(product + .04)


@dataclass
class Details:
    center: np.ndarray
    donor: tuple
    base: np.ndarray
    mean: np.ndarray
    photo: np.ndarray
    agree: np.ndarray
    texture: np.ndarray
    energy: np.ndarray
    phase: np.ndarray
    scale: np.ndarray


def compare(center, left, right):
    """Extract band samples and keep the acceptance tests independently measurable."""
    base = detail(center)
    one, two = detail(left), detail(right)
    photo = np.maximum(np.abs(blur(left - center, 2.5)), np.abs(blur(right - center, 2.5))) <= 8.
    phase = np.minimum(phase_error(center, left), phase_error(center, right)) >= .60
    middle = np.minimum(rms(blur(left, 1.1) - blur(left, 2.7)),
                        rms(blur(right, 1.1) - blur(right, 2.7)))
    minimum = np.minimum(rms(one), rms(two))
    return Details(center, (one, two), base, (one + two) * .5, photo, rms(one - two) <= 1.65,
                   rms(base) >= .90, minimum >= 1.08 * rms(base) + .20, phase,
                   middle >= .56 * minimum)


def strength(f):
    amount = np.clip(min((f - 54.) / 4., (95. - f) / 4.), 0., 1.)
    return amount * amount * (3. - 2. * amount)


def displacement(evidence, area, geometry):
    valid = (geometry & evidence.photo & evidence.agree & evidence.texture & evidence.energy
             & evidence.phase & evidence.scale)
    support = blur(valid.astype(np.float32), 1.1) * valid
    difference = np.clip(evidence.mean - evidence.base, -5., 5.)
    return .64 * area * support * difference, valid


def interpolate(plate, delta):
    return np.clip(np.rint(plate.astype(np.float32) + delta[..., None]), 0, 255).astype(np.uint8)


def align(plate, donors, f):
    target = gray(plate)
    gray_donors = [gray(donor) for donor in donors]
    xy = grid(target.shape)
    coordinates = [xy + flow(target, donor) for donor in gray_donors]
    cycle = [cycle_gate(xy_map, flow(donor, target), xy)
             for donor, xy_map in zip(gray_donors, coordinates)]
    source = [source_gate(mask(f + offset), xy_map) for offset, xy_map in zip((-1, 1), coordinates)]
    geom = cycle[0] & cycle[1] & source[0] & source[1]
    geom &= geom_gate(coordinates[0]) & geom_gate(coordinates[1])
    warped = [warp(donor.astype(np.float32), xy_map) for donor, xy_map in zip(gray_donors, coordinates)]
    return compare(target.astype(np.float32), *warped), coordinates, geom, cycle, gray_donors


def propose(prev, frame, nxt, f):
    """Test-only proposal, independent of the integrated acceptance decision."""
    out = frame.copy()
    if 54 < f < 95:
        evidence, _, geometry, _, _ = align(frame[ROI], (prev[ROI], nxt[ROI]), f)
        change, _ = displacement(evidence, mask(f), geometry)
        out[ROI] = interpolate(frame[ROI], strength(f) * change)
    return out


def apply(prev, frame, nxt, f):
    """Return an independent BGR uint8 frame under the group's release decision."""
    release_path = EVIDENCE / 'decision.json'
    if release_path.is_file() and json.loads(release_path.read_bytes())['adopted']:
        return propose(prev, frame, nxt, f)
    return frame.copy()


def error(a, b, area):
    return float(np.mean(np.abs(a[area] - b[area])))


def percent(condition, area):
    return float(np.mean(condition[area]) * 100.)


def registration(target, donor, area, xy):
    fixed = target.astype(np.float32)
    moving = donor.astype(np.float32)
    apod = blur(area.astype(np.float32), 3.)
    shift, _ = cv2.phaseCorrelate(fixed * apod, moving * apod)
    translation = xy + np.float32(shift)
    coordinates = {'direct': xy, 'translation': translation, 'affine': translation, 'projective': translation}
    corners = cv2.goodFeaturesToTrack(target, 130, .008, 5, mask=area.astype(np.uint8))
    audit = {}
    if corners is None or len(corners) < 12:
        return coordinates, audit
    other, first, _ = cv2.calcOpticalFlowPyrLK(target, donor, corners, None)
    back, second, _ = cv2.calcOpticalFlowPyrLK(donor, target, other, None)
    ok = (first[:, 0] != 0) & (second[:, 0] != 0) & (np.linalg.norm((corners - back)[:, 0], axis=1) <= 1.1)
    a, b = corners[ok], other[ok]
    if len(a) < 12:
        return coordinates, audit
    hold = np.arange(len(a)) % 3 == 0
    affine = cv2.estimateAffine2D(a[~hold], b[~hold], ransacReprojThreshold=2.)[0]
    projective = cv2.findHomography(a[~hold], b[~hold], cv2.RANSAC, 2.)[0]
    if affine is not None:
        coordinates['affine'] = cv2.transform(xy, affine).astype(np.float32)
        audit['affine'] = float(np.mean(np.linalg.norm(cv2.transform(a[hold], affine) - b[hold], axis=-1)))
    if projective is not None:
        projective_map = cv2.perspectiveTransform(xy, projective).astype(np.float32)
        if np.isfinite(projective_map).all() and np.linalg.norm(projective_map - xy, axis=-1)[area].max() <= 64.:
            coordinates['projective'] = projective_map
            audit['projective'] = float(np.mean(
                np.linalg.norm(cv2.perspectiveTransform(a[hold], projective) - b[hold], axis=-1)))
    return coordinates, audit


def scene(prev, plate, nxt, f, pictures):
    evidence, coordinates, geometry, cycle, donors = align(plate, (prev, nxt), f)
    area = mask(f) > 0.
    xy = grid(area.shape)
    target = gray(plate)
    fixed = target.astype(np.float32)
    measurements = []
    for donor, dense_map in zip(donors, coordinates):
        maps, audit = registration(target, donor, area, xy)
        maps['dense'] = dense_map
        brightness = {method: error(fixed, warp(donor.astype(np.float32), points), area)
                      for method, points in maps.items()}
        measurements.append((brightness, audit))
    a_to_b = flow(*donors)
    triangle_error = np.linalg.norm(coordinates[0] + warp(a_to_b, coordinates[0]) - coordinates[1], axis=-1)
    cycle_area = area & cycle[0] & cycle[1]
    change, valid = displacement(evidence, mask(f), geometry)
    candidate = interpolate(plate, strength(f) * change)
    delta = np.abs(candidate.astype(np.int16) - plate.astype(np.int16)).max(axis=-1)
    if np.any(delta[~area]):
        raise RuntimeError('proposal changed pixels beyond its inset mask')
    if f in (64, 74, 89):
        ix, iy, w, h = cv2.boundingRect(area.astype(np.uint8))
        select = np.s_[max(0, iy-14):iy+h+14, max(0, ix-14):ix+w+14]
        pictures[f] = np.hstack((plate[select], candidate[select]))
    return {
        'frame': f, 'mask_px': int(area.sum()), 'proposal_sha256': hashlib.sha256(candidate).hexdigest(),
        'brightness': [a for a, _ in measurements], 'sparse_check': [b for _, b in measurements],
        'cycle_overlap_px': int(cycle_area.sum()),
        'triangle_reject_pct': percent(triangle_error > 1.5, cycle_area) if cycle_area.any() else None,
        'valid_pct': percent(valid, area), 'edit_ge2_pct': percent(delta >= 2, area),
        'edit_max': int(delta.max()), 'edit_px': int(np.count_nonzero(delta)),
    }


def known_truth(plate):
    """Inject single known failures into pixels already seen in historical 010."""
    truth = gray(plate).astype(np.float32)
    center = blur(truth, 1.45)
    soft = blur(truth, 2.65)
    area = mask(74) > 0.
    xy = grid(area.shape)
    x, y = np.moveaxis(xy, -1, 0)
    ix, iy, w, h = cv2.boundingRect(area.astype(np.uint8))
    cx = ix + .50 * w
    cy = iy + .50 * h
    window = (abs(x - cx) < 26) & (abs(y - cy) < 17)
    obstruction = area & window
    clean = area & ~window
    correct = compare(center, truth, truth)
    fabricated = truth + 16. * np.sin((y - cy) * 1.3) * window
    wrong = compare(center, fabricated, truth)
    flash = np.where(window, np.minimum(truth + 64., 255.), truth)
    flat = np.full_like(center, 58.)
    checker = 14. * np.cos(x * np.pi / 2.) * np.cos(y * np.pi / 2.)
    added = compare(flat, flat + checker, flat + checker)
    start_shift = np.float32([[1., 0., 7.], [0., 1., -3.]])
    occluded = cv2.warpAffine(flash, start_shift, (area.shape[1], area.shape[0]),
                              borderMode=cv2.BORDER_REPLICATE)
    occluded_u8 = np.clip(np.rint(occluded), 0, 255).astype(np.uint8)
    center_u8 = np.rint(center).astype(np.uint8)
    coordinates = xy + flow(center_u8, occluded_u8)
    cycle = cycle_gate(coordinates, flow(occluded_u8, center_u8), xy)
    contaminated = warp(occluded, coordinates)
    with_cycle = center + .64 * (detail(contaminated) - detail(center)) * cycle
    without_cycle = center + .64 * (detail(contaminated) - detail(center))
    from_here = area.copy()
    from_here[:, :-19] = area[:, 19:]
    from_here[:, -19:] = False
    outside = area & ~from_here
    cross_border = source_gate(mask(74), xy + np.float32([19., 0.]))
    test_fold = xy.copy()
    test_fold[..., 0] += 4. * np.cos(x * .38)
    folding = area & (determinant(test_fold) <= 0.)
    low_light = compare(center, flash, truth)

    illumination = truth + 12.
    full_blend = center + .64 * (illumination - center)
    detail_blend = center + .64 * (detail(illumination) - detail(center))
    color = plate.astype(np.float32)
    color_center = blur(color, 1.45)
    color_donor = color + np.sin(x / 2.)[..., None] * np.float32([14., -3., -7.])
    rgb_delta = .64 * (detail(color_donor) - detail(color_center))
    gauge = rgb_delta[..., 0] - rgb_delta[..., 2]
    lum_delta = .64 * (detail(gray(color_donor)) - detail(gray(color_center)))
    luminance = color_center + lum_delta[..., None]
    luminance_gauge = (luminance[..., 0] - luminance[..., 2]) - (
        color_center[..., 0] - color_center[..., 2])

    shifted = warp(truth, xy + np.float32([0., 4.]))
    same_wrong = compare(center, shifted, shifted)
    median = np.median(np.stack((truth, soft, soft)), axis=0)
    sharp_center = compare(truth, soft, soft)
    preserved, _ = displacement(sharp_center, mask(74), area)
    high_grid = compare(center, center + checker, center + checker)
    edit, _ = displacement(correct, mask(74), area)
    unsharp = center + 1.25 * detail(center)

    def number(image):
        return error(image, np.zeros_like(image), area)

    return {
        '062': {'occluder_rejected_pct': percent(~cycle, obstruction),
                'clean_rejected_pct': percent(~cycle, clean),
                'occluder_mae_without': error(without_cycle, truth, obstruction),
                'occluder_mae_with': error(with_cycle, truth, obstruction)},
        '063': {'outside_without_gate_px': int((outside & area).sum()),
                'outside_with_gate_px': int((outside & cross_border).sum())},
        '064': {'cover_rejected_pct': percent(~low_light.photo, obstruction),
                'clean_rejected_pct': percent(~low_light.photo, clean)},
        '065': {'fake_single_mae': error(center + .64 * (wrong.donor[0] - wrong.base), truth, obstruction),
                'fake_dual_mae': error(center + .64 * (wrong.mean - wrong.base) * wrong.agree, truth, obstruction),
                'cover_rejected_pct': percent(~wrong.agree, obstruction),
                'clean_rejected_pct': percent(~wrong.agree, clean)},
        '066': {'artificial_detail_without_pct': percent(added.agree, area),
                'artificial_detail_with_pct': percent(added.agree & added.texture, area),
                'positive_retained_pct': percent(correct.texture, area)},
        '067': {'fold_px': int(folding.sum()), 'fold_rejected_pct': percent(~geom_gate(test_fold), folding),
                'translation_rejected_pct': percent(~geom_gate(xy + 4.), area)},
        '068': {'sharp_neighbors_pass_pct': percent(correct.energy, area),
                'soft_neighbors_pass_pct': percent(compare(center, soft, soft).energy, area)},
        '069': {'full_mix_lowpass_mae': error(blur(full_blend, 4.), blur(center, 4.), area),
                'detail_mix_lowpass_mae': error(blur(detail_blend, 4.), blur(center, 4.), area)},
        '070': {'bgr_chroma_drift_mae': number(gauge),
                'luma_chroma_drift_mae': number(luminance_gauge)},
        '071': {'joint_false_agreement_before_pct': percent(same_wrong.agree, area),
                'joint_false_agreement_after_pct': percent(same_wrong.agree & same_wrong.phase, area),
                'positive_retained_pct': percent(correct.phase, area)},
        '073': {'truth_temporal_median_mae': error(median, truth, area),
                'truth_guarded_mae': number(preserved)},
        '074': {'grid_accepted_before_pct': percent(high_grid.agree, area),
                'grid_accepted_after_pct': percent(high_grid.agree & high_grid.scale, area),
                'positive_retained_pct': percent(correct.scale, area)},
        '075': {'flat_edit_mae': number(edit), 'at_f54': number(strength(54) * edit),
                'at_f55': number(strength(55) * edit), 'at_f74': number(strength(74) * edit),
                'at_f94': number(strength(94) * edit), 'at_f95': number(strength(95) * edit)},
        '076': {'truth_mae': {name: error(test, truth, area) for name, test in
                              [('original', center), ('unsharp', unsharp), ('donors', center + edit)]},
                'edge_energy': {name: number(detail(test)) for name, test in
                                [('original', center), ('unsharp', unsharp), ('donors', center + edit)]}},
    }


def file_hash(path):
    with path.open('rb') as data:
        return hashlib.file_digest(data, 'sha256').hexdigest()


def decode_selected(source):
    wanted = sorted({f + d for f in SAMPLES for d in (-1, 0, 1)})
    if set(wanted) & set(HELD):
        raise RuntimeError('held frames in development decode')
    selection = 'select=' + '+'.join(f'eq(n\\,{n})' for n in wanted)
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', '1', '-filter_threads', '1',
               '-i', str(source), '-an', '-vf', selection, '-pix_fmt', 'bgr24', '-fps_mode', 'passthrough',
               '-threads', '1', '-frames:v', str(len(wanted)), '-f', 'rawvideo', '-']
    ordered = hashlib.sha256()
    frames = {}
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        try:
            for f in wanted:
                data = decoder.stdout.read(WIDTH * HEIGHT * 3)
                if len(data) != WIDTH * HEIGHT * 3:
                    raise RuntimeError(f'decode failed at F{f}')
                ordered.update(data)
                frames[f] = np.frombuffer(data, np.uint8).reshape((HEIGHT, WIDTH, 3))[ROI].copy()
            if decoder.stdout.read(1) or decoder.wait(timeout=15):
                raise RuntimeError('unverified decode completion')
        finally:
            if decoder.poll() is None:
                decoder.terminate()
    return frames, wanted, ordered.hexdigest()


def fresh_record(ledger, data):
    ledger.seek(0, 2)
    print(json.dumps(data, sort_keys=True), file=ledger, flush=True)
    os.fsync(ledger.fileno())


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def reserve(mode, source, ledger):
    ledger.seek(0)
    events = [json.loads(line) for line in ledger]
    attempts = [event for event in events if event['event'] == 'start']
    finished = {event['attempt']: event for event in events if event['event'] != 'start'}
    if any(a['attempt'] not in finished for a in attempts):
        raise RuntimeError('unresolved reservation')
    if any(a['mode'] == mode for a in attempts):
        raise RuntimeError(f'{mode} already reserved')
    source_hash = file_hash(source)
    protocol_hash = file_hash(EVIDENCE / 'protocol.md')
    script_hash = file_hash(Path(__file__))
    if source_hash != SOURCE_HASH or protocol_hash != PROTOCOL_HASH:
        raise RuntimeError('source or frozen protocol differs')
    successful = [a for a in attempts if finished[a['attempt']]['event'] == 'success']
    if mode == 'replay':
        if len(successful) != 1 or successful[0]['script_hash'] != script_hash:
            raise RuntimeError('replay requires one matching completed run')
    elif mode == 'retry':
        if len(attempts) != 1 or successful or attempts[0]['mode'] != 'run':
            raise RuntimeError('only one recorded technical recovery is allowed')
    elif attempts:
        raise RuntimeError('initial run already registered')
    ticket = {
        'event': 'start', 'utc': now(), 'attempt': len(attempts) + 1, 'mode': mode,
        'script_hash': script_hash, 'protocol_hash': protocol_hash, 'source_hash': source_hash,
        'budget': {'selected_frames': 30, 'scene_triplets': 10, 'known_truth_frame': 1,
                   'max_private_stills_per_run': 3, 'cv_threads': 1, 'decode_threads': 1,
                   'remote_jobs': 0, 'generated_media_jobs': 0},
    }
    fresh_record(ledger, ticket)
    return ticket


def evaluate(source):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(57)
    frames, wanted, decoded = decode_selected(source)
    pictures = {}
    scene_rows = [scene(frames[f-1], frames[f], frames[f+1], f, pictures) for f in SAMPLES]
    details = known_truth(frames[74])
    raw = [value for row in scene_rows for value in row['brightness']]
    median = {method: float(np.median([a[method] for a in raw])) for method in raw[0]}
    check = [a for row in scene_rows for a in row['sparse_check'] if {'affine', 'projective'} <= a.keys()]
    details.update({
        '057': {'direct_target_brightness_mae': median['direct'], 'pairs': len(raw)},
        '058': {'direct_mae': median['direct'], 'translation_mae': median['translation']},
        '059': {'translation_mae': median['translation'], 'affine_mae': median['affine'],
                'pairs_with_affine_audit': sum('affine' in a for row in scene_rows for a in row['sparse_check'])},
        '060': {'affine_mae': median['affine'], 'projective_mae': median['projective'],
                'pairs_with_both_audits': len(check),
                'affine_check_px': float(np.mean([a['affine'] for a in check])) if check else None,
                'projective_check_px': float(np.mean([a['projective'] for a in check])) if check else None},
        '061': {'affine_mae': median['affine'], 'dense_mae': median['dense']},
        '072': {'cycle_overlap_px': sum(row['cycle_overlap_px'] for row in scene_rows),
                'mean_extra_rejected_pct': float(np.mean(
                    [row['triangle_reject_pct'] for row in scene_rows if row['triangle_reject_pct'] is not None]))
                   if any(row['triangle_reject_pct'] is not None for row in scene_rows) else None},
    })
    details['076']['scene_frames_pass'] = sum(row['edit_ge2_pct'] >= 10. for row in scene_rows)
    details['076']['required_frames_pass'] = 3
    result = {'rounds': dict(sorted(details.items())), 'scene': scene_rows,
              'decoded_frame_indices': wanted, 'decoded_ordered_sha256': decoded,
              'still_bgr_sha256': {f: hashlib.sha256(pic).hexdigest() for f, pic in pictures.items()}}
    return result, pictures


def dump_json(path, data):
    with path.open('x') as output:
        json.dump(data, output, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        output.write('\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('run', 'replay', 'retry'))
    p.add_argument('source', type=Path)
    args = p.parse_args()
    PRIVATE.mkdir(parents=True, exist_ok=True)
    output = PRIVATE / ('replay.json' if args.mode == 'replay' else 'results.json')
    if output.exists():
        raise RuntimeError('result already exists')
    with (PRIVATE / 'reservation.jsonl').open('a+') as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ticket = reserve(args.mode, args.source, ledger)
        try:
            start = time.monotonic()
            result, pictures = evaluate(args.source)
            digest = hashlib.sha256(json.dumps(result, sort_keys=True, allow_nan=False).encode()).hexdigest()
            if args.mode == 'replay':
                expected = json.loads((PRIVATE / 'results.json').read_bytes())
                if expected['deterministic_sha256'] != digest:
                    raise RuntimeError('deterministic evidence differs')
            else:
                for frame, picture in pictures.items():
                    still = PRIVATE / f'compare-f{frame:03}.png'
                    if not cv2.imwrite(str(still), picture):
                        raise RuntimeError('private still write failed')
            units = 1024 ** (2 if sys.platform == 'darwin' else 1)
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units
            child_peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / units
            result.update(ticket=ticket, deterministic_sha256=digest, wall_s=round(time.monotonic()-start, 4),
                          own_peak_mib=round(peak, 2), child_peak_mib=round(child_peak, 2))
            dump_json(output, result)
            fresh_record(ledger, {'event': 'success', 'attempt': ticket['attempt'], 'utc': now(),
                                  'wall_s': result['wall_s'], 'deterministic_sha256': digest})
        except Exception as issue:
            fresh_record(ledger, {'event': 'failure', 'attempt': ticket['attempt'], 'utc': now(),
                                  'exception': type(issue).__name__})
            raise
    print(json.dumps({'mode': args.mode, 'deterministic_sha256': digest, 'wall_s': result['wall_s'],
                      'scene_frames_pass': result['rounds']['076']['scene_frames_pass']}))


if __name__ == '__main__':
    main()
