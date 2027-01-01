"""Bounded, read-only frame diagnosis for the Rainline historical lineage."""
import argparse
from contextlib import ExitStack
from fractions import Fraction
import math
import resource
import subprocess

from lab136 import ROOT, MEDIA, cv2, np, sha, dump, utc, Path, json, sys, time
from gauge007 import measure_span, ratio
from optic008 import analyze, stats, sensitivity
from recheck008 import FRAMES as BELT

PUBLIC = ROOT / 'research/336/stage'
PRIVATE = ROOT / '.local/b336/stage'
PROTOCOL_SHA = 'bdf91e2a02382fa630cad7a2c059e642b6f483a48a23fc9290042a91ce25bdd0'
SOURCES = dict(Full=ROOT / '.local/snapshot/research/2026-12-29-reframe/full/normal.mp4', **{
    name: MEDIA[key] for name, key in [('006', 6), ('007B', 7), ('008R', 8), ('009C', 9), ('010', 10)]},
    **{'008': MEDIA[8].with_name('Cineverse-Rainline-008.mp4'),
       '008C': MEDIA[8].with_name('Rainline-008-control.mp4')})
PINS = dict(zip(SOURCES, (
    '2d2774debe4bb434b309cb1747e600d233908a65c6c16984a8ddb8353cac33b5',
    '921facbd2bcbab748972dfc2d2da07b5283c7558a643c6e09f2517f655713eaa',
    '27fef2dbd66df4d8b14f724abd608daa4fdf0e4add01721adbb6054199efb0e1',
    '4d140ddafbf9c131d72b4aec97d604c86c1a0aeeaf9bb2ca77010814569701c9',
    '963f80528c2cce8140b1170507480b8ab516e2455b650381981d0b8fa1f15d27',
    'cfbf091055a3429fd820809b546a4ea49ff2b5e5e82004f632aac3209e566d40',
    '2b856f09b4ba2571971875993bdf2aa3126252e16cce2bc89419a1302b462870',
    '1d5e3cefb2791e0b83a23a27e9c80185ecd88aac447fb3c261df325bb9f5cab1',
)))
LANDMARKS = ROOT / 'research/007/measurements.json'
MAIN = tuple(SOURCES)[:6]
MID = (56, 60, 64)
F40 = (40, 56, 60, 64, 74)
# Visual search origins for late landing wheels, extending the F73 manual window by 2 frames.
LANDING = {73: ((323, 228), (551, 266)), 74: ((322, 223), (540, 262)),
           75: ((321, 218), (526, 252))}
# Approximate view coordinates for the F40–48 hub search. All observations come from template scores.
TAKEOFF = {40: ((484, 484), (815, 533)), 41: ((485, 487), (819, 535)),
           42: ((487, 489), (824, 535)), 43: ((489, 490), (829, 515)),
           44: ((489, 492), (830, 482)), 45: ((488, 483), (826, 451)),
           46: ((479, 452), (821, 410)), 47: ((468, 427), (810, 385)),
           48: ((457, 397), (798, 358))}


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 5) if math.isfinite(value) else None
    if isinstance(value, (np.bool_, np.integer)):
        return value.item()
    return value


def gray(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)


def patch(pixels, xy, radius):
    x, y = xy
    return pixels[y-radius:y+radius+1, x-radius:x+radius+1]


def blue(pixels):
    b, g, r = pixels.astype(np.float32).transpose(2, 0, 1)
    return b - (r + g) / 2


def match(src, dst, src_xy, dest_xy=None, half=12, radius=20):
    x, y = src_xy if dest_xy is None else dest_xy
    search = patch(dst, (x, y), half + radius)
    tpl = patch(src, src_xy, half)
    scores = cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED)
    _, quality, _, (u, v) = cv2.minMaxLoc(scores)
    return {'xy': (x + u - radius, y + v - radius), 'ncc': quality,
            'usable': quality >= .55 and 0 < u < 2 * radius and 0 < v < 2 * radius}


def valid(items):
    return all(item['usable'] for item in items)


def displacements(matches, points):
    return np.subtract([item['xy'] for item in matches], points)


def texture(g):
    p10, p90 = np.percentile(g, [10, 90])
    residual = g - cv2.GaussianBlur(g, (0, 0), 1.05)
    return {'p10': p10, 'p90': p90, 'relative_fine_rms': np.sqrt(np.mean(residual**2)) / max(4, p90-p10)}


def line_deviation(bgr):
    b, g, r = [channel.astype(np.int16) for channel in cv2.split(bgr[240:675, 675:1190])]
    y, x = np.nonzero((r > 100) & (g > 78) & (r - b > 45) & (g - b > 30) & (r >= g))
    x, y = x + 675, y + 240
    ref = x >= 901
    if ref.sum() < 40:
        return None
    fit_x = np.unique(x[ref])
    fit_y = np.array([np.median(y[x == col]) for col in fit_x])
    fit = np.polyfit(fit_x, fit_y, 1)
    y_offset = y - np.polyval(fit, x)
    run = np.unique(x[(x < 901) & (np.abs(y_offset) < 18)])
    if len(run) < 12:
        return None
    segments = np.split(run, np.flatnonzero(np.diff(run) > 12) + 1)
    start = max(segments, key=len)[0]
    near = (start + 2 <= x) & (x <= start + 7) & (np.abs(y_offset) < 18)
    return float(np.median(y_offset[near])) if near.sum() >= 4 else None


def car_mask(image):
    # A color silhouette fragment. The area is coarsely restricted to the blue body.
    roi = image[225:455, 535:975]
    mask = ((blue(roi) > 11.) & (roi[..., 0] > 30)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, shapes, centers = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return None
    label = 1 + int(shapes[1:, cv2.CC_STAT_AREA].argmax())
    if shapes[label, cv2.CC_STAT_AREA] < 100:
        return None
    return labels == label, centers[label]


def mask_change(a, b):
    if a is None or b is None:
        return None
    a, ca = a
    b, cb = b
    offset = ca - cb
    shift = np.float32([[1, 0, offset[0]], [0, 1, offset[1]]])
    b = cv2.warpAffine(b.astype(np.uint8), shift, a.shape[::-1], flags=cv2.INTER_NEAREST) > 0
    return 1 - np.count_nonzero(a & b) / np.count_nonzero(a | b)


def obstacle(bgr, y, xy, wheel_radius):
    x, cy = xy
    y0, y1 = cy + 18, min(768, cy + 122)
    x0, x1 = x - 82, x + 94
    roi = bgr[y0:y1, x0:x1]
    luminance = y[y0:y1, x0:x1]
    mask = (roi.max(axis=2) - roi.min(axis=2) <= 42) & (luminance >= 140)
    count, labels, stats_, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    candidates = []
    for label in range(1, count):
        width, height, area = stats_[label, 2:5]
        if area >= 60 and width >= 10 and height >= 3 and width >= .8*height:
            yy, xx = np.where(labels == label)
            distance = abs(float(np.hypot(xx+x0-x, yy+y0-cy).min()) - wheel_radius)
            candidates.append({'area_px': int(area), 'radial_gap_px': distance})
    return min(candidates, key=lambda a: a['radial_gap_px'], default=None)


def roof_ridge(gray_frame, f, x0=450):
    ys = np.arange(305, 334) - round((f-73)*2)
    xs = np.arange(x0, x0+32)
    strip = gray_frame[ys[:, None], xs]
    gradient = np.abs(np.diff(strip, axis=0))
    high = gradient.max(axis=0)
    peak = np.argmax(gradient, axis=0)
    significant = (gradient[1:-1] > gradient[:-2]) & (gradient[1:-1] >= gradient[2:]) & (gradient[1:-1] >= 6)
    return {'strength': np.median(high), 'position_sd_px': np.std(peak),
            'fraction_one_peak': np.mean(significant.sum(axis=0) == 1)}


def corner_quality(g, xy):
    values = []
    for dx, dy in ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)):
        local = patch(g, (xy[0]+dx, xy[1]+dy), 9)
        norm = (local-local.mean()) / max(1., float(local.std()))
        corner = cv2.cornerMinEigenVal(norm, 5, ksize=3)
        values.append(float(np.median(corner[4:-4, 4:-4])))
    return np.median(values), np.ptp(values)


def verify_clock(path):
    args = ['ffprobe', '-v', 'error', '-threads', '1', '-protocol_whitelist', 'file',
            '-select_streams', 'v:0', '-show_streams', '-show_frames', '-show_entries',
            'stream=width,height,sample_aspect_ratio,time_base:frame=pts', '-of', 'json', str(path)]
    probe = json.loads(subprocess.check_output(args, timeout=10))
    clock, = probe['streams']
    sar = clock.get('sample_aspect_ratio')
    raster = clock['width'], clock['height']
    valid_sar = sar == '1:1' or (sar is None and path == SOURCES['Full'])
    stamps = [Fraction(clock['time_base']) * int(row['pts']) for row in probe['frames']]
    if raster != (1344, 768) or not valid_sar or len(stamps) < 76 or stamps[:76] != [Fraction(f, 24) for f in range(76)]:
        raise ValueError('historical raster or 24 Hz PTS differs')
    return {'frames': len(stamps), 'first': str(stamps[0]), 'frame_75': str(stamps[75]),
            'sar_metadata': sar, 'analysis_sar': '1:1'}


def matched_frames():
    with ExitStack() as stack:
        caps = {}
        for name, path in SOURCES.items():
            cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
            stack.callback(cap.release)
            if not cap.isOpened():
                raise ValueError(f'decode open failed for {name}')
            caps[name] = cap
        for f in range(76):
            images = {}
            for name, cap in caps.items():
                if not cap.grab():
                    raise ValueError(f'missing frame {name} F{f}')
                if f >= 40:
                    ok, image = cap.retrieve()
                    if not ok or image.shape != (768, 1344, 3):
                        raise ValueError(f'bad frame {name} F{f}')
                    images[name] = image
            if f >= 40:
                yield f, images, {key: gray(image) for key, image in images.items()}


def opening(out, images, luminance, observed):
    door, glass, road, wall = (650, 465), (748, 396), (1050, 650), (1080, 120)
    regions = {'door': door, 'glass': glass, 'road': road, 'wall': wall}
    out[137] = {name: {region: np.median(patch(luminance[name], point, 8))
                       for region, point in regions.items()} for name in MAIN}
    out[139] = {name: {region: np.median(blue(patch(images[name], point, 8)))
                       for region, point in regions.items()} for name in MAIN}
    out[152] = {name: {region: np.median(blue(patch(images[name], point, 8)) /
                                         np.maximum(patch(luminance[name], point, 8), 12))
                       for region, point in regions.items()} for name in MAIN}
    y, x = np.mgrid[-14:15, -14:15]
    d = np.hypot(x, y)
    # An outward sector limits bleed from the blue body itself.
    outside = (d >= 6) & (d <= 14) & (x > 0)
    out[140] = {}
    for name in MAIN:
        center = (905, 476) if name in ('Full', '006') else (894, 477)
        g = patch(luminance[name], center, 14)
        core = np.percentile(g[d <= 5], 90)
        out[140][name] = {'core_p90': core, 'outer_to_core': g[outside].mean()/max(1, core),
                          'road_mean': patch(luminance[name], (1015, 550), 7).mean()}
    out[141], out[143] = {}, {}
    for stage, points in observed.items():
        spans = {key: measure_span(points[a], points[b], vertical) for key, a, b, vertical in (
            ('light', 'near_lamp_upper_outer', 'far_lamp_upper_visible_tip', False),
            ('axles', 'near_rear_hub', 'near_front_hub', False),
            ('rear', 'rear_rim_top', 'rear_rim_bottom', True),
            ('front', 'front_rim_top', 'front_rim_bottom', True))}
        out[141][stage] = {'light_px_and_error': spans['light'], 'axle_px_and_error': spans['axles'],
                           'light_over_axle': ratio(spans['light'], spans['axles'])}
        out[143][stage] = {key: spans[key] for key in ('rear', 'front')}
    point_names = ('near_rear_hub', 'near_front_hub', 'near_lamp_upper_outer', 'far_lamp_upper_visible_tip')
    base = [tuple(observed['006'][key][:2]) for key in point_names]
    out[141]['template_aux'] = {}
    for name in MAIN:
        found = [match(luminance['006'], luminance[name], xy) for xy in base]
        if valid(found):
            rear, front, left, right = [hit['xy'] for hit in found]
            out[141]['template_aux'][name] = math.dist(left, right)/math.dist(rear, front)
        else:
            out[141]['template_aux'][name] = None
    locations = base[:2] + [(1067, 135), (1110, 587)]
    out[142] = {}
    for name in MAIN:
        found = [match(luminance['006'], luminance[name], xy) for xy in locations]
        offsets = displacements(found, locations)
        out[142][name] = {'ncc': [hit['ncc'] for hit in found], 'offsets_px': offsets,
                          'all_usable': valid(found), 'axle_delta_px': math.dist(found[0]['xy'], found[1]['xy']) - math.dist(*base[:2])}


def airborne(out, f, images, luminance, landmarks):
    wheels = [tuple(landmarks['006']['frames'][str(f)]['landmarks_xy_radius_px'][key][:2]) for key in (
        ('near_rear_hub', 'near_front_hub') if f == 40 else
        ('upper_rear_hub', 'upper_front_hub', 'lower_rear_hub', 'lower_front_hub'))]
    light = (905, 476)
    for name in (*MAIN, '008C'):
        g = luminance[name]
        found = [match(luminance['006'], g, xy) for xy in wheels[:2]]
        local = [patch(g, hit['xy'], 9) for hit in found if hit['usable']]
        if f in MID:
            out.setdefault(138, {}).setdefault(f, {})[name] = {
                'clip_fraction': np.mean([np.mean(p >= 250) for p in local]) if local else None,
                'wheel_count': len(local)}
            out.setdefault(149, {}).setdefault(f, {})[name] = [texture(p)['relative_fine_rms'] for p in local]
        annulus = np.hypot(*np.mgrid[-25:26, -25:26]) >= 21
        out.setdefault(148, {}).setdefault(f, {})[name] = [
            np.percentile(patch(g, hit['xy'], 9), 90) - np.median(patch(g, hit['xy'], 25)[annulus])
            for hit in found if hit['usable']]
        if name == '008C':
            continue
        if f == 40:
            out.setdefault(138, {}).setdefault(f, {})[name] = {'lamp_clip_fraction': np.mean(patch(g, light, 14) >= 250)}
            continue
        upper = np.array(wheels[:2])
        lower = np.array(wheels[2:])
        paint = tuple(np.rint(upper.mean(axis=0)*.78 + lower.mean(axis=0)*.22).astype(int))
        floor = tuple(np.rint((upper.mean(axis=0)+lower.mean(axis=0))*.5).astype(int))
        out.setdefault(150, {}).setdefault(f, {})[name] = {
            'panel': texture(patch(g, paint, 10)), 'road': texture(patch(g, (1050, 630), 10))}
        out.setdefault(151, {}).setdefault(f, {})[name] = {
            'floor': texture(patch(g, floor, 14)), 'road': texture(patch(g, (1050, 630), 14)),
            'rim': texture(local[0]) if local else None}
        if name in ('Full', '006', '008R', '010'):
            readings = [corner_quality(g, wheel) for wheel in wheels]
            out.setdefault(161, {}).setdefault(f, {})[name] = {
                'near_values': readings[:2], 'far_values': readings[2:],
                'far_near_score_ratio': np.median([a[0] for a in readings[2:]]) /
                                         max(1.e-8, np.median([a[0] for a in readings[:2]]))}


def branch(out, f, images, y, landmarks):
    if 52 <= f <= 68:
        out.setdefault(144, {})[f] = {name: line_deviation(images[name]) for name in SOURCES}
    if f in MID:
        points = [tuple(landmarks['006']['frames'][str(f)]['landmarks_xy_radius_px'][key][:2])
                  for key in ('upper_rear_hub', 'upper_front_hub')]
        out.setdefault(145, {})[f] = {name: np.mean([np.abs(patch(y[name], xy, 19)-patch(y['006'], xy, 19)).mean()
                                                  for xy in points]) for name in ('007B', '008C', '008R')}
    if f in LANDING:
        points = list(LANDING[f]) + [(1067, 135), (1110, 587)]
        out.setdefault(146, {})[f] = {}
        for name in ('007B', '008', '008R', '009C', '010'):
            hits = [match(y['008C'], y[name], xy, radius=23) for xy in points]
            out[146][f][name] = {'offsets_px': displacements(hits, points), 'usable': valid(hits),
                                 'ncc': [hit['ncc'] for hit in hits]}
        out.setdefault(154, {})[f] = {}
        for name in ('008C', '008', '008R', '009C', '010'):
            delta = np.abs(y[name] - y['006']) >= 8
            out[154][f][name] = {'reveal_fraction': delta[136:232, 645:711].mean(),
                                 'outside_fraction': delta[136:232, 900:966].mean()}
        out.setdefault(158, {})[f] = {name: {'roof': roof_ridge(g, f), 'road': roof_ridge(g, f, x0=905)}
                                      for name, g in y.items()}
    if f == 73:
        src, cand, _ = BELT[f]
        out[147] = {}
        for name, chord in [('006', src), ('007B', src), ('008C', src), ('008', cand), ('008R', cand)]:
            *_, primary, secondary = analyze(y[name], chord)
            out[147][name] = {'coverage': stats(primary, secondary, chord)['two_ridge_coverage'],
                              'anchor_range': sensitivity(y[name], chord)}
    if 69 <= f <= 75:
        base_blue = images['006'].astype(np.int16)
        base_warm = base_blue[..., 2] - base_blue[..., 0]
        out.setdefault(155, {})[f] = {}
        for name in ('007B', '008C', '008R', '009C', '010'):
            img = images[name].astype(np.int16)
            warm = img[..., 2] - img[..., 0]
            hits = (warm>=18) & (warm-base_warm>=12) & (y[name]-y['006']>=12)
            out[155][f][name] = {'contact_warm_px': hits[287:414, 312:642].sum(),
                                 'road_warm_px': hits[287:414, 820:1150].sum()}
    if 52 <= f <= 68 or 70 <= f <= 75:
        hits = np.abs(y['009C'] - y['008R']) >= 6
        out.setdefault(159, {})[f] = {'window_fraction': hits[248:325, 376:507].mean(),
                                      'outside_car_fraction': hits[116:200, 353:635].mean()}
    if f in (40, 56, 64, 74):
        src, dst = y['009C'], y['010']
        d = dst - src
        out.setdefault(160, {})[f] = {
            'car_field_delta': np.median(d[255:326, 445:625] if f != 40 else d[420:476, 597:706]),
            'road_delta': np.median(d[585:685, 953:1085]), 'wall_delta': np.median(d[100:153, 960:1092]),
            'whole_frame_pearson': np.corrcoef(src[::4, ::4].ravel(), dst[::4, ::4].ravel())[0, 1]}


def run_pixels():
    clock = {name: verify_clock(path) for name, path in SOURCES.items()}
    landmarks = json.loads(LANDMARKS.read_text())
    data = {}
    previous = None
    tracked = {}
    for f, images, y in matched_frames():
        branch(data, f, images, y, landmarks)
        if f == 40:
            opening(data, images, y, {name: read['frames']['40']['landmarks_xy_radius_px'] for name, read in landmarks.items()})
        if f == 40 or f in MID:
            airborne(data, f, images, y, landmarks)
        if 42 <= f <= 48:
            masks = {name: car_mask(images[name]) for name in ('Full', '006', '007B', '010')}
            if f > 42:
                old_masks, old_road = previous
                data.setdefault(153, {})[f] = {name: {'car_chroma_mask_residual': mask_change(old_masks[name], mask),
                    'road_gray_mad': np.abs(old_road[name]-y[name][520:705, 975:1200]).mean()} for name, mask in masks.items()}
            previous = masks, {name: y[name][520:705, 975:1200].copy() for name in masks}
        if f <= 45:
            rear, front = TAKEOFF[f]
            data.setdefault(156, {})[f] = {name: {'front': obstacle(images[name], y[name], front, 40),
                'rear': obstacle(images[name], y[name], rear, 36)} for name in ('Full', '006', '007B', '008R', '010')}
        if f <= 48:
            data.setdefault(157, {})[f] = {}
            for name in ('Full', '006', '007B', '008R', '010'):
                origins = TAKEOFF[f]
                current = y[name]
                if f == 40:
                    hits = [{'xy': xy, 'ncc': 1., 'usable': True} for xy in origins]
                else:
                    old, located = tracked[name]
                    hits = [match(old, current, orig, dest_xy=guess, half=12, radius=24)
                            for orig, guess in zip(located, origins)]
                # Avoid a cascading lock-on after any failed match.
                located = [hit['xy'] if hit['usable'] else guess for hit, guess in zip(hits, origins)]
                tracked[name] = current, located
                data[157][f][name] = {'front_minus_rear_y_px': located[1][1]-located[0][1] if valid(hits) else None,
                                     'ncc': [hit['ncc'] for hit in hits]}
    return clock, data


def median_present(values):
    valid_values = [value for value in values if value is not None]
    return float(np.median(valid_values)) if valid_values else None


def decisions(data):
    lines = (PUBLIC / 'protocol.md').read_text().splitlines()
    questions = {int(parts[1]): parts[2:4] for line in lines if line.startswith('|1')
                 for parts in [line.split('|')]}
    out = {}

    def record(n, condition, accept, reject, **summary):
        question, control = questions[n]
        out[n] = {'question': question, 'control': control, 'criterion_met': bool(condition),
                  'decision': accept if condition else reject, 'summary': summary, 'readings': data[n]}

    d = data[137]
    shifts = {key: d['006'][key]-d['Full'][key] for key in ('door', 'road', 'wall')}
    record(137, min(shifts['wall'], shifts['road'])>=3,
           '006 先抬亮了本窗两处背景，车内亮度须用 Full 复核。',
           '两处背景未共同过门槛，保留局部色调差，不能归为整体抬升。', delta_levels=shifts)
    d = data[138]
    clip = {k: median_present(row[k]['clip_fraction'] for f, row in d.items() if f in MID) for k in MAIN}
    clipping = [v-clip['Full'] for v in clip.values() if v is not None] if clip['Full'] is not None else []
    record(138, bool(clipping) and max(clipping)>=.05,
           '存在后期硬白增量，追查首个超限版。', '硬白剪切无足够证据，继续检验未剪切的亮度和细纹。',
           median_clip_fraction=clip)
    d = data[139]
    shifts = {key: d['006'][key]-d['Full'][key] for key in ('door', 'road', 'glass')}
    record(139, shifts['door']>=3 and all(shifts['door']-shifts[k]>=3 for k in ('road','glass')),
           '006 对蓝漆窗口有额外蓝偏，保留颜色回归。', '不能用单独增强蓝漆解释 006 的颜色变化。',
           delta_blue_excess_levels=shifts)
    d = data[140]
    # Correct the post/pre halo ratio by the multiplicative reading in the cold patch.
    baseline = d['Full']['outer_to_core']
    road_ratio = d['006']['road_mean']/max(d['Full']['road_mean'], 1.)
    improvement = d['006']['outer_to_core'] - baseline*road_ratio
    record(140, improvement>=.05, '006 灯外测到额外光晕，保留局部光学回归。',
           '灯外比值不足以把边缘柔化归给 006 的灯晕。', corrected_halo_change=improvement)
    d = data[141]
    before, after = [d[key]['light_over_axle'] for key in ('006','007B')]
    record(141, after['placement_range'][0]>before['placement_range'][1],
           '007B 扩大 F40 的近侧屏幕灯端比例，作为比例后期正例。',
           'F40 未能分开两版比例区间，保留车宽争议。', lamp_over_axle=[before, after])
    d = data[142]['007B']
    max_bg = max(np.linalg.norm(delta) for delta in d['offsets_px'][2:])
    record(142, d['all_usable'] and abs(d['axle_delta_px'])>=8 and max_bg<=2,
           '007B 轴距缩放不是共同镜移，宜拆开车宽和纵向缩短。',
           '轴距差未通过独立背景零位移对照。', axle_delta_px=d['axle_delta_px'], background_max_px=max_bg)
    d = data[143]
    spans = {rim: {'change_px': d['007B'][rim][0]-d['006'][rim][0],
                   'endpoint_error_px': d['007B'][rim][1]+d['006'][rim][1]} for rim in ('rear','front')}
    record(143, any(abs(item['change_px'])>item['endpoint_error_px'] for item in spans.values()),
           '007B 局部垂径改变需与车宽共同回归。', '垂径变化未超人工误差，禁止把形变视为整体放大。',
           rim_spans=spans)
    d = data[144]
    worse = [f for f, row in d.items() if all(row[k] is not None for k in ('006','007B','008C'))
             and all(abs(row['007B'])-abs(row[k])>2 for k in ('006','008C'))]
    record(144, len(worse)>=2, '007B 牵动黄线，继续使用 008C/008R 的退出约束。',
           '本检测未足够复现弯折，保留历史 F64 判词，禁用画面未见误差的结论。',
           worse_frames=worse, frame_64=d[64])
    d = data[145]
    restored = [f for f, row in d.items() if max(row['008C'], row['008R'])<.5*row['007B']
                and abs(row['008C']-row['008R'])<=1]
    record(145, len(restored)==len(MID), '轮缘邻域回归已在 008C 出现，归于宽度修正退出。',
           '三帧未共同满足回归门槛，编辑归属保留未定。', restored_frames=restored)
    d = data[146]
    displaced = []
    for f, versions in d.items():
        row = versions['008R']
        offsets = row['offsets_px']
        if row['usable'] and min(offsets[:2, 1])>=6 and np.ptp(offsets[:2, 1])<=3 and np.linalg.norm(offsets[2:], axis=1).max()<=2:
            displaced.append(f)
    record(146, len(displaced)>=2, '008R 引入局部整车下沉，不能用该位移当作 Full 接地点。',
           '本窗未定位可靠的额外下沉，保留范围外旧观察。', displaced_frames=displaced)
    d = data[147]
    record(147, d['008R']['anchor_range'][1]<d['008']['anchor_range'][0],
           '去掉描边后双脊覆盖稳定下降，保留为表面处理的直接收益。',
           'F73 的去描边变化没有跨过锚点误差，亮脊不单独作为损伤证据。',
           anchor_ranges={key: row['anchor_range'] for key, row in d.items()})
    d = data[148]
    contrast = {key: [median_present(d[40][key]), median_present(v for f in MID for v in d[f][key])] for key in MAIN}
    source, current = [contrast[key] for key in ('Full','010')]
    whitening = all(v is not None for v in source+current) and source[1]-source[0]>=8 and current[1]>current[0]
    record(148, whitening, '亮白局部对比的增强在 Full 已有，优先返回源前。',
           '这组局部对比未共同复现起飞后的亮白增强，仍保留人工泛白观察。',
           upright_and_airborne_levels=contrast)
    d = data[149]
    med = {key: median_present(v for f in MID for v in d[f][key]) for key in MAIN}
    # 008C is added below from the same frame matcher as the six main stages.
    med['008C'] = median_present(v for f in MID for v in d[f]['008C'])
    loss = {key: 1-med[key]/med['006'] if med[key] is not None and med['006'] else None for key in ('007B','008C')}
    record(149, all(v is not None for v in loss.values()) and loss['007B']>=.20 and abs(loss['008C'])<.10,
           '007B 的轮芯局部插值是细纹损失候选。', '禁止单凭 007B 插值解释轮毂细纹不足。',
           normalized_fine_loss=loss, median_relative_fine_rms=med)
    d = data[150]
    loss = {key: 1 - np.median([d[f]['006'][key]['relative_fine_rms'] / max(1.e-8, d[f]['Full'][key]['relative_fine_rms'])
                              for f in MID]) for key in ('panel','road')}
    record(150, loss['panel']>=.20 and loss['panel']-loss['road']>=.10,
           '006 抑制近侧漆面块的相对细纹，保留 Full 重新审材质。',
           '不能把腾空时的局部平整感归为 006 选择性软化。', normalized_fine_loss=loss)
    d = data[151]
    span = {key: np.median([d[f][key]['floor']['p90']-d[f][key]['floor']['p10'] for f in MID]) for key in MAIN}
    ratio_ = {key: median_present(d[f][key]['floor']['relative_fine_rms']/max(1.e-8,d[f][key]['rim']['relative_fine_rms'])
                                  for f in MID if d[f][key]['rim'] is not None) for key in MAIN}
    record(151, span['010']-span['Full']>=6 and ratio_['010'] is not None and ratio_['010']<.60,
           '底部局部增反差后仍缺细纹，优先补源观察。',
           '未同时量到提高跨度和持续低细纹，暗部与原有纹理损失仍不可分。',
           floor_luma_span=span, floor_rim_texture_ratio=ratio_)
    d = data[152]
    separation = {k: abs(row['door']-row['glass']) for k, row in d.items()}
    delta = separation['010']-separation['009C']
    backdrop = abs(d['010']['road']-d['009C']['road'])
    record(152, delta>=.04 and delta>backdrop, '010 增加了开场两样区的颜色分离，保留作摄影对照。',
           '010 未扩大门玻的局部颜色分离到门槛，材质回到源证据。', separation=separation, delta=delta)
    d = data[153]
    totals = {}
    for name in ('Full','006','007B','010'):
        observed = {f: row[name]['car_chroma_mask_residual'] for f, row in d.items()
                    if row[name]['car_chroma_mask_residual'] is not None}
        if observed:
            at = max(observed, key=observed.get)
            totals[name] = {'peak_frame': at, 'peak_residual': observed[at], 'median': np.median(list(observed.values())),
                            'paired_road_gray_mad': d[at][name]['road_gray_mad']}
    source, next_ = totals.get('Full'), totals.get('006')
    shape = (source and next_ and abs(source['peak_frame']-next_['peak_frame'])<=1
             and 43<=source['peak_frame']<=46 and source['peak_residual']>=.35
             and source['peak_residual']>=1.5*source['median'])
    record(153, shape, '源内蓝色轮廓代理已有同窗突变，查原片姿态与遮挡。',
           '未找到跨版本一致且超门槛的轮廓跳变；保留透视、遮挡和颜色掩码混淆。', peaks=totals)
    d = data[154]
    marked = [f for f, row in d.items() if row['008R']['reveal_fraction']-row['008R']['outside_fraction']>=.08
              and row['008C']['reveal_fraction']-row['008C']['outside_fraction']<.08]
    record(154, bool(marked), '008 分支确实改动了银车候选显露带，优先核实遮挡外观。',
           '未在候选显露窗里分离出 008R 的编辑影响。', affected_frames=marked)
    d = data[155]
    marked = []
    for f, row in d.items():
        cur = row['007B']['contact_warm_px']
        if cur>=30 and cur>=3*row['007B']['road_warm_px'] and max(row[k]['contact_warm_px'] for k in ('008C','008R')) < cur/2:
            marked.append(f)
    record(155, bool(marked), '暖亮变化可定位 007B 特效，禁用作摩擦证据。',
           '暖亮变化未通过对照，不给特效或摩擦定点。', frames=marked,
           contact_counts={k: max(row[k]['contact_warm_px'] for row in d.values()) for k in d[69]})
    d = data[156]
    mark = {key: [f for f,row in d.items() if row[key]['front'] and row[key]['front']['radial_gap_px']<=14
                  and (not row[key]['rear'] or row[key]['rear']['radial_gap_px']>14)] for key in d[40]}
    record(156, bool(mark['Full']), 'Full 存在前轮邻近的亮块弱读数；保留遮挡与实际接触未知。',
           '固定亮块规则未在 Full 独立辨出轮墩；保留原人工投影邻近。', proximity_candidates=mark)
    d = data[157]
    onset = {}
    for key in d[40]:
        baseline_y = d[40][key]['front_minus_rear_y_px']
        onset[key] = next((f for f,row in d.items() if row[key]['front_minus_rear_y_px'] is not None
                           and baseline_y-row[key]['front_minus_rear_y_px']>=15), None)
    recovered = onset['Full'] is not None and onset['006'] is not None and abs(onset['Full']-onset['006'])<=1
    record(157, recovered, '前轮相对后轮的画面上抬已见于 Full 与 006，不能归给 007B。',
           '未能独立重读相同源时序，不以人工搜索起点替代像素证据。', onset_frame=onset)
    d = data[158]
    stable = {}
    for key in SOURCES:
        stable[key] = [f for f, versions in d.items() if versions[key]['roof']['fraction_one_peak']>=.5
                       and versions[key]['roof']['position_sd_px']<=3
                       and versions[key]['roof']['strength']>=2*versions[key]['road']['strength']]
    record(158, len(stable['010'])>=2, '010 顶缘在该窗口可沿短段定位，保留接触判词为未知。',
           '010 未得到连续两个清楚的顶缘截面，停止用阴影判接触。', stable_frames=stable)
    d = data[159]
    pre = np.median([row['window_fraction'] for f,row in d.items() if f<70])
    peak_f = max((f for f in d if f>=70), key=lambda f:d[f]['window_fraction'])
    peak = d[peak_f]
    record(159, peak['window_fraction']-pre>=.05 and peak['outside_car_fraction']<=peak['window_fraction']/3,
           '009C 局部可见变化位于近窗区，可单独回归；整个车体修复仍不成立。',
           '009C 近窗区增量未越过阈值，不能单凭局部涂层判断折痕。',
           baseline_window_fraction=pre, peak_frame=peak_f, peak=peak)
    d = data[160]
    marked = [f for f,row in d.items() if row['whole_frame_pearson']>=.98 and
              abs(row['road_delta'])>=2 and abs(row['wall_delta'])>=2 and row['road_delta']*row['wall_delta']>0]
    record(160, len(marked)>=3, '旧段广域变化符合整镜镜头响应，后段街景重建不可解释 F40–75。',
           '背景响应没跨过冻结门槛，整镜 Lens 的处理边界按源代码保留。', frames=marked)
    d = data[161]
    far_near = {key: median_present(row[key]['far_near_score_ratio'] for row in d.values()) for key in ('Full','006','008R','010')}
    quality = all(value>=.6 for value in far_near.values())
    record(161, quality, '局部归一角点读数可比；仍依赖人工判轮轴、遮挡和身份。',
           '归一对比后仍有远侧观察不足，缺测轮点不得拿来约束物理。', far_near_corner_quality_ratio=far_near)
    return plain(out)


def command(mode, directory, recover_failed=False):
    protocol = PUBLIC / 'protocol.md'
    if sha(protocol) != PROTOCOL_SHA:
        raise ValueError('frozen protocol changed')
    source_hashes = {name: sha(path) for name, path in SOURCES.items()}
    if source_hashes != PINS:
        raise ValueError('historical input digest changed')
    observed_dependencies = [ROOT / 'research/336/plan.md', protocol, LANDMARKS,
        ROOT / 'research/008/optics.json', ROOT / 'research/001/README.md', ROOT / 'research/006/sealed.md',
        Path(__file__).resolve(), *(ROOT / 'tools' / (name+'.py') for name in ('lab136','gauge007','optic008','recheck008'))]
    inputs = {str(path.relative_to(ROOT)): sha(path) for path in observed_dependencies}
    run = directory / mode
    original = directory / ('repair' if (directory / 'repair/done.json').exists() else 'trial')
    if recover_failed and (mode != 'replay' or not all((directory / slot / 'error.json').is_file()
                                                         for slot in ('trial', 'repair'))):
        raise ValueError('recovery requires failed trial and repair and uses the remaining replay slot')
    if mode == 'replay' and not recover_failed:
        expected = json.loads((original / 'done.json').read_text())
        if inputs != expected['inputs'] or source_hashes != expected['media_sha256']:
            raise ValueError('replay requires matching frozen inputs')
    if mode == 'repair' and not (directory / 'trial/error.json').is_file():
        raise ValueError('repair requires a recorded trial error')
    run.mkdir(parents=True, exist_ok=False)
    ticket = dict(mode=mode, recovery_in_replay_slot=recover_failed, start=utc(),
                  inputs=inputs, media_sha256=source_hashes,
                  wall_budget_s=120, peak_budget_mib=768, threads=1, generated_media=0, network_requests=0,
                  python=sys.version.split()[0], numpy=np.__version__, opencv=cv2.__version__)
    dump(run / 'ticket.json', ticket)
    start = time.monotonic()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    status = 'error'
    try:
        clock, observations = run_pixels()
        dump(run / 'results.json', dict(clock=clock, rounds=decisions(observations)))
        ticket['result_sha256'] = sha(run / 'results.json')
        if mode == 'replay' and not recover_failed and ticket['result_sha256'] != expected['result_sha256']:
            raise ValueError('replay result differs')
        status = 'done'
    except BaseException as error:
        ticket['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        final_use = resource.getrusage(resource.RUSAGE_SELF)
        ticket.update(stop=utc(), wall_s=round(time.monotonic()-start, 4),
                      cpu_s=round(final_use.ru_utime+final_use.ru_stime-usage.ru_utime-usage.ru_stime, 4),
                      peak_mib=round(final_use.ru_maxrss/(1024**(2 if sys.platform=='darwin' else 1)), 2))
        if status == 'done' and (ticket['wall_s'] > 120 or ticket['peak_mib'] > 768):
            status = 'error'
            ticket['error'] = 'preallocated wall-clock or memory budget exceeded'
        dump(run / (status+'.json'), ticket)
    if status != 'done':
        raise ValueError(ticket['error'])
    print(mode, ticket['wall_s'], ticket['peak_mib'], ticket['result_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('trial','repair','replay'))
    parser.add_argument('--work', type=Path, default=PRIVATE)
    parser.add_argument('--recover-failed', action='store_true',
                        help='use one remaining replay reservation after two recorded technical failures')
    args = parser.parse_args()
    if not args.work.resolve().is_relative_to(PRIVATE.resolve()):
        parser.error('work must be under the local-only stage directory')
    command(args.mode, args.work, args.recover_failed)
