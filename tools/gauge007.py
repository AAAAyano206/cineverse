"""Measure manually identified vehicle landmarks on the same 007 shot.

Without --points, write coordinate guides and a blank point template. Each point
is [x, y, radius_px] in unscaled pixels. Use null when a landmark is obscured.
Measure rim edges at the highest and lowest visible points. Mark the near lamp's
upper outside corner and the upper tip of the far lamp's visible sliver. Mark
the lower windshield glass corners where they meet the pillars. During the
roll, upper and lower identify the two wheel pairs by screen position.
"""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np

from audit import file_hash, probe

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / '.local/006/screening/Cineverse-Rainline.mp4'
WIDTH, HEIGHT, FPS, FRAME_COUNT = 1344, 768, 24, 96
EARLY = (0, 20, 32, 40)
FLIP = (56, 60, 64, 72)
SAMPLES = EARLY + FLIP
EARLY_SPANS = {
    'near_wheelbase': ('near_rear_hub', 'near_front_hub'),
    'rear_rim_height': ('rear_rim_top', 'rear_rim_bottom'),
    'front_rim_height': ('front_rim_top', 'front_rim_bottom'),
    'visible_lamp_span': ('near_lamp_upper_outer', 'far_lamp_upper_visible_tip'),
    'windshield_lower_span': ('near_windshield_lower_corner', 'far_windshield_lower_corner'),
}
FLIP_SPANS = {
    'upper_wheelbase': ('upper_rear_hub', 'upper_front_hub'),
    'lower_wheelbase': ('lower_rear_hub', 'lower_front_hub'),
    'front_axle_span': ('upper_front_hub', 'lower_front_hub'),
    'rear_axle_span': ('upper_rear_hub', 'lower_rear_hub'),
}
COLORS = [(90, 225, 255), (90, 185, 255), (80, 130, 255), (100, 255, 110), (240, 160, 110)]


def span_specs(frame):
    return EARLY_SPANS if frame in EARLY else FLIP_SPANS


def video_frames(path):
    info = probe(path, '-select_streams', 'v:0', '-show_streams', '-show_frames', '-show_entries',
                 'stream=width,height,sample_aspect_ratio,display_aspect_ratio,avg_frame_rate,time_base:frame=pts')
    stream, = info['streams']
    pts = [int(frame['pts']) * Fraction(stream['time_base']) for frame in info['frames']]
    expected = [Fraction(frame, FPS) for frame in range(FRAME_COUNT)]
    if (stream['width'], stream['height'], stream.get('sample_aspect_ratio')) != (WIDTH, HEIGHT, '1:1'):
        raise ValueError('Expected a 1344 × 768 square-pixel version of the shot')
    if Fraction(stream['avg_frame_rate']) != FPS or pts != expected:
        raise ValueError('Expected 96 ordered frames at zero-based 24 fps')
    selection = '+'.join(f'eq(n,{frame})' for frame in SAMPLES)
    raw = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-threads', '1', '-protocol_whitelist', 'file',
        '-noautorotate', '-i', str(path), '-map', '0:v:0', '-an', '-vf', f"select='{selection}'",
        '-fps_mode', 'passthrough', '-pix_fmt', 'bgr24', '-threads', '1', '-f', 'rawvideo', 'pipe:1',
    ], timeout=45)
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(len(SAMPLES), HEIGHT, WIDTH, 3)
    return dict(zip(SAMPLES, frames)), stream


def measure_span(first, second, vertical):
    if first is None or second is None:
        return None
    distance = abs(first[1] - second[1]) if vertical else math.dist(first[:2], second[:2])
    return distance, first[2] + second[2]


def average(first, second):
    if first is None or second is None:
        return None
    return (first[0] + second[0]) / 2, (first[1] + second[1]) / 2


def ratio(top, bottom):
    if top is None or bottom is None or bottom[0] <= bottom[1]:
        return None
    a, da = top
    b, db = bottom
    return {'value': round(a / b, 4), 'placement_range': [round(max(0, a - da) / (b + db), 4),
                                                          round((a + da) / (b - db), 4)]}


def measure(frame, points):
    spans = {name: measure_span(points[first], points[second], name.endswith('_height'))
             for name, (first, second) in span_specs(frame).items()}
    if frame in EARLY:
        ratios = {f'{name}_over_near_wheelbase': ratio(span, spans['near_wheelbase'])
                  for name, span in spans.items() if name != 'near_wheelbase'}
    else:
        spans['mean_axle_span'] = average(spans['front_axle_span'], spans['rear_axle_span'])
        spans['mean_wheelbase'] = average(spans['upper_wheelbase'], spans['lower_wheelbase'])
        ratios = {'mean_axle_span_over_mean_wheelbase': ratio(spans['mean_axle_span'], spans['mean_wheelbase'])}
    return {'pts_seconds': str(Fraction(frame, FPS)), 'landmarks_xy_radius_px': points,
            'spans': {name: {'px': round(span[0], 1), 'placement_radius_px': span[1]} if span else None
                      for name, span in spans.items()}, 'ratios': ratios}


def load_points(path):
    points = json.loads(path.read_text())
    for frame in SAMPLES:
        expected = {point for ends in span_specs(frame).values() for point in ends}
        if points.get(str(frame)) is None or set(points[str(frame)]) != expected:
            raise ValueError(f'Frame {frame} requires all named landmarks, using null if obscured')
        for name, point in points[str(frame)].items():
            if point is None:
                continue
            if (not isinstance(point, list) or len(point) != 3
                    or any(type(value) is not int for value in point)
                    or not (0 <= point[0] < WIDTH and 0 <= point[1] < HEIGHT and point[2] > 0)):
                raise ValueError(f'Frame {frame}, {name} must be [x, y, positive radius_px] or null')
    return points


def draw_guide(frame, image, points):
    grid = image.copy()
    for axis, size in enumerate((WIDTH, HEIGHT)):
        for tick in range(0, size, 25):
            origin, end = ((tick, 0), (tick, HEIGHT - 1)) if axis == 0 else ((0, tick), (WIDTH - 1, tick))
            cv2.line(grid, origin, end, (165, 190, 200), 1)
            if tick % 50 == 0:
                label = (tick + 2, 15) if axis == 0 else (3, tick - 3)
                cv2.putText(grid, str(tick), label, cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
    image = cv2.addWeighted(image, .8, grid, .2, 0)
    if points:
        for row, (name, (first, second)) in enumerate(span_specs(frame).items()):
            a, b = points[first], points[second]
            color = COLORS[row]
            if a is not None and b is not None:
                if name.endswith('_height'):
                    x = (a[0] + b[0]) // 2
                    cv2.line(image, (x, a[1]), (x, b[1]), color, 1, cv2.LINE_AA)
                    cv2.line(image, tuple(a[:2]), (x, a[1]), color, 1, cv2.LINE_AA)
                    cv2.line(image, tuple(b[:2]), (x, b[1]), color, 1, cv2.LINE_AA)
                else:
                    cv2.line(image, tuple(a[:2]), tuple(b[:2]), color, 1, cv2.LINE_AA)
            for point in (a, b):
                if point is not None:
                    cv2.circle(image, tuple(point[:2]), point[2], color, 1, cv2.LINE_AA)
            cv2.putText(image, name, (28, HEIGHT - 24 * (row + 1)), cv2.FONT_HERSHEY_SIMPLEX, .58, color, 1)
    return image


def deltas(reference, current):
    changes = {}
    for group, number in (('spans', 'px'), ('ratios', 'value')):
        changes[group] = {key: round(pair[number] - reference[group][key][number], 4)
                          for key, pair in current[group].items()
                          if pair is not None and reference[group][key] is not None}
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', nargs='?', type=Path, default=ORIGINAL)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--points', type=Path, help='independently marked points for this video')
    parser.add_argument('--against', type=Path, help='same-shot reference measurements.json')
    parser.add_argument('--previews', type=Path, help='optional numeric JPEGs to check against decoded frames')
    args = parser.parse_args()
    if args.against and not args.points:
        parser.error('--against requires --points')
    points = load_points(args.points) if args.points else None
    reference = json.loads(args.against.read_text()) if args.against else None
    frames, info = video_frames(args.video)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        'source_sha256': file_hash(args.video), 'video': info,
        'coordinate_origin': 'top-left, zero-based frame and pixel indices',
        'scope': 'manual image-plane projections at the sampled poses',
        'placement_range': 'conservative endpoint-radius sensitivity, not statistical confidence',
        'frames': {},
    }
    if reference:
        report['reference_sha256'] = reference['source_sha256']
    for frame, image in frames.items():
        key = str(frame)
        measured = measure(frame, points[key]) if points else {}
        if args.previews:
            preview = cv2.imread(str(args.previews / f'{frame:02d}.jpg'))
            if preview is None or preview.shape != image.shape:
                raise ValueError(f'Preview frame {frame:02d} missing or shape changed')
            measured['preview_decoded_mean_abs_bgr_delta'] = round(float(cv2.absdiff(preview, image).mean()), 2)
        if reference:
            measured['change_from_reference'] = deltas(reference['frames'][key], measured)
        report['frames'][key] = measured
        guide = draw_guide(frame, image, points[key] if points else None)
        if not cv2.imwrite(str(args.out / f'{frame:02d}.png'), guide):
            raise OSError(f'Could not write frame {frame:02d}')
    report_name = 'measurements.json' if points else 'media.json'
    (args.out / report_name).write_text(json.dumps(report, indent=2) + '\n')
    if not points:
        template = {str(frame): {point: None for ends in span_specs(frame).values() for point in ends}
                    for frame in SAMPLES}
        (args.out / 'points-template.json').write_text(json.dumps(template, indent=2) + '\n')


if __name__ == '__main__':
    main()
