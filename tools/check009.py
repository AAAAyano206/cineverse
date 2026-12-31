"""Check Rainline 009 receipts, image tracks and optional private prints offline."""
import argparse
import base64
from itertools import combinations, product
import json
from math import dist
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

from check007 import check, file_hash, read, road
from slide009 import sample, COUNT, CUT, FPS, STOP

BASE = Path(__file__).resolve().parents[1] / 'research/009'
PRINTS = {0: 'Cineverse-Rainline-009.mp4', 2: 'Cineverse-Rainline-009C.mp4',
          3: 'replay.mp4', 4: 'Rainline-009C-half.mp4'}


def measure(report):
    stop = report['stop']
    check((report['fps'], report['frame_size']) == (24, [1344, 768]), 'image size')
    check((stop['start_frame'], stop['end_frame'], stop['limit_px']) == (186, 215, 2)
          and stop['elapsed_seconds'] == round(29/24, 3)
          and stop['distinct_decoded_grayscale_frames'] == 30, 'stop coverage')
    car, ground = (stop['tracks'][k] for k in ('car', 'road'))
    for group in (car, ground):
        check(len(group) == 3 and all(t['tracked_reliably'] and len(t['frame_centers']) == 30
                                      for t in group), 'feature track')
    pairs = stop['comparisons']
    check(len(pairs) == 9 and {(p['car_patch_number'], p['road_patch_number']) for p in pairs}
          == set(product(range(1, 4), repeat=2)), 'pair coverage')
    for p in pairs:
        c = car[p['car_patch_number']-1]['frame_centers']
        r = ground[p['road_patch_number']-1]['frame_centers']
        vectors = [(a-x, b-y) for (a, b), (x, y) in zip(c, r)]
        maximum = max(dist(a, b) for a, b in combinations(vectors, 2))
        # Coordinates in the record are rounded to the nearest 0.001 px.
        check(abs(maximum-p['maximum_pairwise_px']) < .004 and maximum <= 2, 'stop drift')
    check(stop['status'] == 'within_limit' and stop['worst_pairwise_px'] ==
          max(p['maximum_pairwise_px'] for p in pairs) <= 2, 'stop claim')
    rows = report['motion']['frames']
    check([r['frame'] for r in rows] == list(range(96, 216)), 'motion clock')
    bins = report['motion']['bins']
    edges = [96, 114, 132, 150, 168, 186, 216]
    check(len(bins) == 6, 'bin count')
    slope = report['motion']['road_slope_y_over_x']
    speeds = []
    for row, a, b in zip(bins, edges, edges[1:]):
        window = rows[a-96:b-96]
        values = [(x+slope*y)/(1+slope**2)**.5 for x, y in
                  (v['relative'] for v in window if v['relative'] is not None)]
        missing = [v['frame'] for v in window if v['relative'] is None]
        check(row['destination_frames'] == [a, b-1] and row['total_intervals'] == b-a and
              row['matched_intervals'] == len(values) and row['missing_destination_frames'] == missing
              and missing == ([97, 105, 106, 107, 108, 109] if a == 96 else []), 'coverage')
        check(min(values) >= -2 and row['negative_intervals_below_minus_2px'] == 0, 'reversal')
        speeds.append(row['median_signed_px_per_frame'])
        check(abs(median(values)-speeds[-1]) < .0011, 'median')
    check(all(a > b for a, b in zip(speeds, speeds[1:])) and abs(speeds[-1]) < .1, 'slowing')
    return speeds


def verify(data):
    check(data['joint_acceptance'] is False and data['solver_driven'] is False
          and data['model_stills_only'] is True, 'scope')
    check(data['columns'] == {'X3': '009C', 'M6': '008R'} and data['single'] == {'K7': '009C'},
          'blind key')
    for name in ('protocol.md', 'blind.json', 'sealed.md', 'motion.json', 'road.json'):
        check(file_hash(BASE / name) == data['documents'][name], name)
    check(file_hash(Path(__file__).with_name('measure009.py')) == data['measurement_script'],
          'measurement script')
    src = read(BASE.parent / '008/screening.json')['attempts'][4]['video']['sha256']
    runs = data['attempts']
    check(data['selected_attempt'] == 3 and [r['reservation']['mode'] for r in runs] ==
          ['candidate']*3+['replay', 'detail'], 'budget')
    selected = runs[2]
    for i, run in enumerate(runs):
        t = run['reservation']
        check(t['attempt'] == i+1 and t['source'] == (selected['video']['sha256'] if i == 4 else src)
              and t['sound'] == selected['reservation']['sound'], 'source')
        if i == 1:
            check(run['status'] == 'failed_mask_shape' and 'video' not in run
                  and run['partial_frames'] == 96, 'failed reservation')
            continue
        if i >= 2:
            check(t['scripts'] == selected['reservation']['scripts'], 'scripts')
        v = run['video']
        frames, fps = (148, 12) if i == 4 else (216, 24)
        check(v['frames'] == v['unique_decoded_frames'] == v['pixel_hash_count'] == frames
              and v['video_rate'] == str(fps) and v['size'] == [1344, 768]
              and v['video_only'] == (i == 4) and v['pts_zero_based_uniform']
              and v['pts_strictly_increasing'], 'clock')
        if i != 4:
            check(run['samples_per_channel'] == 432000 and v['duration_seconds'] == '9'
                  and run['audio_packet_clock_sha256'] == selected['audio_packet_clock_sha256'],
                  'sound')
            px = run['pillar_pixels']
            check(len(px) == 96 and px[:70] == [0]*70 and all(0 < n < 1200 for n in px[70:]),
                  'pillar extent')
    for name, digest in selected['reservation']['scripts'].items():
        check(file_hash(Path(__file__).with_name(name+'.py')) == digest, name)
    check(all(runs[3][key] == selected[key] for key in
              ('video', 'ordered_input_sha256', 'pillar_pixels')), 'replay')
    check((CUT, STOP, COUNT, FPS) == (95, 186, 216, 24), 'timeline')
    states = [sample(f) for f in range(CUT, COUNT)]
    for a, b in zip(states, states[1:]):
        if a['frame'] < STOP:
            check(a['forward'] < b['forward'] and a['speed_mps'] > b['speed_mps'] >= 0, 'slide')
        else:
            check(a['forward'] == b['forward'] and a['side'] == b['side']
                  and a['speed_mps'] == b['speed_mps'] == 0, 'rest')
    paint = read(BASE / 'road.json')
    check(set(paint) == set(map(str, range(52, 69))) and
          max(abs(row['residual_px']) for row in paint.values()) <= 1.5, 'paint')
    report = read(BASE / 'motion.json')
    return dict(median_px_per_frame=measure(report), rest_worst_px=report['stop']['worst_pairwise_px'],
                rest_seconds=(COUNT-STOP)/FPS, joint_acceptance=False)


def inspect(directory, data):
    from finish009 import verify as verify_print
    for i, name in PRINTS.items():
        got = verify_print(directory/name, i == 4)
        check(all(data['attempts'][i][k] == v for k, v in got.items()), name)
    expected = read(BASE / 'motion.json')
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp)/'tracks.json'
        subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-n', '-threads', '1',
                        '-i', directory/PRINTS[2], '-filter_threads', '1', '-vf',
                        'scale=in_color_matrix=bt709:out_color_matrix=bt601:out_range=pc,format=yuvj444p',
                        '-fps_mode', 'passthrough', '-threads', '1', '-start_number', '0',
                        '-q:v', '1', Path(tmp)/'%03d.jpg'], check=True, timeout=60)
        subprocess.run([sys.executable, '-B', Path(__file__).with_name('measure009.py'),
                        '--frames', tmp, '--output', output, *expected['options']],
                       check=True, timeout=90)
        result = read(output)
        result['options'] = result.pop('arguments')[4:]
        del result['source']
        check(result == expected, 'remeasured tracks')
        images = {i: 'data:,'+base64.b64encode((Path(tmp)/f'{i:03d}.jpg').read_bytes()).decode()
                  for i in range(52, 69)}
        check(road(images) == read(BASE/'road.json'), 'remeasured paint')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prints', type=Path)
    p.add_argument('--require-pass', action='store_true')
    args = p.parse_args()
    data = read(BASE/'screening.json')
    summary = verify(data)
    if args.prints:
        inspect(args.prints, data)
        summary['private_prints_verified'] = True
    print(json.dumps(summary))
    return int(args.require_pass and not summary['joint_acceptance'])


if __name__ == '__main__':
    sys.exit(main())
