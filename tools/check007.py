"""Validate the public 007 record and optionally measure paint distortion locally."""
import argparse
import base64
import json
from pathlib import Path
import tempfile

from audit import file_hash

BASE = Path(__file__).resolve().parents[1] / 'research' / '007'


def read(path):
    return json.loads(path.read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify(data):
    src = read(BASE.parent / '006/screening.json')['final']
    target = data['final']
    check(data['source_sha256'] == src['sha256'] != target['sha256'], 'source')
    check(data['joint_acceptance'] is False and data['solver_driven'] is False
          and data['model_stills_only'] is True, 'scope')
    check(data['columns'] == {'K8': '007B', 'S3': '006'}, 'blind key')
    for name in ('blind.json', 'sealed.md', 'protocol.md', 'measurements.json'):
        check(file_hash(BASE / name) == data['documents'][name], name)
    check(all(target[k] == src[k] for k in (
        'size', 'frames', 'duration_seconds', 'video_rate', 'unique_decoded_frames',
        'first_pts_seconds', 'last_pts_seconds', 'pts_zero_based_uniform',
        'pts_strictly_increasing', 'pixel_hash_count', 'video_only')), 'clock')
    runs = data['attempts']
    check([r['mode'] for r in runs] == ['candidate']*3+['replay'], 'budget')
    check(all(r['attempt'] == i and r['source'] == src['sha256']
              for i, r in enumerate(runs, 1)), 'reservation')
    check(runs[-1]['sha256'] == target['sha256'] == runs[-2]['sha256']
          and runs[-1]['scripts'] == runs[-2]['scripts'], 'replay')
    for name in ('shell007.py', 'impact007.py', 'sparks007.py', 'finish007.py'):
        check(file_hash(Path(__file__).with_name(name)) == runs[-1]['scripts'][name], name)
    rows = data['frames']
    check([r['frame'] for r in rows] == list(range(96)), 'frame order')
    prev = 0
    for i, row in enumerate(rows):
        check(0 < row['min_det'] <= 1 <= row['max_det'] < float('inf'), 'sampling')
        check(row['contact'] == (i >= 69) == (row['source_xy'] is not None), 'contact')
        check(0 <= prev <= row['permanent'] <= row['closure'] <= 1 and
              abs(row['permanent']+row['elastic']-row['closure']) < 1e-10, 'permanent')
        check(i >= 70 or row['closure'] == 0, 'pre-load')
        check((71 <= i <= 93) == (row['spark_pixels_over_24'] > 0), 'spark timing')
        prev = row['permanent']
    check(rows[75]['closure'] == 1 > rows[95]['closure'] >= rows[75]['permanent'] > 0,
          'unloading')
    m = read(BASE / 'measurements.json')
    check(m['006']['source_sha256'] == m['007B']['reference_sha256'] == src['sha256']
          and m['007B']['source_sha256'] == target['sha256'], 'landmarks')
    for i in ('0', '20', '32', '40', '56', '60', '64', '72'):
        key = ('visible_lamp_span_over_near_wheelbase' if int(i) <= 40
               else 'mean_axle_span_over_mean_wheelbase')
        a, b = [m[cut]['frames'][i]['ratios'][key]['placement_range']
                for cut in ('006', '007B')]
        check((a[1] < b[0] if int(i) <= 40 else max(a[0], b[0]) <= min(a[1], b[1])),
              'landmark sensitivity')
    return dict(unique_frames=target['unique_decoded_frames'],
                first_spark=next(r['frame'] for r in rows if r['spark_pixels_over_24']),
                peak_spark_area=max(rows, key=lambda r: r['spark_pixels_over_24'])['frame'],
                joint_acceptance=data['joint_acceptance'])


def road(images):
    """Local diagnostic at the right-hand occlusion, not a prespecified gate."""
    import cv2
    import numpy as np
    rows = {}
    for i in range(52, 69):
        buf = base64.b64decode(images[i].split(',', 1)[1])
        image = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        b, g, r = cv2.split(image[126:320, 651:].astype('int16'))
        y, x = np.nonzero((r-b > 52) & (g-b > 22) & (g > 112))
        x, y = x+651, y+126
        reference = (x > 900) & (x < 1190)
        check(reference.sum() >= 20, 'missing road reference')
        a, c = np.polyfit(x[reference], y[reference], 1)
        delta = y - a*x - c
        edge = int(x[abs(delta) < 19].min())
        sample = delta[(x >= edge+2) & (x <= edge+7)]
        check(sample.size >= 6, 'missing paint at edge')
        rows[str(i)] = dict(x=edge, residual_px=round(float(np.median(sample)), 2))
    return rows


def inspect(original, revision, data):
    from finish007 import verify as verify_movie
    from view007 import extract
    media = verify_movie(original, revision)
    check(media['video'] == data['final']
          and media['audio_packet_clock_sha256'] == data['audio_packet_clock_sha256'], 'print')
    report = {}
    for name, path in [('006', original), ('007B', revision)]:
        with tempfile.TemporaryDirectory() as d:
            report[name] = road(extract(path, file_hash(path), Path(d)))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prints', type=Path, nargs=2, metavar=('ORIGINAL', 'REVISION'))
    args = p.parse_args()
    evidence = read(BASE / 'screening.json')
    summary = verify(evidence)
    if args.prints:
        measurement = inspect(*args.prints, evidence)
        check(measurement == read(BASE / 'road.json'), 'road replay')
        summary['road_replay'] = True
    print(json.dumps(summary, indent=2))
