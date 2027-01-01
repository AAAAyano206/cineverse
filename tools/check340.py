"""Read-only review of 337–340. Default checks need only Python and FFmpeg."""
import argparse
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / 'research'
LOCAL = ROOT / '.local'
FILM = 'Cineverse-Rainline-340.mp4'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def matches(path, expected):
    require(digest(path) == expected, str(path.relative_to(ROOT)))


def sealed(directory, pin):
    matches(directory / 'sealed.md', (directory / 'seal.sha256').read_text().split()[0])
    matches(directory / 'key.json', pin['key'])
    return read(directory / 'key.json')


def validate_replay(data, name, inputs):
    trial = data[name]
    replay = data['replay']
    require(trial['ticket'][inputs] == replay['ticket'][inputs], 'replay inputs')
    for filename, sha in trial['ticket'][inputs].items():
        matches(ROOT / filename, sha)
    legacy = name == 'revision'
    buf = json.dumps(trial['result'], ensure_ascii=False, sort_keys=legacy,
                     indent=2 if legacy else 1) + ('\n' if legacy else '')
    key = 'result' if legacy else 'sha'
    for job in (trial, replay):
        require(hashlib.sha256(buf.encode()).hexdigest() == job['result_digest'] ==
                job['done'][key], 'published measurement differs from sealed receipt')
    return trial['result']


def check_roll(local):
    root = RESEARCH / '337'
    pin = read(root / 'pin.json')
    key = sealed(root, pin)
    require([f for group in key.values() for f in group['frames']] ==
            [47, 58, 66, 76, 83, 99, 123, 147, 207], 'review frames')
    require(all(sorted(g['columns']) == ['010', '337'] for g in key.values()), 'review columns')
    data = read(root / 'results.json')
    r = validate_replay(data, 'revision', 'inputs')
    require(r['output_sha'] == pin['ticket']['print'] == r['video']['sha256'] ==
            data['replay']['done']['output'], 'rollover identity')
    require(r['video']['frames'] == r['video']['unique_decoded_frames'] == 216 and
            r['samples_per_channel'] == 432000 and r['video']['video_rate'] == '24',
            'rollover timebase')
    require(len(r['changes_at_least_3']) == 216 and not any(r['changes_at_least_3'][:40]),
            'earlier edits')
    medians = [statistics.median(r[group][f]['white'] for f in ('56', '60', '64'))
               for group in ('source_hubs', 'output_hubs')]
    require(medians == r['median_white'] and medians[0] > 0 and
            medians[0] >= 2*medians[1] and r['wheel_test'], 'hub exposure')
    paired = data['compare']['receipt']['output']
    require(paired == data['compare-replay']['receipt']['output'] and
            paired['frames'] == 176 and paired['video_rate'] == '8', 'comparison timebase')
    if local:
        folder = LOCAL / 'b337'
        matches(LOCAL / '010/screening/Cineverse-Rainline-010.mp4', r['source'])
        for name in ('revision', 'replay'):
            matches(folder / name / 'Cineverse-Rainline-337.mp4', r['output_sha'])
        for name in ('compare', 'compare-replay'):
            matches(folder / name / 'Rainline-010-vs-337.mp4', paired['sha256'])
        for name, sha in pin['media'].items():
            matches(folder / 'review' / name, sha)
    return medians


def check_orbit(local):
    d = read(RESEARCH / '338/results.json')
    matches(ROOT / 'tools/orbit338.py', d['repair']['script'])
    for n in ('trial', 'repair'):
        item = d[n]
        r = item['result']
        require(r['frame_count'] == 144 and r['mp4_sha256'] == item['replay_mp4_sha256']
                and r['decoded_sha256'] == item['replay_decoded_sha256'], 'orbit replay')
        if local:
            for suffix in ('.mp4', '-replay.mp4'):
                matches(LOCAL / 'b338' / (n+suffix), r['mp4_sha256'])


def decode(path):
    cmd = ['ffmpeg', '-v', 'error', '-xerror', '-threads', '1', '-i', str(path),
           '-map', '0:v:0', '-pix_fmt', 'yuv420p', '-f', 'rawvideo', 'pipe:1']
    h = hashlib.sha256()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for i in range(108):
            raw = proc.stdout.read(1280*720*3//2)
            require(len(raw) == 1280*720*3//2, f'short frame {i}')
            h.update(raw)
        require(not proc.stdout.read(1) and proc.wait(timeout=15) == 0, 'frame count')
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(path),
                    '-map', '0:a:0', '-f', 'null', '-'], check=True)
    return h.hexdigest()


def hold_motion(path):
    """Post-review check on the decoded car. Background rain can keep moving."""
    import cv2
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    points = [(484, 308), (660, 325), (402, 447), (844, 251)]
    scores = []
    try:
        for f in range(108):
            ok, frame = cap.read()
            require(ok, 'undecodable frame')
            if f < 84:
                continue
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if f == 84:
                start = grey.copy()
            for x, y in points:
                ref = start[y-25:y+26, x-25:x+26]
                region = grey[y-33:y+34, x-33:x+34]
                response = cv2.matchTemplate(region, ref, cv2.TM_CCOEFF_NORMED)
                _, score, _, loc = cv2.minMaxLoc(response)
                require(loc == (8, 8), f'hold shifted near {x}, {y} at frame {f}')
                scores.append(score)
    finally:
        cap.release()
    return dict(count=len(scores), min_ncc=round(min(scores), 6), peak_whole_px=0)


def check_rear(local):
    root = RESEARCH / '340'
    for directory, receipt, field in [(RESEARCH / '339', 'ticket.json', 'sha256'),
                                       (root, 'clean-ticket.json', 'input')]:
        for filename, sha in read(directory / receipt)[field].items():
            matches(directory / filename, sha)
    pin = read(root / 'seal-input.json')
    key = sealed(root, pin)
    require([v['f'] for v in key.values()] == [8, 27, 50, 71, 91] and
            [v['sha256'] for v in key.values()] == pin['order'], 'blind review inputs')
    data = read(root / 'results.json')
    r = validate_replay(data, 'repair', 'deps')
    first = data['render']['result']
    require(pin['video'] == first['sha256'] != r['sha256'], 'review target')
    require(r['measured'] == first['measured'] and len(r['measured']) == 108,
            'unchanged shot and camera motion')
    for f, row in enumerate(r['measured']):
        t = min(f/24, 3.5)
        require(row['f'] == f and abs(row['v_m_s']-(14-4*t)) < 1e-8 and
                abs(row['travel_m']-(14*t-2*t*t)) < 1e-8, f'trajectory {f}')
        require((row['silver_visible'] > 0) == (f < 31), f'exit {f}')
        if f >= 84:
            require(row['anchor'] == r['measured'][84]['anchor'], f'moving anchor {f}')
    sound = read(root / 'foley/measurements.json')
    require(sound['stop_sample'] == 168000 and sound['post_stop_moving_peak'] == 0 and
            all(data[j]['ticket']['audio'] == sound['wav_sha256']
                for j in ('render', 'repair', 'replay')), 'foley')
    video, audio = r['streams']
    require(video['nb_frames'] == '108' and video['r_frame_rate'] == '24/1' and
            audio['channels'] == 2 and audio['sample_rate'] == '48000' and
            float(video['duration']) == float(audio['duration']) == 4.5, 'rear timebase')
    matches(root / FILM, r['sha256'])
    require(decode(root / FILM) == r['decoded'], 'rear YUV420 decode')
    if local:
        folder = LOCAL / 'b340'
        for name in ('repair', 'replay', 'render'):
            matches(folder / name / FILM, pin['video'] if name == 'render' else r['sha256'])
        matches(folder / 'foley/final.wav', sound['wav_sha256'])
        for k, value in key.items():
            matches(folder / 'screen' / (k+'.png'), value['sha256'])
    return r['sha256']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', action='store_true', help='also verify restricted local media')
    args = parser.parse_args()
    exposure = check_roll(args.local)
    check_orbit(args.local)
    video_hash = check_rear(args.local)
    print(json.dumps(dict(local=args.local, roll_median_white=exposure, orbit_frames=144,
                          rear_frames=108, rear_sha256=video_hash, film_accepted=False,
                          hold=hold_motion(RESEARCH / '340' / FILM) if args.local else None)))
