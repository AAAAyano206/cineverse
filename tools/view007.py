"""Build a private, standalone frame comparator from two verified local prints."""
import argparse
from base64 import b64encode
import json
from pathlib import Path
import subprocess
import tempfile

from audit import file_hash

HERE = Path(__file__).resolve().parent


def extract(video, expected, directory):
    if file_hash(video) != expected:
        raise ValueError('Unexpected screening copy')
    subprocess.run([
        'ffmpeg', '-v', 'error', '-xerror', '-nostdin', '-threads', '1', '-i', str(video),
        '-filter_threads', '1', '-vf',
        'scale=in_color_matrix=bt709:out_color_matrix=bt601:out_range=pc,format=yuvj444p',
        '-fps_mode', 'passthrough', '-threads', '1', '-start_number', '0', '-q:v', '1',
        str(directory / '%02d.jpg')], check=True, timeout=60)
    files = sorted(directory.glob('*.jpg'))
    if [p.name for p in files] != [f'{n:02d}.jpg' for n in range(96)]:
        raise ValueError('Incomplete frame sequence')
    return ['data:image/jpeg;base64,'+b64encode(p.read_bytes()).decode('ascii') for p in files]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('original', type=Path)
    p.add_argument('revision', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    rows = []
    receipt = json.loads((HERE.parent / 'research/007/screening.json').read_bytes())
    for video, expected in [(args.original, receipt['source_sha256']),
                            (args.revision, receipt['final']['sha256'])]:
        with tempfile.TemporaryDirectory() as work:
            rows.append(extract(video, expected, Path(work)))
    template = (HERE/'view007.html').read_text()
    if template.count('/*FRAMES*/null') != 1:
        raise ValueError('Frame placeholder')
    with args.out.open('x') as stream:
        stream.write(template.replace('/*FRAMES*/null', json.dumps(rows)))


if __name__ == '__main__':
    main()
