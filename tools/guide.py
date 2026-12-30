"""Test the visual time mapping of two inputs to the archived 120 Hz motion preview."""
import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from audit import FIVE, FUSION, file_hash

REFERENCE = Path(__file__).resolve().parents[1] / 'research/001/media.json'


def read_gray(video):
    ok, frame = video.read()
    if not ok:
        raise ValueError('short video')
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (1024, 576), interpolation=cv2.INTER_AREA)


def compare(preview, union, street):
    """Compete P=5F against its immediate neighbors. Trim the facade from both guides."""
    previous = None
    for f in range(96):
        frame = read_gray(preview)
        following = read_gray(preview)
        guides = [read_gray(union), read_gray(street)]
        row = {'F': f, 'P': 5 * f}
        for label, guide in zip(('union', 'street'), guides):
            for suffix, candidate in [('before', previous), ('same', frame), ('after', following)]:
                if candidate is not None:
                    difference = cv2.absdiff(guide[144:], candidate[144:])
                    row[f'{label}_{suffix}'] = round(float(difference.mean()), 6)
        yield row
        for _ in range(3):
            previous = read_gray(preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(REFERENCE.read_text())
    sources = {
        FUSION / 'union30/normal.mp4': audit['pairs']['union30']['normal'],
        FUSION / 'union.mp4': audit['guides']['union.mp4'],
        FIVE / 'street.mp4': audit['guides']['street.mp4'],
    }
    with ExitStack() as stack:
        videos = []
        for relative, receipt in sources.items():
            path = args.root / relative
            if file_hash(path) != receipt['sha256']:
                raise ValueError(f'unexpected input: {relative}')
            video = cv2.VideoCapture(str(path))
            stack.callback(video.release)
            videos.append(video)
        rows = list(compare(*videos))
        if any(video.grab() for video in videos):
            raise ValueError('unexpected trailing frames')
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[1].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for label in ('union', 'street'):
        wins = [r['F'] for r in rows if r[f'{label}_same'] < min(
            r.get(f'{label}_before', float('inf')), r[f'{label}_after']
        )]
        print(label, 'aligned', len(wins), 'of 96, exceptions', sorted(set(range(96)) - set(wins)))


if __name__ == '__main__':
    main()
