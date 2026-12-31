"""Build a local-only, four-print comparator. No media is embedded in this source."""
import argparse
import json
from pathlib import Path
import tempfile

from view007 import extract

HERE = Path(__file__).resolve().parent


def build(previous, control, first, revision, out):
    data = json.loads((HERE.parent/'research/008/screening.json').read_bytes())
    hashes = [data['prior_sha256']] + [data['attempts'][i]['video']['sha256'] for i in (0, 1, 4)]
    template = (HERE/'view008.html').read_text()
    before, after = template.split('/*FRAMES*/null')
    # Validate each whole print first. Each frame is extracted once from the signed file.
    frames = []
    for video, expected in zip((previous, control, first, revision), hashes, strict=True):
        with tempfile.TemporaryDirectory() as work:
            frames.append(extract(video, expected, Path(work)))
    with out.open('x', encoding='utf-8') as stream:
        stream.write(before)
        json.dump(frames, stream, separators=(',', ':'))
        stream.write(after)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('previous', 'control', 'first', 'revision', 'out'):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))
