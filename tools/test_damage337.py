"""Offline synthetic checks. Explicit --preview1/2 reserves a sparse private run."""
import datetime
import json
import os
from pathlib import Path
import resource
import sys
import time
import unittest

for name in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import cv2
import numpy as np

import damage337 as d
from lab136 import PIN, ROOT, SOURCE, dump, frames, sha

cv2.setNumThreads(1)
FRAMES = (69, 70, 74, 75, 79, 88, 95, 110, 186, 215)
FOLDER = ROOT / '.local/b337/damage'
PLAN = ROOT / 'research/337/damage/protocol.md'
LOCK = '115d047a4eeada7ab61f45f13e8d8eb381d73e683f250dd67b0e380a5444a41f'


class Damage337Tests(unittest.TestCase):
    def test_contact_clock_and_memory(self):
        states = np.array([d.state(f) for f in range(69, 216)])
        self.assertTrue(np.all(states[0] == 0.))
        self.assertEqual(int(states[:, 0].argmax()), 6)
        self.assertTrue(np.all(np.diff(states[6:, 0]) <= 0.))
        self.assertTrue(np.all(np.diff(states[:, 1:], axis=0) >= 0.))
        self.assertTrue(np.allclose(states[-1], [.82, 1., 1.]))
        for a, b in zip(d.field(186)[1:], d.field(215)[1:]):
            np.testing.assert_array_equal(a, b)

    def test_door_order_and_boundary(self):
        for f in range(70, 216):
            rg, x, y, u, v, q, door, shift, support = d.field(f)
            self.assertTrue(np.all(np.diff(y + d.gauge(f) * shift, axis=0)[support[1:] > 0.] > 0.))
            self.assertFalse(np.any(support[(u < 7.) | (u > 94.) | (q >= 1.) | (v <= -32.)]))
            self.assertTrue(0 < rg[0].start < rg[0].stop < 768)
            self.assertTrue(0 < rg[1].start < rg[1].stop < 1344)

    def test_synthetic(self):
        b = np.full((768, 1344, 3), [29, 21, 14], np.uint8)
        b.setflags(write=False)
        self.assertTrue(np.array_equal(b, d.apply(b, 69)))
        a = d.apply(b, 186)
        self.assertTrue(np.array_equal(a, d.apply(b, 215)))
        self.assertEqual(a.dtype, np.uint8)
        self.assertFalse(np.shares_memory(a, b))
        diff = np.any(a != b, axis=2)
        self.assertGreater(diff.sum(), 300)
        diff[d.field(186)[0]] = False
        self.assertFalse(diff.any())


def preview(version):
    if sha(PLAN) != LOCK or sha(SOURCE) != PIN:
        raise RuntimeError('source or protocol mismatch')
    if version == 2 and not (FOLDER/'v1/result.json').exists():
        raise RuntimeError('inspect first reservation before a further attempt')
    folder = FOLDER / f'v{version}'
    folder.mkdir(parents=True, exist_ok=False)
    scripts = {name: sha(ROOT / f'tools/{name}.py') for name in
               ('damage337', 'test_damage337', 'fold077', 'cabin008', 'cage008',
                'body009', 'slide009', 'lab136')}
    ticket = dict(version=version, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  source=PIN, protocol=LOCK, scripts=scripts, frames=FRAMES, cpu_threads=1)
    dump(folder / 'ticket.json', ticket)
    start = time.monotonic()
    report = dict(ticket=ticket, observations=[])
    try:
        rows = []
        for f, b in frames(SOURCE, set(FRAMES)):
            a = d.apply(b, f)
            diff = cv2.absdiff(a, b).max(2)
            if f < 70 and diff.any():
                raise RuntimeError('pre-impact modification')
            pts = d.joints(f)[:, 0]
            x0, y0 = np.rint(pts[1]).astype(int) - (113, 67)
            crop = np.s_[y0:y0+121, x0:x0+226]
            pair = np.hstack([b[crop], a[crop]])
            rows.append(pair)
            detail = cv2.resize(pair, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            path = folder / f'{f:03}.png'
            if not cv2.imwrite(str(path), detail):
                raise RuntimeError('preview write')
            report['observations'].append(dict(f=f, pixels=int((diff > 0).sum()),
                over10=int((diff > 10).sum()), max=int(diff.max()), sha256=sha(path)))
        if len(rows) != len(FRAMES) or not cv2.imwrite(str(folder / 'pairs.png'), np.vstack(rows)):
            raise RuntimeError('missing samples')
        report['result'] = 'done'
    except BaseException as exc:
        report['result'] = str(exc)
        raise
    finally:
        report['wall_s'] = round(time.monotonic() - start, 4)
        report['peak_MiB'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                                   (1024 ** (2 if sys.platform == 'darwin' else 1)), 2)
        dump(folder / 'result.json', report)
    print(folder, report['wall_s'])


if __name__ == '__main__':
    if sys.argv[1:] in (['--preview1'], ['--preview2']):
        preview(int(sys.argv[-1][-1]))
    else:
        unittest.main()
