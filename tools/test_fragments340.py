"""Sparse development checks. Pass a fresh output directory for a diagnostic plate."""

import hashlib
import json
from pathlib import Path
import sys
import time
import unittest

import cv2
import numpy as np

import fragments340 as fx


DEV = (0, 12, 31, 44, 63, 84, 107)
OUT = None


def plate():
    scale = 1280 / 1672
    contact = np.array([690.25, 742.5]) * scale
    # An artificial neutral test card with a rear silhouette traced from 339.
    edge = [(110, 0), (110, 510), (127, 630), (145, 649), (230, 691),
            (353, 728), (498, 746), (655, 746), (801, 720), (960, 664),
            (1100, 600), (1200, 518), (1200, 0)]
    mask = np.zeros((720, 1280), np.float32)
    cv2.fillPoly(mask, [np.rint(np.array(edge) * scale).astype(np.int32)], 1.)
    y, x = np.indices(mask.shape)
    road = np.clip(117 - .128 * x + .08 * (y-500), 35, 120)
    road += np.random.default_rng(340).normal(0, 2.6, mask.shape)
    b = np.repeat(road[:, :, None], 3, axis=2).astype(np.uint8)
    b[mask > 0] = (44, 36, 31)
    return b, mask, contact, scale


class Particles(unittest.TestCase):
    def test_dynamics(self):
        self.assertAlmostEqual(fx._distance(0), 0)
        self.assertAlmostEqual(fx._distance(3.5), 24.5)
        self.assertAlmostEqual(fx._distance(5), 24.5)
        for kind in ('chip', 'mist', 'drop'):
            p = fx._events(kind)
            self.assertLess(p[0].max(), 3.5)
            self.assertGreater(np.count_nonzero((p[0] >= 0) & (p[0] < 1)),
                               np.count_nonzero((p[0] >= 2) & (p[0] < 3)))
            ages = p[7] * .7
            _, _, z = fx._position(p, ages, (0, 0), 1, kind == 'chip')
            self.assertGreaterEqual(z.min(), 0)
            if kind != 'chip':
                np.testing.assert_allclose(z, 325 * (p[5]*ages - 4.905*ages**2))

    def test_preview(self):
        b, mask, contact, scale = plate()
        result, tiles = [], []
        for f in DEV:
            image = b.copy()
            t0 = time.perf_counter()
            self.assertIs(fx.apply(image, f, contact, scale, mask), image)
            ms = (time.perf_counter() - t0) * 1000
            diff = cv2.absdiff(b, image)
            changed = int((diff.max(axis=2) > 6).sum())
            self.assertFalse(diff[mask == 1].any())
            if f >= 84:
                self.assertFalse(diff.any())
            else:
                self.assertGreater(changed, 0)
            warm = (image[:, :, 2].astype(int) - image[:, :, 0] > 45)
            result.append(dict(f=f, ms=round(ms, 3), changed_gt6=changed,
                               warm_gt45=int(warm.sum()), sha256=hashlib.sha256(image).hexdigest()))
            if OUT:
                tile = image[360:, :762].copy()
                cv2.putText(tile, str(f), (16, 30), cv2.FONT_HERSHEY_SIMPLEX, .64, (245,)*3, 1, cv2.LINE_AA)
                tiles.append(tile)
        self.assertGreater(result[0]['warm_gt45'], 0)
        self.assertGreater(result[0]['changed_gt6'], result[4]['changed_gt6'])
        self.assertLess(max(r['ms'] for r in result), 100)
        if OUT:
            assert cv2.imwrite(str(OUT / 'card.png'), np.vstack(tiles))
            meta = dict(input='synthetic plate only', module=hashlib.sha256(
                Path(fx.__file__).read_bytes()).hexdigest(), python=sys.version.split()[0],
                numpy=np.__version__, opencv=cv2.__version__, threads=cv2.getNumThreads(), frames=result)
            (OUT / 'preview.json').write_text(json.dumps(meta, indent=2))
            print(json.dumps(result))


if __name__ == '__main__':
    cv2.setNumThreads(1)
    if len(sys.argv) == 2 and not sys.argv[1].startswith('-'):
        OUT = Path(sys.argv.pop())
        OUT.mkdir()
    unittest.main()
