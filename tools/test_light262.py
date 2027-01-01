"""R262–286 calculator fixtures. No captured RGB, depth or confidence is opened."""
import json
import unittest
from unittest.mock import patch
import light262 as l
from light262 import db, np


def fixture(i=0):
    x, y = db.X, db.Y
    rgb = np.uint8(np.stack(((x+3*y) % 200+12, (y*4+2*x) % 180+9,
                             (x*4+y) % 190+10), axis=2))
    depth = np.full(x.shape, 4., np.float32)
    k = np.array([[200., 0, 127.5], [0, 200., 95.5], [0, 0, 1.]])
    cam = db.Record(str(i), np.eye(3), np.zeros(3), k, {}, rgb,
                    depth, np.full(x.shape, 2, np.uint8))
    return l.View(cam, dict(paint=[[70, 75], [160, 75], [160, 105], [70, 105]],
                            glass=[[85, 46], [150, 46], [150, 65], [85, 65]],
                            road_y=176, **{'pass': i}))


class LightTests(unittest.TestCase):
    def test_split(self):
        marks = json.loads(l.POLY.read_text())
        self.assertEqual(len(l.safe_keys(marks)), 20)
        with self.assertRaises(ValueError):
            l.safe_keys({db.TEST[0]: 'block before load'})

    def test_identity_and_hidden(self):
        t, s = fixture(), fixture(1)
        j, uv, conflicts = l.correspond(t, s)
        self.assertGreater(len(j), 1000)
        np.testing.assert_allclose(t.xy[j], uv, atol=1e-8)
        self.assertEqual(conflicts['glass']['nearer'], 0)
        s.cam.depth[s.labels == 2] = 3.
        j, _, conflicts = l.correspond(t, s)
        self.assertGreater(conflicts['glass']['nearer'], 100)
        self.assertFalse((t.label[j] == 2).any())

    def test_fit_and_bilinear(self):
        x = np.arange(20, 60, dtype=float)
        self.assertAlmostEqual(l.gain(1.2*x, x), 1.2)
        _, slope, offset = l.fit_road(1.1*x+10, x)
        np.testing.assert_allclose([slope, offset], [1.1, 10.])
        a = np.broadcast_to(np.array([[10, 30], [50, 70]])[:, :, None], (2, 2, 3))
        np.testing.assert_allclose(l.sample(a, np.array([[.25, .5]])), [[35., 35., 35.]])

    def test_rank_and_grazing(self):
        xy = np.array([[2, 2], [5, 2], [2, 5]])
        y = np.array([100., 120., 128.])
        self.assertEqual(l.rank_pairs(xy, y, 255-y), (2, 2))
        x = np.array([[.01, .02, .06, np.nan], [.09, .10, .12, .14]])
        np.testing.assert_allclose(l.fit_grazing(x, x*10+20, np.array([.04, .11])), [20.4, 21.1])

    def test_in_memory_only(self):
        with patch.object(db, 'load', side_effect=AssertionError('forbidden real read')):
            rows = l.analyze([fixture(i) for i in range(4)])
        self.assertEqual(list(map(int, rows)), list(range(262, 287)))
        self.assertAlmostEqual(rows['269']['measured']['vehicle']['raw'], 0)
        self.assertAlmostEqual(rows['274']['measured']['vehicle']['iou'], 1)
        self.assertEqual(rows['285']['decision'], '缺测，不能支持')
        self.assertIn('否决', [r['decision'] for r in rows.values()])
        json.dumps(rows, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
