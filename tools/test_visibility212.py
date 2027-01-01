"""Only analytic planes and synthetic depth discontinuities. No user data read."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import visibility212 as v
from visibility212 import np


def camera(z, t=(0., 0., 0.), key='synthetic'):
    z = np.array(z, dtype=float)
    return SimpleNamespace(t=np.array(t), R=np.eye(3), K=np.eye(3),
                           key=key, depth=z, conf=np.full(z.shape, 2, np.uint8))


def plane(dx):
    y, x = np.indices((8, 12))
    cam = camera(np.ones_like(x), (dx, 0., 0.), str(dx))
    p = np.stack([x, y, np.ones_like(y)], axis=-1) + cam.t
    return v.View(cam, p, np.ones_like(x, bool), v.normals(cam, p))


class TestVisibility(unittest.TestCase):
    def test_split_and_protocol(self):
        with patch.object(v.data, 'load', side_effect=lambda k: k):
            keys = v.dev_records()
            self.assertEqual(len(keys), 81)
            self.assertFalse(set(keys) & set(v.data.TEST))
            with patch.object(v.data, 'DEV', keys + list(v.data.TEST[:1])):
                with self.assertRaises(ValueError):
                    v.dev_records()
        self.assertEqual(list(v.questions()), list(range(212, 237)))

    def test_signed_and_missing(self):
        cam = camera([[2., 0.]])
        p = np.array([[0, 0, 2], [0, 0, 3], [0, 0, 1], [1, 0, 1], [0, 0, -1], [2, 0, 1.]])
        sample = v.sample(cam, p)
        self.assertEqual([v.count(a) for a in (sample.inside, sample.measured, sample.agree,
                                               sample.occluded, sample.free)], [4, 3, 1, 1, 1])
        self.assertEqual(np.flatnonzero(sample.occluded).tolist(), [1])
        self.assertEqual(np.flatnonzero(sample.free).tolist(), [2])

    def test_border_and_no_wrap(self):
        z = np.array([[0., 1., 2., 2.]])
        near, far = v.edges(z)
        self.assertEqual(np.flatnonzero(near).tolist(), [1])
        self.assertEqual(np.flatnonzero(far).tolist(), [2])
        inside, _, x = v.nearest(np.array([[-.5, 0, 1], [3.5, 0, 1], [.5, 0, 1]]), z.shape)
        self.assertEqual(inside.tolist(), [True, False, True])
        self.assertEqual(x.tolist(), [0, 3, 1])

    def test_phantom_and_rescue(self):
        cam = camera([[1., 3.], [1., 3.]])
        r = v.sample(cam, np.array([[1., 1., 2.], [0., 0., 3.]]))
        c = Counter()
        self.assertFalse(v.footprint(cam.depth, r, c).any())
        self.assertEqual(c['phantom_gap'], 1)
        v.window_rescue(cam.depth, r, c)
        self.assertEqual((c['rescued'], c['rescued_O']), (1, 1))

    def test_competing_front_layer(self):
        t = plane(0.)
        s = plane(0.)
        # Insert an external foreground witness in front of another source point.
        s.world[0, 1] = [.0, .0, .6]
        s.body[0, 1] = False
        c = Counter()
        v.forward(t, s, np.ones(t.body.sum(), bool), c)
        self.assertEqual([c[k] for k in ('no_forward', 'multi_good', 'lost_front', 'revealed')],
                         [1, 1, 1, 1])

    def test_components(self):
        body = np.ones((4, 4), bool)
        support = np.ones_like(body)
        support[0, 0] = support[1, 1] = support[3, 3] = False
        self.assertEqual(sorted(v.component_sizes(body, support.ravel())), [1, 2])

    def test_duplicate_depth_and_diversity(self):
        cam = camera([[2.]])
        r = v.sample(cam, np.array([[0, 0, 1.96], [0, 0, 2.04]]))
        c = Counter()
        v.repeated(r, cam.depth.shape, c)
        self.assertEqual((c['thick'], c['repeated']), (1, 1))
        out = {k: np.zeros(1, bool) for k in ('separated', 'joint', 'corroborated')}
        prev = []
        for ray in [[1., 0., 0.], [1., 0., 0.]]:
            v.diverse(prev, np.array([ray]), *([np.ones(1, bool)]*3), np.zeros((1, 3)), out)
        self.assertFalse(any(x.item() for x in out.values()))
        v.diverse(prev, np.array([[0., 1., 0.]]), *([np.ones(1, bool)]*3),
                  np.array([[.2, 0., 0.]]), out)
        self.assertTrue(out['joint'][0])
        self.assertFalse(out['corroborated'][0])

    def test_complete_plane_protocol(self):
        views = [plane(dx) for dx in (-2., -1., 0., 1., 2.)]
        c, stats = v.compare(views, 2)
        self.assertEqual(c['M'], c['A'])
        self.assertEqual(c['O'] + c['F'], 0)
        self.assertEqual(c['supported'], c['body'])
        self.assertEqual(stats['largest_hole'], 0)
        self.assertEqual(c['chain_lost'], 0)
        self.assertGreater(c['chain'], 0)
        self.assertGreater(c['joint'], 0)
        rows = v.report(c, [stats])
        self.assertEqual(list(rows), [str(i) for i in range(212, 237)])
        self.assertIsNone(rows['223']['measured']['跳变边中点缺支持']['share'])
        self.assertTrue(all(r['question'] and r['decision'] and r['measured'] for r in rows.values()))


if __name__ == '__main__':
    unittest.main()
