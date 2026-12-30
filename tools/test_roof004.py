"""004-B public regression and fault injection, using only the standard library."""
import math
import unittest

from roof004 import DATA, LIMIT, audit, digest, load, node_gaps, packet


class RoofChecks(unittest.TestCase):
    def setUp(self):
        self.rows = load()

    def test_locked_regression(self):
        self.assertEqual(digest(DATA), '74ee3fe692dd8fe11488ea2378f20d359221a099835ef609c98335233a6e29ba')
        result = audit(self.rows)
        for k, count, points, p, gap in (
            ('last', 141, 1307, 342, -28.78493833),
            ('rigid', 140, 1993, 350, -140.56192750),
            ('set', 140, 1457, 347, -47.71358862),
            ('node', 140, 1447, 344, -35.41166290),
            ('scan', 140, None, 343, -29.62404490),
        ):
            r = result[k]
            self.assertEqual((r['count'], r['strict'], r.get('point_hits'), r['worst_P'], r['min_mm']),
                             (count, count, points, p, gap))
        joint = [float(row['scan_minus_node_mm']) for row in self.rows[340:]]
        self.assertEqual((min(joint), max(joint)), (2.44017340, 10.56772603))

    def test_projection_sign_and_units(self):
        nodes = [[0, 0, 1.20]] * 16
        self.assertAlmostEqual(node_gaps(0, 0, 0, nodes, [.05]*16)[0], 1150.)
        self.assertAlmostEqual(node_gaps(0, 0, math.pi, nodes, [.05]*16)[0], -30.)
        with self.assertRaises(ValueError):
            node_gaps(0, 0, 0, nodes[:-1], [.05]*16)

    def test_censored_and_threshold(self):
        self.assertEqual(packet([0.]*16, True), ['', '', ''])
        self.assertEqual(packet([LIMIT]*16), ['-0.00100000', '0', ''])
        self.assertEqual(packet([0.]*15+[-.002]), ['-0.00200000', '15', '15'])

    def test_changed_clock_data_or_control_rejected(self):
        for p, field, value in (
            (339, 'last_step', '13600'), (339, 'last_site_N', '0'),
            (339, 'last_mm', ''), (339, 'last_site', '8'), (338, 'last_mm', '0'),
            (343, 'scan_minus_node_mm', self.rows[344]['scan_minus_node_mm']),
            (343, 'scan_mm', 'nan'), (344, 'node_mm', '0'),
            (350, 'rigid_mm', '0'), (350, 'set_mm', 'inf'),
            (350, 'node_negative_sites', '5|5'), (350, 'roof_ticks', '39'),
        ):
            with self.subTest(p=p, field=field), self.assertRaises(ValueError):
                audit(self.rows[:p]+[{**self.rows[p], field: value}]+self.rows[p+1:])
        with self.assertRaises(ValueError):
            audit(self.rows[:-1])


if __name__ == '__main__':
    unittest.main()
