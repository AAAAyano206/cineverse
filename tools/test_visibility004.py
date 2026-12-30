"""Regression and fail-closed tests for 004-E (no private source or service)."""
from collections import Counter
import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import visibility004 as vis
from visibility004_check import HEADER, check


class CheckVisibility004(unittest.TestCase):
    def test_complete_replay(self):
        rows = vis.replay(vis.geometry())
        self.assertEqual(rows, vis.read_csv(vis.BASE/"rays.csv", vis.FIELDS))
        self.assertEqual(len(rows), 235)
        self.assertEqual({row[-1] for row in rows}, {"unknown"})
        self.assertEqual({row[0] for row in rows if row[4] == "1"}, {"20", "21"})
        table = vis.summary(rows)
        self.assertEqual(table["groups"]["unheld"]["order"], {"miss": 112, "front": 35, "back": 13})
        self.assertEqual(table["groups"]["held"]["order"], {"miss": 5, "front": 70})
        self.assertEqual(table["refinement_changes"], 0)
        self.assertFalse(table["export_allowed"])
        front = [(int(row[2]), int(row[1])) for row in rows if row[4] == "0" and row[9] == "front"]
        self.assertEqual(front, [(p, n) for p in range(280, 340) for n in (1, 2) if
                                 (n == 1 and (p <= 289 or p >= 324)) or (n == 2 and p >= 331)])
        self.assertEqual(sum(p % 5 == 0 for p, _ in front), 6)
        self.assertEqual(Counter(row[-2] for row in rows), {"wheel": 150, "body": 85})

    def test_independent_smooth_and_discrete_checks(self):
        rows, changes, worst, support = check()
        self.assertEqual(rows, vis.read_csv(vis.BASE/"crosscheck.csv", HEADER))
        self.assertFalse(changes)
        self.assertEqual(worst[1], ["19", "1", "324"])
        self.assertAlmostEqual(worst[0], 55.48249, places=3)
        self.assertEqual(support["0", "front", "1"], 21)
        self.assertEqual(support["0", "miss", "1"], 11)

    def test_missing_shifted_or_invalid_geometry(self):
        data = vis.geometry()
        for broken in (data[:-1], [data[1], data[0], *data[2:]], [data[0], *data[:-1]]):
            with self.assertRaises(ValueError):
                vis.replay(broken)
        for field, bad in (("dx", "nan"), ("dy", ".3001728995"), ("other_line_m", ".42"),
                           ("segment_z_m", "0"), ("hub_z_m", ".30"), ("hub_curb_m", ".3"),
                           ("segment_curb_m", "-1")):
            changed = data[0].copy()
            changed[vis.GEOMETRY.index(field)] = bad
            with self.assertRaises(ValueError):
                vis.replay([changed, *data[1:]])

    def test_forged_identity_and_release_rejected(self):
        rows = vis.read_csv(vis.BASE/"rays.csv", vis.FIELDS)
        with TemporaryDirectory() as directory:
            temp = Path(directory)
            actual = vis.BASE
            try:
                vis.BASE = temp
                (temp/"geometry.csv").write_bytes((actual/"geometry.csv").read_bytes())
                for index, field, bad in [(0, "visibility", "confirmed"), (-1, "held", "0"),
                                          (0, "part", "A/left-door"), (0, "hit_m", "NaN")]:
                    forged = [row.copy() for row in rows]
                    forged[index][vis.FIELDS.index(field)] = bad
                    with (temp/"rays.csv").open("w", newline="") as fp:
                        csv.writer(fp).writerows([vis.FIELDS, *forged])
                    with self.assertRaisesRegex(ValueError, "published ray mismatch"):
                        from unittest.mock import patch
                        with patch.object(sys, "argv", ["visibility004.py"]):
                            vis.main()
            finally:
                vis.BASE = actual

    def test_order_and_identity(self):
        target = (4., vis.TARGET)
        for hits, expected in (
            ([target, (4.25, "silver")], "confirmed"),
            ([target, (3.75, "silver")], "occluded"),
            ([target, (3.75, None)], "unknown"),
            ([target, (4., "silver")], "unknown"),
            ([target, (4.+vis.EPS, "silver")], "unknown"),
            ([(4.-vis.EPS, "silver")], "unknown"),
            ([(3.75, vis.TARGET)], "unknown"),
            ([(4., None)], "unknown"),
            ([], "unknown"),
        ):
            self.assertEqual(vis.first_surface(4., hits, True), expected)
            self.assertEqual(vis.first_surface(4., hits, False), "unknown")
        with self.assertRaises(ValueError):
            vis.first_surface(4., [(float("nan"), vis.TARGET)], True)

    def test_ray_is_forward_and_finite_patch_is_not_a_box(self):
        tri = np.array([[[-1., -1., 1.], [1., -1., 1.], [0., 1., 1.]]])
        direction = np.array([0., 0., 1.])
        self.assertAlmostEqual(vis.nearest(np.zeros(3), direction, tri), 1.)
        self.assertAlmostEqual(vis.nearest(np.zeros(3), direction, tri[:, ::-1]), 1.)
        self.assertIsNone(vis.nearest(np.zeros(3), -direction, tri))
        self.assertIsNone(vis.nearest(np.array([.9, .9, 0.]), direction, tri))
        self.assertIsNone(vis.nearest(np.zeros(3), np.array([1., 0., 0.]), tri))

    def test_cli_refuses_release(self):
        result = subprocess.run([sys.executable, "-B", str(Path(vis.__file__)), "--require-visible"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn('"export_allowed": false', result.stdout)
        self.assertNotIn('"weights"', result.stdout)


if __name__ == "__main__":
    unittest.main()
