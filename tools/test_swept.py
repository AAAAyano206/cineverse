"""Positive and negative controls for 001c. Standard library only."""
import math
import unittest

from swept import SHIFTS, geometry, kernel, load, run, segment_d2, shift, swept, top


class SweepChecks(unittest.TestCase):
    def setUp(self):
        self.data = load()

    def test_five_registered_compositions(self):
        # Raw and mean are deliberately uncapped historical controls.
        for name, offset in SHIFTS.items():
            stats, rows = run(shift(self.data, *offset))
            expected = {
                "original": ((7, 39, 59), (1, 4, 58), [10, 10, 11, 12, 15]),
                "horizontal": ((7, 34, 56), (1, 9, 55), [10, 12, 11, 11, 12]),
                "vertical": ((5, 30, 56), (0, 6, 57), [9, 11, 11, 11, 13]),
            }["original" if name == "original" else "horizontal" if offset[0] else "vertical"]
            for arm, counts in zip(("archive", "mean"), expected[:2]):
                self.assertEqual(tuple(stats[arm][k] for k in ("guide", "between", "writes")), counts)
            self.assertTrue(stats["swept"]["passed"])
            self.assertEqual([w["writes"] for w in rows["swept"]], expected[2])
            self.assertEqual(stats["archive"]["silver"], int(name != "original"))
            for row, control in zip(rows["swept"], rows["archive"], strict=True):
                self.assertTrue(all(n <= cap for n, cap in zip(row["point_counts"], control["point_counts"])))
                self.assertLessEqual(row["writes"], control["writes"])
                for item in row["sparse"]:
                    self.assertTrue(item["cells"])
                    self.assertTrue(all(.045 < v <= 1 for x, y, v in item["cells"]))

    def test_distance_clamps_and_ties(self):
        self.assertEqual(segment_d2((3, 4), (0, 0), (0, 0)), 25)
        self.assertEqual(segment_d2((1, 2), (0, 0), (2, 0)), 4)
        self.assertEqual(segment_d2((3, 2), (0, 0), (2, 0)), 5)
        self.assertEqual(list(top({(1, 2): 1, (3, 1): 1, (2, 1): 1}, 2)), [(2, 1), (3, 1)])
        self.assertEqual(kernel([[10, 9]], .65), kernel([[10, 9], [10, 9]], .65))
        for invalid in ([], [[math.nan, 0]]):
            with self.assertRaises(ValueError):
                kernel(invalid, .65)

    def test_future_positions_cannot_change_selector(self):
        _, before = run(self.data)
        self.data[2]["rows"][-1][5] = [35, 20]
        stats, after = run(self.data)
        self.assertEqual(before["swept"][2]["sparse"], after["swept"][2]["sparse"])
        self.assertEqual(stats["swept"]["between"], 1)
        self.assertFalse(stats["swept"]["passed"])

    def test_vetoes_do_not_relocate_or_drop_points(self):
        for key in ("silver", "mixed"):
            data = load()
            w = data[2]
            selected = swept(w, geometry(w, "archive"))
            x, y = sorted(selected[0]["writes"])[0]
            if key == "silver":
                w["rows"][-1][1:5] = [x+.9, y+.9, x+1.2, y+1.2]
            else:
                w["roof"].append([x, y, .65])
            stats, _ = run(data)
            self.assertGreater(stats["swept"][key], 0)
            self.assertFalse(stats["swept"]["passed"])
            self.assertEqual([p["writes"] for p in selected],
                             [p["writes"] for p in swept(w, geometry(w, "archive"))])

    def test_missing_input_stops(self):
        self.data[2]["rows"].pop()
        with self.assertRaises(ValueError):
            run(self.data)
        with self.assertRaises(ValueError):
            run([])


if __name__ == "__main__":
    unittest.main()
