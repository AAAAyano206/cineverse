"""Regression and negative controls for the archived four-second shot."""
import copy
import math
import unittest

from door_tracking import evaluate, footprint, geometry, load, nearest, summarize


class DoorChecks(unittest.TestCase):
    def setUp(self):
        self.windows = load()
        self.records = evaluate(self.windows)

    def test_frozen_pair(self):
        result = summarize(self.records)
        self.assertEqual((result["anchors"], result["guide"], result["between"]), (14, 47, 188))
        for arm, counts in (("archive", (7, 39, 7, 37)), ("mean", (1, 4, 0, 1))):
            self.assertEqual(result[arm], dict(zip(
                ("self_guide", "self_between", "door_guide", "door_between", "silver", "mixed", "empty"),
                (*counts, 0, 0, 0))))
        self.assertTrue(result["improved"])
        self.assertEqual(result["regressions"], [])
        self.assertFalse(result["complete_and_isolated"])
        self.assertEqual(result["diameter_ge_3_6"], [[19, 0]])
        hard = next(r for r in self.records if (r["token"], r["node"]) == (19, 0))
        self.assertAlmostEqual(hard["diameter"], math.sqrt(17))
        self.assertEqual(hard["mean"]["self_guide"], [320])
        self.assertEqual(hard["mean"]["door_between"], [339])

    def test_off_grid_and_ties(self):
        self.assertEqual(nearest([1.5, 12.5]), (2, 13))
        self.assertEqual(footprint(65, 30, .65), (set(), set()))
        self.assertFalse(footprint(1, 1, .045)[1])
        self.assertNotIn((0, 0), footprint(0, 0, 1)[0])

    def test_incomplete_window_stops(self):
        self.windows[0]["rows"].pop()
        with self.assertRaises(ValueError):
            evaluate(self.windows)

    def test_non_guide_never_selects_centers(self):
        w = self.windows[0]
        orig = geometry(w, "mean")
        w["rows"][1][5][0] += 10
        self.assertEqual(geometry(w, "mean"), orig)

    def test_silver_and_roof_conflicts_block(self):
        w = self.windows[0]
        x, y = geometry(w, "mean")[0]["center"]
        for key in ("silver", "mixed", "empty"):
            altered = copy.deepcopy(self.windows)
            if key == "silver":
                altered[0]["rows"][-1][1:5] = [x, y, x, y]
            if key == "mixed":
                altered[0]["roof"].append([x, y, .75])
            if key == "empty":
                altered[0]["door"][0]["weight"] = .01
            result = summarize(evaluate(altered))
            self.assertGreater(result["mean"][key], 0)
            self.assertFalse(result["improved"])
            self.assertFalse(result["complete_and_isolated"])

    def test_single_regression_blocks_aggregate_gain(self):
        self.records[-1]["mean"]["self_between"].append(364)
        self.assertFalse(summarize(self.records)["improved"])


if __name__ == "__main__":
    unittest.main()
