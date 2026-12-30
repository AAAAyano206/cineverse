import copy
import unittest

from identity004 import COCKPIT, DIRECTIONS, assess, orbit_coverage


class IdentityAuditTest(unittest.TestCase):
    def setUp(self):
        self.assets = {
            "clip": {"asset": "test-car", "kind": "pixels"},
            "other": {"asset": "other-car", "kind": "pixels"},
            "path": {"asset": "test-car", "kind": "trajectory"},
            "proxy": {"asset": "test-car", "kind": "altered-surface"},
        }
        self.record = {
            "directions": {
                side: {"state": "readable", "source": "clip", "locator": index, "face": side}
                for index, side in enumerate(DIRECTIONS)
            },
            "cockpit": {
                name: {"state": "readable", "source": "clip", "locator": 6}
                for name in COCKPIT
            },
            "continuity": {
                "state": "sampled-readable",
                "orientation": [{"expected": "front", "visible_end": "front"}],
            },
        }
        self.record["cockpit"]["handedness"]["side"] = "left"

    def test_complete_same_asset_record_is_admitted(self):
        self.assertTrue(assess("test-car", self.record, self.assets)["admitted"])

    def test_negative_cases(self):
        mutations = (
            ("other-car", "directions", "bottom", "source", "other", "bottom:unbound"),
            ("pose-only", "directions", "top", "source", "path", "top:unconfirmed"),
            ("oblique", "directions", "top", "face", "front-left", "top:unconfirmed"),
            ("chassis-proxy", "directions", "bottom", "source", "proxy", "bottom:unconfirmed"),
            ("unreadable", "directions", "bottom", "state", "unreadable", "bottom:unreadable"),
            ("driving-side", "cockpit", "handedness", "side", None, "handedness:unknown"),
            ("swapped-end", "directions", "front", "face", "rear", "front:unconfirmed"),
            ("duplicate-frame", "directions", "rear", "locator", 0, "rear:duplicate"),
        )
        for name, section, row, field, new, expected in mutations:
            with self.subTest(name=name):
                candidate = copy.deepcopy(self.record)
                candidate[section][row][field] = new
                result = assess("test-car", candidate, self.assets)
                self.assertFalse(result["admitted"])
                self.assertEqual(result["first_blocker"], expected)

    def test_missing_top_is_first_blocker_even_if_bottom_and_anchor_also_fail(self):
        del self.record["directions"]["top"]
        self.record["directions"]["bottom"]["state"] = "unreadable"
        del self.record["cockpit"]["console"]
        self.assertEqual(
            assess("test-car", self.record, self.assets)["blockers"],
            ["top:missing", "bottom:unreadable", "console:missing"],
        )

    def test_swapped_end_while_turning_is_rejected(self):
        self.record["continuity"]["orientation"][0]["visible_end"] = "rear"
        self.assertEqual(
            assess("test-car", self.record, self.assets)["first_blocker"],
            "continuity:end-mismatch",
        )

    def test_archived_orbit_has_four_side_axes_and_no_top_or_bottom(self):
        audit = orbit_coverage()
        self.assertEqual(
            [audit[side]["closest_frame"] for side in ("front", "left", "rear", "right")],
            [0, 120, 240, 360],
        )
        self.assertAlmostEqual(audit["front"]["azimuth_offset_deg"], 0.000231, places=6)
        self.assertAlmostEqual(audit["elevation_deg"], 13.604, places=3)
        self.assertEqual(audit["top"]["frames_within_30_deg"], 0)
        self.assertEqual(audit["bottom"]["frames_within_30_deg"], 0)


if __name__ == "__main__":
    unittest.main()
