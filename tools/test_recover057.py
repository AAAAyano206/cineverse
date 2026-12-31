"""Regression tests for recovery boundaries and neighbor evidence gates."""
import unittest

try:
    import cv2
    import numpy as np
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("optional image tests require NumPy and OpenCV") from exc
import recover057 as recover


class RecoveryTests(unittest.TestCase):
    def test_base_protection_and_no_alias(self):
        plate = np.zeros((768, 1344, 3), np.uint8)
        plate[180:225, 400:510] = 93
        for frame in (0, 51, 54, 95, 96, 215):
            with self.subTest(frame=frame):
                result = recover.propose(None, plate, None, frame)
                self.assertTrue(np.array_equal(result, plate))
                self.assertFalse(np.shares_memory(result, plate))

    def test_known_shift_checks_source_and_round_trip(self):
        xy = recover.grid((24, 48))
        mask = np.zeros(xy.shape[:2], np.float32)
        mask[7:19, 11:26] = 1
        offset = np.float32([5., -2.])
        proposal = xy + offset
        reverse = np.broadcast_to(-offset, xy.shape).copy()
        self.assertTrue(np.all(recover.cycle_gate(proposal, reverse, xy)))
        self.assertTrue(np.all(recover.geom_gate(proposal)))
        allowed = recover.source_gate(mask, proposal)
        self.assertTrue(allowed[10, 14])
        self.assertFalse(allowed[8, 14])
        self.assertFalse(allowed[10, 23])

    def test_sharp_donors_leave_eligible_detail_within_matte(self):
        cv2.setNumThreads(1)
        x, y = np.meshgrid(np.arange(90, dtype=np.float32), np.arange(68, dtype=np.float32))
        source = 80. + np.sin(.72 * x) * 12. + np.sin(.59 * y) * 9.
        base = recover.blur(source, 1.45)
        mask = (x > 15) & (x < 67) & (y > 11) & (y < 58)
        geometry = np.ones(mask.shape, dtype=bool)
        comparison = recover.compare(base, source, source)
        delta, accepted = recover.displacement(comparison, mask, geometry)
        self.assertTrue(accepted[mask].any())
        self.assertTrue(np.any(delta[mask]))
        self.assertFalse(np.any(delta[~mask]))
        self.assertLess(np.abs((base + delta - source)[mask]).mean(),
                        np.abs((base - source)[mask]).mean())


if __name__ == '__main__':
    unittest.main()
