import json
import unittest

try:
    import cv2
    import numpy as np
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("optional image tests require NumPy and OpenCV") from exc

import fold077


class FoldControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        y, x = np.indices((768, 1344), dtype=np.float32)
        cls.frame = np.stack((x % 173, (y * .7 + x * .3) % 142, y % 94), axis=2).astype(np.uint8)
        cls.frame.setflags(write=False)

    def test_empty_and_precontact(self):
        blank = np.empty((0, 0, 3), np.uint8)
        np.testing.assert_array_equal(fold077.apply(blank, 110), blank)
        for f in (0, 52, 68, 69, 216):
            out = fold077.apply(self.frame, f)
            self.assertIsNot(out, self.frame)
            np.testing.assert_array_equal(out, self.frame)

    def test_frozen_holdout_is_outside_experiment(self):
        self.assertFalse((set(fold077.MEASURE) | set(fold077.PREVIEW)) & fold077.HOLDOUT)

    def test_geometry_is_local_and_ablations_work(self):
        all_on = fold077.apply(self.frame, 95)
        off = fold077.apply(self.frame, 95, roof=False, door=False, abrasion=False)
        np.testing.assert_array_equal(off, self.frame)
        self.assertEqual(all_on.shape, self.frame.shape)
        self.assertEqual(all_on.dtype, np.uint8)
        self.assertFalse(np.shares_memory(all_on, self.frame))
        y, x = np.nonzero(np.any(all_on != self.frame, axis=-1))
        self.assertGreater(len(x), 100)
        self.assertTrue(np.all((x > 300) & (x < 400) & (y > 200) & (y < 265)))
        for feature in ('roof', 'door', 'abrasion', 'reflection'):
            alt = fold077.apply(self.frame, 95, **{feature: False})
            self.assertFalse(np.array_equal(all_on, alt), feature)

    def test_model_report_is_serializable(self):
        report = fold077.mechanics()
        self.assertTrue(report['083']['pass'])
        self.assertTrue(report['095']['pass'])
        json.dumps(report, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
