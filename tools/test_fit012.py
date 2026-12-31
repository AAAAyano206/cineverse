import unittest

import numpy as np

from fit012 import FACE_TO_TIRE_CENTER, HUB_PIXELS, fit, side_camera


class TestFit012(unittest.TestCase):
    def test_hubs_reproject_to_independent_side_labels(self):
        hubs = np.asarray(fit()["hubs"])
        for side, rows in ((1, slice(0, 2)), (-1, slice(2, 4))):
            cam = side_camera(side)
            depth = (hubs[rows] - cam[:3]) @ cam[3:12].reshape(3, 3).T
            pixels = cam[12] * depth[:, :2] / depth[:, 2, None] + cam[13:15]
            np.testing.assert_allclose(pixels, HUB_PIXELS[rows], atol=1e-9, rtol=0)

    def test_proxy_frame_preserves_axes_and_exterior_face_offset(self):
        layout = fit()
        rotation = np.asarray(layout["R"])
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12, rtol=0)
        self.assertAlmostEqual(np.linalg.det(rotation), 1)
        self.assertGreater(rotation[0, 0], 0.99)
        self.assertGreater(rotation[2, 2], 0.99)
        local_hubs = (np.asarray(layout["hubs"]) - layout["origin"]) @ rotation
        self.assertLess(layout["axles"][0], 0)
        self.assertGreater(layout["axles"][1], 0)
        np.testing.assert_allclose(local_hubs[:, 0].reshape(2, 2).mean(axis=0), layout["axles"])
        np.testing.assert_allclose(local_hubs[:, 2].mean(), layout["hub_z"])
        self.assertAlmostEqual(np.abs(local_hubs[:, 1]).mean(),
                               layout["half_track"] + FACE_TO_TIRE_CENTER)
        self.assertTrue(0.26 <= layout["radius"] <= 0.39)


if __name__ == "__main__":
    unittest.main()
