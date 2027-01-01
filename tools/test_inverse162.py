"""Validation for the wheel-pose audit's geometric and provenance assumptions."""
import unittest
from unittest.mock import patch

import numpy as np

from inverse162 import (ANCHORS, FOUR, blocked, camera_origin, degrees, focal_identity,
                        geometry, hinge_solutions, intrinsics, label_case, nominal_points, predict_fourth,
                        project, sphere_span, synthetic, view)


class PoseControls(unittest.TestCase):
    def test_metric_pinhole_and_homography_recover_known_pose(self):
        lens, model = intrinsics(), geometry()
        expected, pixels, actual = synthetic(lens, model)
        self.assertLess(actual[2], 1e-5)
        self.assertLess(degrees(view(expected), view(actual)), 1e-3)
        self.assertAlmostEqual(np.sqrt(focal_identity(pixels, lens)), 1000., places=2)
        self.assertLess(predict_fourth(model, pixels, lens, 3)["nearest_px"], 1e-5)

    def test_two_wheels_admit_widely_separated_views(self):
        lens, model = intrinsics(), geometry()
        xy = nominal_points()[40]
        witnesses = [view(p) for p, e in hinge_solutions(model, xy, lens) if e < 1e-6]
        self.assertGreater(sphere_span(witnesses), 45)

    def test_world_shift_is_unobservable(self):
        lens, model = intrinsics(), geometry()
        true_pose, xy, _ = synthetic(lens, model)
        shift = np.array([.2, -.6, .1])
        r = true_pose[0]
        np.testing.assert_allclose(project(model+shift,
            (r, true_pose[1]-(project_rotation(r) @ shift).reshape(3, 1)), lens)[0], xy)
        self.assertGreater(np.linalg.norm(camera_origin(true_pose)), 1)

    def test_axis_box_blocks_only_far_wheel_in_side_view(self):
        model = geometry()
        camera = np.array([0., -2., .12])
        self.assertFalse(blocked(camera, model[0]))
        self.assertTrue(blocked(camera, model[2]))

    def test_swapped_order_can_have_no_positive_depth_solution(self):
        lens, model = intrinsics(), geometry()
        true_pose, xy, _ = synthetic(lens, model)
        with patch("inverse162.branches", return_value=[]):
            result = label_case(model, xy[[0, 3, 2, 1]], lens, true_pose)
        self.assertFalse(result["positive_depth_solution"])
        self.assertIsNone(result["rmse_px"])
        exact = label_case(model, xy[[2, 3, 0, 1]], lens, true_pose)
        self.assertTrue(exact["positive_depth_solution"])
        self.assertGreater(exact["apparent_view_change_deg"], 15)

    def test_missing_and_interpolated_distinction(self):
        points = nominal_points()
        self.assertEqual(points[47].shape, (2, 2))
        self.assertEqual(points[48].shape, (4, 2))
        self.assertNotIn(49, ANCHORS)
        self.assertIn(49, FOUR)


def project_rotation(vector):
    import cv2
    return cv2.Rodrigues(vector)[0]


if __name__ == "__main__":
    unittest.main()
