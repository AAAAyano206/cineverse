import unittest

import numpy as np

from pose011 import angle_error_deg, rigid_fit, roll_matrix, sweep_poses


class Pose011(unittest.TestCase):
    def setUp(self):
        self.points = np.array([
            [1.0, 0.8, 2.0], [1.8, -0.5, 0.5], [-1.0, 0.2, 0.1],
            [0.0, -0.3, 2.5], [0.4, 0.9, 1.2], [-0.9, -1.0, 0.4],
        ])

    def test_fit_recovers_proper_rotation_and_translation_at_inversion(self):
        quarter_turn_z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        rotation = quarter_turn_z @ roll_matrix(180)
        center = np.array([2., -3., 0.7])
        world = self.points @ rotation.T + center
        fit_center, fit_rotation, errors = rigid_fit(self.points, world)
        np.testing.assert_allclose(fit_center, center, atol=1e-12)
        np.testing.assert_allclose(fit_rotation, rotation, atol=1e-12)
        np.testing.assert_allclose(errors, 0, atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(fit_rotation), 1)
        self.assertAlmostEqual(angle_error_deg(roll_matrix(180), np.eye(3)), 180)

    def test_fit_keeps_reflections_and_deformations_in_residual(self):
        reflected = self.points * [-1, 1, 1]
        _, rotation, errors = rigid_fit(self.points, reflected)
        self.assertAlmostEqual(np.linalg.det(rotation), 1)
        self.assertGreater(errors.max(), 0.1)

        deformed = self.points.copy()
        deformed[0, 2] += 0.25
        _, _, errors = rigid_fit(self.points, deformed)
        self.assertGreater(errors.max(), 0.1)

    def test_collinear_and_invalid_points_are_rejected(self):
        collinear = np.outer([0, 1, 2], [1, 2, 3])
        with self.assertRaisesRegex(ValueError, "noncollinear"):
            rigid_fit(collinear, collinear)
        with self.assertRaisesRegex(ValueError, "finite"):
            rigid_fit(self.points, np.full_like(self.points, np.nan))

    def test_sweep_normalizes_initial_world_pose_and_covers_inversions(self):
        initial = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]) @ roll_matrix(44)
        origin = np.array([-30., 21., 11.])
        normalized = self.points - self.points.mean(axis=0)
        p0 = normalized @ initial.T + origin
        poses, metrics = sweep_poses(p0, origin, initial)
        self.assertEqual(len(poses), 121)
        for degree in (0, 45, 90, 120, 150, 180, 270, 360):
            with self.subTest(degree=degree):
                pose = poses[degree // 3]
                self.assertEqual(pose["center"], [0., 0., 0.])
                rotation = np.array(pose["R"])
                np.testing.assert_allclose(rotation, roll_matrix(degree), atol=1e-12)
                np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(rotation), 1)
        self.assertLess(metrics["max_position_error_m"], 1e-12)
        self.assertLess(metrics["max_center_error_m"], 1e-12)
        self.assertLess(metrics["max_angle_error_deg"], 1e-10)
        self.assertLess(metrics["max_covariance_abs_error_m2"], 1e-12)
        self.assertLess(metrics["max_normal_error"], 1e-12)
        self.assertTrue(metrics["controls"]["transposed_rotation_detected"])
        self.assertTrue(metrics["controls"]["shifted_center_detected"])


if __name__ == "__main__":
    unittest.main()
