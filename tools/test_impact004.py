"""004-A negative controls that consume no model or reference trajectory slots."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main, skipUnless

from impact004_common import (
    BUMPER_OFFSETS, DESIGN_SHA, WHEEL_OFFSETS, check_design, np, origins, sha, write_json,
)
from impact004_join import compare, join


class ScoreControls(TestCase):
    def test_frozen_hash_and_classification(self):
        check_design()
        miss = {"contact": False, "first_t_s": None, "first_pair": None}
        predicted = {"contact": True, "first_t_s": .9, "first_pair": ["chassis", "chassis"]}
        actual = {"contact": True, "first_t_s": .8125, "first_pair": ["wheel_front_left", "bumper_1"]}
        self.assertEqual(compare(miss, actual), ("FN", None))
        self.assertEqual(compare(predicted, miss), ("FP", None))
        self.assertEqual(compare(miss, miss), ("TN", None))
        label, error = compare(predicted, actual)
        self.assertEqual(label, "TP")
        self.assertAlmostEqual(error, .0875)
        with self.assertRaisesRegex(ValueError, "off the frozen clock"):
            compare({**predicted, "first_t_s": .875}, actual)

    def test_join_rejects_modified_prediction_and_out_of_order_reference(self):
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            forecast = directory / "predictions.json"
            reference = directory / "reference.json"
            write_json(forecast, {"design_sha256": DESIGN_SHA})
            seal = {"design_sha256": DESIGN_SHA, "prediction_sha256": sha(forecast), "sealed_unix_ns": 2}
            write_json(directory / "prediction_seal.json", seal)
            write_json(reference, {"prediction_seal": seal, "design_sha256": DESIGN_SHA, "started_unix_ns": 1})
            with self.assertRaisesRegex(ValueError, "order"):
                join(directory)
            reference.unlink()
            write_json(reference, {"prediction_seal": seal, "design_sha256": DESIGN_SHA, "started_unix_ns": 3})
            forecast.write_text(forecast.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "integrity"):
                join(directory)


@skipUnless(find_spec("torch"), "native model environment required")
class GeometryControls(TestCase):
    def test_parts_with_same_xy_are_separated_by_height(self):
        from impact004_predict import contact_frame

        centers = origins(0.)[:, None, :] + np.array(((0., 0., 0.), *BUMPER_OFFSETS, *WHEEL_OFFSETS))
        centers[0, :, 0] += 12.
        rotation = np.broadcast_to(np.eye(3), (2, 3, 3))
        self.assertGreater(len(contact_frame(centers, rotation)[0]), 0)
        centers[0, :, 2] += 1.5
        self.assertEqual(contact_frame(centers, rotation), ([], 0.))

    def test_separating_axis_after_broad_phase_overlap(self):
        from impact004_predict import BOX_AXES, SIGNS, signed_projection_gap

        diagonal = 1 / np.sqrt(2)
        rotated = np.array(((diagonal, diagonal, 0.), (-diagonal, diagonal, 0.), (0., 0., 1.)))
        a, b = SIGNS, SIGNS @ rotated + [2., 2., 0.]
        self.assertTrue(np.all(a.max(axis=0) > b.min(axis=0) + .05))
        self.assertGreater(signed_projection_gap(a, b, BOX_AXES, BOX_AXES, rotated, rotated), 0.)


@skipUnless(find_spec("mujoco"), "MuJoCo reference environment required")
class ReferenceControls(TestCase):
    def test_filters_road_same_car_and_orders_cross_car(self):
        from impact004_reference import cross_parts

        owners = {1: ("A", "chassis"), 2: ("A", "bumper_1"), 3: ("B", "chassis")}
        self.assertIsNone(cross_parts(owners, SimpleNamespace(geom1=0, geom2=1)))
        self.assertIsNone(cross_parts(owners, SimpleNamespace(geom1=1, geom2=2)))
        self.assertEqual(cross_parts(owners, SimpleNamespace(geom1=3, geom2=2)), ("bumper_1", "chassis"))

    def test_reference_requires_prediction_seal_before_dispatch(self):
        from impact004_reference import run

        with TemporaryDirectory() as temp:
            directory = Path(temp)
            with self.assertRaises(FileNotFoundError):
                run(directory)
            self.assertFalse((directory / "reference_attempts.jsonl").exists())


if __name__ == "__main__":
    main()
