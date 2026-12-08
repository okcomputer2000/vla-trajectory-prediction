import dataclasses
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from predictive_guard.field_data import FieldObservation, neighborhood_features
from predictive_guard.field_models import CoupledSurfaceDynamics, FieldConfig, FieldForecast, load_fields, save_fields
from predictive_guard.field_safety import FieldBounds, check_surfaces, surface_clearance
from predictive_guard.radar import PointCloud, RawLidarScan


def observation() -> FieldObservation:
    robot = np.zeros((4, 8), dtype=np.float32)
    robot[:, 2] = .2
    queries = np.array([[1., 0, 2], [1.2, .5, 1], [.7, -.3, .7]], dtype=np.float32)
    neighborhoods = np.zeros((4, 3, 2, 5), dtype=np.float32)
    neighborhoods[..., 4] = 1
    return FieldObservation(1., robot, np.zeros((3, 2)), queries, np.ones(3)*.05, neighborhoods,
                            np.ones(3), queries, np.array([0, 0, 1.35]), True, .01, .98)


class SurfaceFieldTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        torch.set_num_threads(2)

    def test_point_permutation_preserves_robot_and_permutes_environment(self):
        observed = observation()
        model = CoupledSurfaceDynamics(FieldConfig())
        model.fitted = True
        actions = np.ones((7, 2)) * .4
        original = model.predict(observed, actions)
        permutation = [2, 0, 1]
        permuted = dataclasses.replace(observed, queries=observed.queries[permutation],
                                      query_age=observed.query_age[permutation], valid=observed.valid[permutation],
                                      neighborhoods=observed.neighborhoods[:, permutation])
        predicted = model.predict(permuted, actions)
        np.testing.assert_allclose(predicted.robot, original.robot, atol=1e-6)
        np.testing.assert_allclose(predicted.points, original.points[:, permutation], atol=1e-6)

    def test_actions_reach_both_rollouts(self):
        model = CoupledSurfaceDynamics(FieldConfig())
        for transition in (model.system.transition, model.environment.transition):
            torch.nn.init.normal_(transition[-1].weight, std=.1)
        model.fitted = True
        before = model.predict(observation(), np.zeros((7, 2)))
        after = model.predict(observation(), np.ones((7, 2)))
        self.assertGreater(np.max(np.abs(after.robot - before.robot)), 1e-5)
        self.assertGreater(np.max(np.abs(after.points - before.points)), 1e-5)

    def test_sensor_protocol_has_no_truth_or_material_identity(self):
        names = {field.name for field in dataclasses.fields(RawLidarScan)}
        self.assertEqual(names, {"points_sensor", "point_times", "intensity", "capture_start", "capture_end", "available_at"})
        names = {field.name for field in dataclasses.fields(FieldObservation)}
        self.assertFalse(names & {"truth_robot", "truth_points", "material_labels", "release_at", "offset"})

    def test_future_cloud_and_query_ages_rejected(self):
        cloud = PointCloud(np.ones((3, 3)), np.ones(3)*1.1, np.ones(3), 1., 1.2, 1.3)
        with self.assertRaises(ValueError):
            neighborhood_features([cloud], np.ones((2, 3)), now=1.)
        with self.assertRaises(ValueError):
            dataclasses.replace(observation(), query_age=np.ones(3)*-.1)

    def test_real_robot_boxes_distinguish_pusher_contact_and_falling_object(self):
        robot = np.array([0, 0, .2, 0, 0, 0, 0, 0])
        surface = np.array([[.43, 0, .72]])
        allowed = surface_clearance(robot, surface, np.zeros((1, 3)))
        falling = surface_clearance(robot, surface, np.array([[0, 0, -2.]]))
        self.assertGreater(allowed[0], .05)
        self.assertLess(falling[0], 0)
        mast = surface_clearance(robot, np.array([[-.08, 0, 1.2]]), np.zeros((1, 3)))
        self.assertLess(mast[0], 0)

    def test_swept_collision_between_safe_endpoints(self):
        observed = observation()
        queries = np.array([[1, 0, 1.]])
        observed = dataclasses.replace(observed, queries=queries, query_age=np.zeros(1), valid=np.ones(1),
                                      neighborhoods=np.zeros((4, 1, 2, 5)))
        robot = observed.robot[-1:].copy()
        forecast = FieldForecast(robot, np.array([[[-1., 0, 1.]]]), np.zeros((1, 1, 3)), np.zeros((1, 3)), .1, "test")
        report = check_surfaces(observed, forecast, bounds=FieldBounds("test", observed.source, (.01,), ("cal",)))
        self.assertEqual(report["first_unsafe"], 1)
        self.assertEqual(report["safe_prefix"], 0)
        self.assertFalse(report["certificate"])

    def test_missing_calibration_is_unknown_and_wrong_model_rejected(self):
        observed = observation()
        forecast = FieldForecast(observed.robot[-1:], observed.queries[None], np.zeros((1, 3, 3)), np.zeros((3, 3)), .1, "test")
        self.assertEqual(check_surfaces(observed, forecast)["steps"][0]["label"], "unknown")
        with self.assertRaises(ValueError):
            check_surfaces(observed, forecast, bounds=FieldBounds("wrong", observed.source, (.01,), ("cal",)))

    def test_checkpoint_roundtrip(self):
        model = CoupledSurfaceDynamics(FieldConfig())
        model.fitted = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_fields(model, path)
            restored = load_fields(path)
            self.assertEqual(model.model_id, restored.model_id)
            np.testing.assert_array_equal(model.predict(observation(), np.ones((7, 2))).points,
                                          restored.predict(observation(), np.ones((7, 2))).points)


if __name__ == "__main__":
    unittest.main()
