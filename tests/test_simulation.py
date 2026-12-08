from dataclasses import replace
import importlib.util
import unittest

import numpy as np

from predictive_guard.data import TrajectoryWindows
from predictive_guard.models import ModelConfig
from predictive_guard.safety import segment_box_distance


class RegionTests(unittest.TestCase):
    def test_pool_crossing_between_endpoints(self) -> None:
        lower, upper = np.array([0, -1, -1]), np.array([1, 1, 1])
        self.assertEqual(segment_box_distance(np.array([-2, 0, 0]), np.array([3, 0, 0]), lower, upper), 0)
        self.assertAlmostEqual(segment_box_distance(np.array([-2, 2, 0]), np.array([3, 2, 0]), lower, upper), 1)

    def test_kinematic_prior_integrates_velocity_in_physical_units(self) -> None:
        import torch
        from predictive_guard.models import CoupledDynamics
        model = CoupledDynamics(ModelConfig(6, 6, 2, "test", 0.1, "test", "world", kinematic_prior=True))
        state = torch.tensor([[[1.0, 2.0, 3.0, 0.5, -0.5, 0.0]]])
        integrated = model.integrate(state, state.clone(), torch.zeros(6), torch.ones(6))
        np.testing.assert_allclose(integrated.numpy()[0, 0, :3], [1.05, 1.95, 3.0], atol=1e-6)


@unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("scipy"), "optional simulation dependencies")
class SensorSimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from predictive_guard.simulation import SceneConfig, collect
        cls.record = collect(SceneConfig(14021, "impact", steps=35, density_fraction=0.5))

    def test_observations_are_separate_from_physics_labels(self) -> None:
        episode = self.record.episode
        from predictive_guard.simulation import ROBOT_INPUT_NAMES
        self.assertEqual(episode.robot.shape[1], len(ROBOT_INPUT_NAMES))
        self.assertEqual(episode.environment.shape[2], 12)
        self.assertFalse(np.array_equal(episode.environment[..., :6], episode.truth_environment[..., :6]))
        self.assertTrue(np.any(episode.observed_at[:, 0] < episode.times))
        self.assertTrue(episode.valid.any())
        self.assertFalse(np.array_equal(episode.robot[..., :6], episode.truth_robot[..., :6]))
        self.assertEqual(episode.frame, "local_start")
        self.assertTrue(any(snapshot.ego_valid for snapshot in episode.perception))
        self.assertFalse(hasattr(self.record.clouds[0], "points_world"))
        config = ModelConfig(episode.robot.shape[1], 12, 2, episode.action_identity, 0.05, episode.source, episode.frame,
                             history_steps=3, horizon=3, robot_prediction_dim=6, object_prediction_dim=6)
        windows = TrajectoryWindows([episode], config)
        _, end = windows.indices[0]
        np.testing.assert_allclose(windows[0][4].numpy(), episode.truth_robot[end + 1:end + 4], rtol=1e-6, atol=1e-5)

    def test_scans_preserve_timing_and_realistic_density(self) -> None:
        config = self.record.metadata["lidar"]
        self.assertEqual(config["rotation_hz"], 11)
        self.assertEqual(config["effective_points_per_second"], 21600)
        for cloud in self.record.clouds:
            self.assertGreater(cloud.available_at, cloud.capture_end)
            self.assertGreaterEqual(cloud.capture_start, 0)
            self.assertTrue(np.all(cloud.point_times <= cloud.capture_end))

    def test_sdk_pose_conversion_checks_clock_and_extrinsics(self) -> None:
        from predictive_guard.radar import cloud_from_unitree
        points = np.array([[1.0, 0, 0], [1.0, 0, 0]])
        poses = np.array([[0, 0, 0], [0.1, 0, 0]])
        rotations = np.broadcast_to(np.eye(3), (2, 3, 3))
        cloud = cloud_from_unitree(points, np.ones(2), np.array([0, 0.01]), stamp=1,
                                   sensor_positions=poses, sensor_rotations=rotations, received_at=1.02)
        np.testing.assert_allclose(cloud.points_world[:, 0], [1, 1.1])
        with self.assertRaises(ValueError):
            cloud_from_unitree(points, np.ones(2), np.array([0, 0.01]), stamp=1,
                               sensor_positions=poses, sensor_rotations=rotations, received_at=0.5)


if __name__ == "__main__":
    unittest.main()
