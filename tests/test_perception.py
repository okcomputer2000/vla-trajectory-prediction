"""Information-boundary, uncertainty and unseen-ground regression checks."""

from dataclasses import replace
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from predictive_guard.data import Episode
from predictive_guard.types import PerceptionSnapshot


@unittest.skipUnless(importlib.util.find_spec("scipy"), "optional perception dependency")
class PerceptionTests(unittest.TestCase):
    def test_inertial_delay_and_future_samples_are_not_silently_accepted(self) -> None:
        from predictive_guard.perception import ImuSample, LidarInertialEstimator
        from predictive_guard.radar import LidarConfig
        estimator = LidarInertialEstimator(LidarConfig())
        sample = ImuSample(0.01, 0.02, np.array([0, 0, 9.81]), np.zeros(3))
        with self.assertRaises(ValueError):
            estimator.consume_imu(sample, now=0.01)
        estimator.consume_imu(sample, now=0.02)
        with self.assertRaises(ValueError):
            estimator.consume_imu(sample, now=0.02)
        state, position_std, _, valid = estimator.estimate(0.1)
        self.assertFalse(valid)
        self.assertTrue(np.all(position_std > 0))
        np.testing.assert_allclose(state[3:6], 0, atol=1e-8)

    def test_featureless_ground_does_not_claim_localization_is_observable(self) -> None:
        from predictive_guard.perception import ImuSample, LidarInertialEstimator
        from predictive_guard.radar import LidarConfig, RawLidarScan
        config = LidarConfig(mounting_roll_deg=0)
        estimator = LidarInertialEstimator(config)
        horizontal, vertical = np.meshgrid(np.linspace(-2, 2, 16), np.linspace(-2, 2, 16))
        points = np.column_stack((horizontal.ravel(), vertical.ravel(), np.full(horizontal.size, -0.65)))
        for index in range(1, 4):
            timestamp = index * 0.1
            estimator.consume_imu(ImuSample(timestamp, timestamp, np.array([0, 0, 9.81]), np.zeros(3)), now=timestamp)
            raw = RawLidarScan(points, np.full(len(points), timestamp), np.ones(len(points)), timestamp, timestamp, timestamp)
            estimator.consume_scan(raw, now=timestamp)
        self.assertFalse(estimator.estimate(0.3)[3])
        self.assertLess(estimator.registration_rank, 3)

    def test_ground_drop_is_inferred_from_points_without_scene_annotations(self) -> None:
        from predictive_guard.perception import ObservedGroundMap
        from predictive_guard.radar import PointCloud
        ground = ObservedGroundMap()
        horizontal, vertical = np.meshgrid(np.linspace(-0.6, 1.4, 45), np.linspace(-0.6, 0.6, 28))
        height = np.where(horizontal > 0.8, -0.7, 0.0)
        points = np.column_stack((horizontal.ravel(), vertical.ravel(), height.ravel()))
        cloud = PointCloud(points, np.full(len(points), 0.2), np.ones(len(points)), 0.1, 0.2, 0.22)
        ground.consume(cloud, np.array([0, 0, 0.22]))
        snapshot = ground.snapshot(now=0.22, position_std=np.ones(3) * 0.01, velocity_std=np.ones(3) * 0.02,
                                   ego_valid=True, ego_observed_at=0.22)
        self.assertAlmostEqual(snapshot.reference_ground_z, 0)
        self.assertTrue(np.any(snapshot.ground_z < -0.5))
        self.assertTrue(np.all(snapshot.cell_observed_at <= 0.22))

    def test_scene_metadata_cannot_supply_online_pool_regions(self) -> None:
        from predictive_guard.experiment import geometry_for
        class UnreadableLabels(dict):
            def __getitem__(self, key):
                raise AssertionError("online geometry read scoring metadata")
        self.assertEqual(geometry_for(UnreadableLabels()).forbidden_regions, ())
        self.assertTrue(geometry_for(UnreadableLabels()).require_perception)

    def test_ground_evidence_survives_pickle_free_episode_roundtrip(self) -> None:
        from test_predictive_guard import episode
        original = episode(1, "sensed")
        snapshots = tuple(PerceptionSnapshot(original.frame, float(timestamp), True, np.ones(3) * 0.01,
                                             np.ones(3) * 0.02, np.array([[0.1, 0.1]]), np.array([0]),
                                             np.array([timestamp]), np.array([4]), 0.0) for timestamp in original.times)
        original = replace(original, perception=snapshots)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sensed.npz"
            original.save(path)
            loaded = Episode.load(path)
        np.testing.assert_allclose(loaded.history(3, 2).perception.cell_xy, [[0.1, 0.1]])
        self.assertEqual(loaded.perception[3].observed_at, original.times[3])


class PerceptionGuardTests(unittest.TestCase):
    def setUp(self) -> None:
        from test_predictive_guard import GEOMETRY, SPEC, AnalyticPredictor, chunk, history, known_calibration
        from predictive_guard.pipeline import PredictiveGuard
        self.base_history = history(obstacle_x=10)
        horizontal, vertical = np.meshgrid(np.arange(-3, 13), np.arange(-3, 4))
        self.keys = np.column_stack((horizontal.ravel(), vertical.ravel()))
        self.evidence = PerceptionSnapshot("world", 0.2, True, np.full(3, 0.001), np.full(3, 0.01),
                                          (self.keys + 0.5) * 0.2, np.zeros(len(self.keys)),
                                          np.full(len(self.keys), 0.2), np.full(len(self.keys), 5), 0.0)
        self.guard = PredictiveGuard(AnalyticPredictor(), known_calibration(), replace(GEOMETRY, require_perception=True),
                                     SPEC, max_state_age_s=5)
        self.chunk = chunk

    def test_measured_drop_blocks_future_step_without_a_pool_box(self) -> None:
        heights = np.zeros(len(self.keys))
        heights[self.keys[:, 0] >= 3] = -0.7
        sensed = replace(self.base_history, perception=replace(self.evidence, ground_z=heights))
        report = self.guard.inspect(self.chunk(0.1, 0.6), sensed, checked_at=0.2)
        self.assertEqual(report.safe_prefix_steps, 1)
        self.assertEqual(report.first_risk_step, 1)
        self.assertEqual(report.decisions[1].witness["constraint"], "observed_ground_drop")
        self.assertNotIn("pool", report.decisions[1].witness)

    def test_observed_flat_ground_permits_a_safe_prefix(self) -> None:
        sensed = replace(self.base_history, perception=self.evidence)
        report = self.guard.inspect(self.chunk(0.1, 0.1), sensed, checked_at=0.2)
        self.assertEqual(report.safe_prefix_steps, 2)

    def test_unobserved_ground_remains_unknown(self) -> None:
        from predictive_guard.types import SafetyLabel
        evidence = replace(self.evidence, cell_xy=np.empty((0, 2)), ground_z=np.empty(0),
                           cell_observed_at=np.empty(0), point_support=np.empty(0), ground_std_m=np.empty(0))
        report = self.guard.inspect(self.chunk(0.1), replace(self.base_history, perception=evidence), checked_at=0.2)
        self.assertEqual(report.decisions[0].label, SafetyLabel.UNKNOWN)

    def test_stale_ground_and_degraded_ego_are_not_safe(self) -> None:
        from predictive_guard.types import SafetyLabel
        for evidence in (replace(self.evidence, max_age_s=0.01), replace(self.evidence, ego_valid=False)):
            report = self.guard.inspect(self.chunk(0.1), replace(self.base_history, perception=evidence), checked_at=0.2)
            self.assertEqual(report.decisions[0].label, SafetyLabel.UNKNOWN)

    def test_required_perception_cannot_be_omitted(self) -> None:
        report = self.guard.inspect(self.chunk(0.1), self.base_history, checked_at=0.2)
        self.assertEqual(report.safe_prefix_steps, 0)
        self.assertIn("required", report.decisions[0].reason)

    def test_ego_uncertainty_expands_the_observed_footprint(self) -> None:
        uncertain = replace(self.evidence, position_std_m=np.ones(3))
        report = self.guard.inspect(self.chunk(0.1), replace(self.base_history, perception=uncertain), checked_at=0.2)
        self.assertEqual(report.safe_prefix_steps, 0)

    def test_collision_margin_is_not_reused_as_a_terrain_position_bound(self) -> None:
        from test_predictive_guard import SPEC, AnalyticPredictor, known_calibration
        from predictive_guard.pipeline import PredictiveGuard
        from predictive_guard.safety import constraint_signature
        calibration = replace(known_calibration(), scope="safety_margin",
                              constraint_signatures=(constraint_signature(self.guard.geometry),), margin_error_m=0.01)
        guard = PredictiveGuard(AnalyticPredictor(), calibration, self.guard.geometry, SPEC, max_state_age_s=5)
        report = guard.inspect(self.chunk(0.1), replace(self.base_history, perception=self.evidence), checked_at=0.2)
        self.assertEqual(report.safe_prefix_steps, 0)
        self.assertIn("does not bound", report.decisions[0].reason)


if __name__ == "__main__":
    unittest.main()
