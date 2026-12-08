import unittest
from dataclasses import replace

import numpy as np

from predictive_guard.adaptive import AdaptiveJointPredictor, RecursiveAffine
from predictive_guard.calibration import Calibration
from predictive_guard.data import Episode
from predictive_guard.models import CoupledDynamics, ModelConfig


def make_episode() -> Episode:
    times = np.arange(10) * 0.1
    actions = np.zeros((9, 1))
    robot = np.zeros((10, 1))
    objects = np.zeros((10, 1, 6))
    for index in range(9):
        actions[index, 0] = 0.2
        robot[index + 1, 0] = robot[index, 0] + actions[index, 0] + 0.4
        objects[index + 1, 0, 0] = objects[index, 0, 0] + 0.1
    return Episode(times, robot, objects, actions, ("obj",), "episode", "unit", "synthetic", "world")


class AdaptiveTests(unittest.TestCase):
    def test_rls_forgetting_adapts_each_transition(self) -> None:
        estimator = RecursiveAffine(2, 1, forgetting=0.9)
        for _ in range(40):
            estimator.update(np.array([1.0, 2.0]), np.array([3.0]))
        prediction, variance = estimator.predict(np.array([1.0, 2.0]))
        self.assertAlmostEqual(prediction[0], 3.0, delta=0.001)
        self.assertGreater(variance, 0)
        self.assertEqual(estimator.updates, 40)

    def test_forgetting_tracks_a_change_in_dynamics(self) -> None:
        adaptive = RecursiveAffine(1, 1, forgetting=0.95)
        cumulative = RecursiveAffine(1, 1, forgetting=1.0)
        for target in [0.0] * 60 + [1.0] * 30:
            for estimator in (adaptive, cumulative):
                estimator.update(np.array([1.0]), np.array([target]))
        recent_prediction, _ = adaptive.predict(np.array([1.0]))
        old_prediction, _ = cumulative.predict(np.array([1.0]))
        self.assertLess(abs(recent_prediction[0] - 1.0), abs(old_prediction[0] - 1.0))

    def test_adaptive_heads_use_observed_transition(self) -> None:
        episode = make_episode()
        config = ModelConfig(1, 6, 1, "unit", 0.1, "synthetic", "world", history_steps=3, horizon=3, hidden_dim=8)
        model = CoupledDynamics(config)
        model.fitted = True
        calibration = Calibration(model.model_id, 3, 1, 0.1, 100.0, tuple(f"cal-{index}" for index in range(9)))
        adaptive = AdaptiveJointPredictor(model, calibration, trust_gating=False)
        before = episode.history(2, 3)
        after = episode.history(3, 3)
        base = adaptive.predict(before, np.array([[0.2], [0.2]]))
        adaptive.update_transition(before, np.array([0.2]), after)
        changed = adaptive.predict(before, np.array([[0.2], [0.2]]))
        self.assertEqual(adaptive.updates, 1)
        self.assertEqual(adaptive.environment_head.updates, 1)
        self.assertGreater(float(np.max(changed.robot_extra_error)), 0.0)
        self.assertGreater(float(np.max(np.abs(changed.robot_mean - base.robot_mean))), 0.0)
        self.assertLess(float(np.linalg.norm(after.robot[-1] - changed.robot_mean[0])),
                        float(np.linalg.norm(after.robot[-1] - base.robot_mean[0])))
        self.assertTrue(adaptive.calibration_is_current)
        base_halfwidth = calibration.multiplier * base.robot_scale
        changed_halfwidth = calibration.multiplier * changed.robot_scale + changed.robot_extra_error
        self.assertTrue(np.all(changed.robot_mean - changed_halfwidth <= base.robot_mean - base_halfwidth + 1e-7))
        self.assertTrue(np.all(changed.robot_mean + changed_halfwidth >= base.robot_mean + base_halfwidth - 1e-7))
        with self.assertRaises(ValueError):
            adaptive.update_transition(before, np.array([0.2]), after)

    def test_outlier_invalidates_safe_labels_until_recalibration(self) -> None:
        episode = make_episode()
        config = ModelConfig(1, 6, 1, "unit", 0.1, "synthetic", "world", history_steps=3, horizon=1, hidden_dim=8)
        model = CoupledDynamics(config)
        model.fitted = True
        calibration = Calibration(model.model_id, 1, 1, 0.1, 0.01, tuple(f"cal-{index}" for index in range(9)))
        adaptive = AdaptiveJointPredictor(model, calibration)
        before = episode.history(2, 3)
        after = episode.history(3, 3)
        robot = np.array(after.robot)
        robot[-1] += 10
        outlier = replace(after, robot=robot)
        adaptive.update_transition(before, np.array([0.2]), outlier)
        self.assertFalse(adaptive.calibration_is_current)


if __name__ == "__main__":
    unittest.main()
