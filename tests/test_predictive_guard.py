"""Small engineering checks, not VLA benchmark or learned-safety evidence."""

from dataclasses import replace
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from predictive_guard.calibration import Calibration, calibrate, calibrate_safety_margins
from predictive_guard.cli import main as cli_main
from predictive_guard.data import Episode, require_disjoint
from predictive_guard.models import CoupledDynamics, ModelConfig
from predictive_guard.online import OnlineAdapter
from predictive_guard.pipeline import PredictiveGuard
from predictive_guard.policy import OpenPIPolicy
from predictive_guard.training import evaluate, fit, load_model, save_model
from predictive_guard.types import ActionChunk, ActionSpec, GeometrySpec, PredictionTrace, RobotBody, SafetyLabel, StateHistory


SPEC = ActionSpec("test/cartesian-increments/m", 3, 0.1)
GEOMETRY = GeometrySpec((RobotBody("tool", (0, 1, 2), 0.05),), {"obstacle": 0.1}, "world", 0.02)


def history(*, obstacle_x: float = 1.5, robot_x: float = 0.0, obstacle_velocity: float = 0.0) -> StateHistory:
    objects = np.zeros((3, 1, 6))
    objects[:, 0, 0] = obstacle_x
    objects[:, 0, 3] = obstacle_velocity
    robot = np.zeros((3, 3))
    robot[:, 0] = robot_x
    return StateHistory(np.array([0.0, 0.1, 0.2]), robot, objects, np.zeros((2, 3)),
                        ("obstacle",), np.array([0.2]), np.array([True]), "synthetic", "world")


class AnalyticPredictor:
    """Exact linear oracle only for checking the analyzer, not a trained model."""

    model_id = "analytic-test-only"
    action_spec = SPEC

    def __init__(self) -> None:
        self.last_actions = None

    def predict(self, measured: StateHistory, actions: np.ndarray) -> PredictionTrace:
        self.last_actions = actions.copy()
        robot = measured.robot[-1] + np.cumsum(actions, axis=0)
        objects = np.repeat(measured.environment[-1][None], len(actions), axis=0)
        objects[:, :, :3] += np.arange(1, len(actions) + 1)[:, None, None] * SPEC.period_s * objects[:, :, 3:6]
        return PredictionTrace(robot, objects, np.full_like(robot, 0.01), np.full_like(objects, 0.01), self.model_id, SPEC.period_s)


def known_calibration(multiplier: float = 0.0) -> Calibration:
    return Calibration("analytic-test-only", 4, 1, 0.1, multiplier, tuple(f"heldout-{index}" for index in range(9)))


def chunk(*increments: float) -> ActionChunk:
    actions = np.zeros((len(increments), 3))
    actions[:, 0] = increments
    return ActionChunk(actions, SPEC, 0.2, "test-only")


def episode(seed: int, group: str, length: int = 12) -> Episode:
    generator = np.random.default_rng(seed)
    actions = generator.uniform(-1, 1, (length - 1, 3))
    robot = np.zeros((length, 3))
    objects = np.zeros((length, 1, 6))
    robot[0] = generator.uniform(-0.2, 0.2, 3)
    objects[0, 0, :3] = generator.uniform(0.5, 1.5, 3)
    objects[0, 0, 3:] = generator.uniform(-0.1, 0.1, 3)
    for index in range(length - 1):
        robot[index + 1] = robot[index] + 0.08 * actions[index] + 0.01 * objects[index, 0, :3]
        objects[index + 1, 0, :3] = objects[index, 0, :3] + 0.1 * objects[index, 0, 3:] + 0.01 * robot[index]
        objects[index + 1, 0, 3:] = 0.9 * objects[index, 0, 3:] + 0.03 * actions[index]
    return Episode(np.arange(length) * 0.1, robot, objects, actions, ("obstacle",), group, SPEC.identity, "synthetic", "world")


class SafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.predictor = AnalyticPredictor()
        self.guard = PredictiveGuard(self.predictor, known_calibration(), GEOMETRY, SPEC, max_state_age_s=5.0)

    def test_safe_prefix_and_first_risk(self) -> None:
        report = self.guard.inspect(chunk(0.2, 0.2, 1.5), history(), checked_at=0.2)
        self.assertEqual(report.safe_prefix_steps, 2)
        self.assertEqual(report.first_risk_step, 2)
        self.assertEqual(report.decisions[2].witness["object_id"], "obstacle")
        json.dumps(report.as_dict(), allow_nan=False)

    def test_collision_between_safe_endpoints(self) -> None:
        report = self.guard.inspect(chunk(2.0), history(obstacle_x=1.0), checked_at=0.2)
        self.assertEqual(report.decisions[0].label, SafetyLabel.RISK)

    def test_relative_motion_uses_same_time(self) -> None:
        report = self.guard.inspect(chunk(2.0), history(obstacle_x=1.0, obstacle_velocity=20.0), checked_at=0.2)
        self.assertEqual(report.decisions[0].label, SafetyLabel.SAFE)

    def test_uncertainty_is_unknown(self) -> None:
        guard = PredictiveGuard(self.predictor, known_calibration(50.0), GEOMETRY, SPEC, max_state_age_s=5)
        report = guard.inspect(chunk(0.2), history(obstacle_x=1.0), checked_at=0.2)
        self.assertEqual(report.decisions[0].label, SafetyLabel.UNKNOWN)
        self.assertEqual(report.safe_prefix_steps, 0)
        self.assertIsNone(report.first_risk_step)

    def test_only_unexecuted_controls_are_predicted_from_current_state(self) -> None:
        report = self.guard.inspect(chunk(100.0, 0.1, 0.1), history(robot_x=0.3), checked_at=0.2, already_executed_steps=1)
        np.testing.assert_allclose(self.predictor.last_actions[:, 0], [0.1, 0.1])
        np.testing.assert_allclose(report.trace.robot_mean[:, 0], [0.4, 0.5])
        self.assertEqual(report.safe_prefix_steps, 2)
        self.assertEqual(report.decisions[0].step_index, 1)

    def test_stale_invalid_and_wrong_action_semantics_fail_closed(self) -> None:
        variants = [history(), replace(history(), valid=np.array([False]))]
        for measured in variants:
            report = self.guard.inspect(chunk(0.1), measured, checked_at=10)
            self.assertEqual(report.decisions[0].label, SafetyLabel.UNKNOWN)
        wrong = replace(chunk(0.1), spec=ActionSpec("another/controller", 3, 0.1))
        self.assertEqual(self.guard.inspect(wrong, history(), checked_at=0.2).safe_prefix_steps, 0)
        stale_objects = replace(history(), observed_at=np.array([-10.0]))
        self.assertEqual(self.guard.inspect(chunk(0.1), stale_objects, checked_at=0.2).safe_prefix_steps, 0)

    def test_missing_calibration_geometry_or_deadline_is_unknown(self) -> None:
        for guard in (PredictiveGuard(self.predictor, None, GEOMETRY, SPEC),
                      PredictiveGuard(self.predictor, known_calibration(), replace(GEOMETRY, object_radii_m={}), SPEC),
                      PredictiveGuard(self.predictor, known_calibration(), GEOMETRY, SPEC, deadline_s=1e-12)):
            report = guard.inspect(chunk(0.1), history(), checked_at=0.2)
            self.assertEqual(report.decisions[0].label, SafetyLabel.UNKNOWN)

    def test_allowed_contact_without_other_constraints_is_not_vacuously_safe(self) -> None:
        geometry = replace(GEOMETRY, allowed_pairs=frozenset({("tool", "obstacle")}))
        guard = PredictiveGuard(self.predictor, known_calibration(), geometry, SPEC)
        self.assertEqual(guard.inspect(chunk(0.1), history(), checked_at=0.2).safe_prefix_steps, 0)

    def test_robot_limits_and_initial_overlap(self) -> None:
        geometry = replace(GEOMETRY, robot_lower=(-1, -1, -1), robot_upper=(0.15, 1, 1))
        guard = PredictiveGuard(self.predictor, known_calibration(), geometry, SPEC)
        report = guard.inspect(chunk(0.2), history(obstacle_x=5), checked_at=0.2)
        self.assertEqual(report.decisions[0].witness["constraint"], "robot_state_bounds")
        self.assertEqual(report.first_risk_step, 0)
        self.assertEqual(self.guard.inspect(chunk(-0.5), history(obstacle_x=0.1), checked_at=0.2).first_risk_step, 0)

    def test_model_version_change_requires_recalibration(self) -> None:
        self.predictor.model_id = "changed"
        self.assertEqual(self.guard.inspect(chunk(0.1), history(), checked_at=0.2).safe_prefix_steps, 0)
        with self.assertRaises(ValueError):
            self.guard.replace_bundle(self.predictor, known_calibration())

    def test_openpi_adapter_and_history_refresh_after_inference(self) -> None:
        class Client:
            def infer(self, observation: dict) -> dict:
                return {"actions": [[0.1, 0, 0]], "policy_timing": {"infer_ms": 1}}
        policy = OpenPIPolicy(Client(), SPEC)
        _, report = self.guard.propose_and_inspect(policy, {"prompt": "move"}, observation_time=0.1,
                                                 latest_history=lambda: history(robot_x=0.4), clock=lambda: 0.2)
        self.assertAlmostEqual(report.trace.robot_mean[0, 0], 0.5)

    def test_nonfinite_predictions_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PredictionTrace(np.full((1, 3), np.nan), np.zeros((1, 1, 6)), np.ones((1, 3)), np.ones((1, 1, 6)), "x", 0.1)

    def test_calibrated_margin_distinguishes_safe_unknown_and_nominal_risk(self) -> None:
        from predictive_guard.safety import constraint_signature
        calibration = replace(known_calibration(), scope="safety_margin", margin_error_m=0.05,
                              constraint_signatures=(constraint_signature(GEOMETRY),))
        guard = PredictiveGuard(self.predictor, calibration, GEOMETRY, SPEC, max_state_age_s=5)
        labels = [guard.inspect(chunk(distance), history(obstacle_x=0.4), checked_at=0.2).decisions[0].label
                  for distance in (0.15, 0.2, 0.3)]
        self.assertEqual(labels, [SafetyLabel.SAFE, SafetyLabel.UNKNOWN, SafetyLabel.RISK])


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(7)
        cls.config = ModelConfig(3, 6, 3, SPEC.identity, 0.1, "synthetic", "world", history_steps=3, horizon=3, hidden_dim=24)
        cls.training = [episode(index, f"train-{index}") for index in range(8)]
        cls.validation = [episode(100 + index, f"validation-{index}") for index in range(2)]
        cls.model = CoupledDynamics(cls.config)
        cls.losses = fit(cls.model, cls.training, epochs=25, batch_size=32, seed=7)

    def test_actual_training_reduces_multistep_error(self) -> None:
        self.assertLess(self.losses[-1], 0.5 * self.losses[0])
        self.assertTrue(np.isfinite(evaluate(self.model, self.validation)))
        self.assertTrue(all(parameter.grad is not None for parameter in self.model.system.parameters()))
        self.assertTrue(all(parameter.grad is not None for parameter in self.model.environment.parameters()))

    def test_coupled_influence_and_future_observations_not_inputs(self) -> None:
        measured = self.validation[0].history(2, 3)
        controls = np.zeros((3, 3))
        first = self.model.predict(measured, controls)
        changed_objects = np.array(measured.environment)
        changed_objects[:, :, 0] += 0.3
        changed = self.model.predict(replace(measured, environment=changed_objects), controls)
        self.assertGreater(float(np.max(np.abs(first.robot_mean - changed.robot_mean))), 1e-6)
        changed_robot = np.array(measured.robot) + 0.3
        changed = self.model.predict(replace(measured, robot=changed_robot), controls)
        self.assertGreater(float(np.max(np.abs(first.environment_mean - changed.environment_mean))), 1e-6)
        repeat = self.model.predict(measured, controls)
        np.testing.assert_array_equal(first.robot_mean, repeat.robot_mean)

    def test_data_checkpoint_roundtrip_and_training_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.validation[0].save(root / "episode.npz")
            restored = Episode.load(root / "episode.npz")
            np.testing.assert_array_equal(restored.robot, self.validation[0].robot)
            save_model(self.model, root / "model.pt")
            loaded = load_model(root / "model.pt")
            self.assertEqual(loaded.model_id, self.model.model_id)
            with torch.no_grad():
                next(loaded.parameters()).add_(0.01)
            self.assertNotEqual(loaded.model_id, self.model.model_id)

    def test_calibration_split_count_and_full_group_maximum(self) -> None:
        with self.assertRaises(ValueError):
            require_disjoint(self.training, [replace(self.validation[0], group="train-0")])
        with self.assertRaises(ValueError):
            calibrate(self.model, self.training)
        with self.assertRaises(ValueError):
            calibrate(self.model, self.validation, alpha=0.1)
        episodes = [episode(200 + index, f"calibration-{index}") for index in range(9)]
        calibration = calibrate(self.model, episodes)
        self.assertEqual(len(calibration.groups), 9)
        for measured in episodes:
            for end in range(2, len(measured.times) - 3):
                trace = self.model.predict(measured.history(end, 3), measured.actions[end:end + 3])
                residual = np.max(np.abs(measured.robot[end + 1:end + 4] - trace.robot_mean) / trace.robot_scale)
                self.assertLessEqual(float(residual), calibration.multiplier + 1e-8)

    def test_background_update_changes_both_models_and_recalibrates(self) -> None:
        calibration_episodes = [episode(300 + index, f"initial-cal-{index}") for index in range(9)]
        initial_calibration = calibrate(self.model, calibration_episodes)
        guard = PredictiveGuard(self.model, initial_calibration, GEOMETRY, SPEC, max_state_age_s=5)
        initial_id = self.model.model_id
        with OnlineAdapter(guard, self.model, initial_calibration, max_loss_ratio=100) as updater:
            future = updater.submit([episode(401, "online-train")],
                                    [episode(500 + index, f"online-cal-{index}") for index in range(9)],
                                    [episode(601, "online-validation")], epochs=1)
            result = future.result(timeout=30)
            self.assertTrue(result.accepted)
            self.assertNotEqual(updater.active_model.model_id, initial_id)
            self.assertEqual(updater.calibration.model_id, updater.active_model.model_id)
            self.assertEqual(self.model.model_id, initial_id)
            for before, after in ((self.model.system, updater.active_model.system), (self.model.environment, updater.active_model.environment)):
                self.assertTrue(any(not torch.equal(old, new) for old, new in zip(before.parameters(), after.parameters())))

    def test_rejected_update_keeps_serving_snapshot(self) -> None:
        initial_calibration = calibrate(self.model, [episode(700 + index, f"reject-initial-{index}") for index in range(9)])
        guard = PredictiveGuard(self.model, initial_calibration, GEOMETRY, SPEC, max_state_age_s=5)
        with OnlineAdapter(guard, self.model, initial_calibration) as updater:
            with patch("predictive_guard.online.evaluate", side_effect=[1.0, 2.0]):
                result = updater.submit([episode(801, "reject-train")],
                                        [episode(900 + index, f"reject-cal-{index}") for index in range(9)],
                                        [episode(1001, "reject-validation")], epochs=1).result(timeout=30)
            self.assertFalse(result.accepted)
            self.assertIs(updater.active_model, self.model)
            self.assertIs(updater.calibration, initial_calibration)

    def test_cli_calibrates_and_inspects_saved_recordings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_model(self.model, root / "model.pt")
            calibration_paths = []
            for index in range(9):
                path = root / f"cal-{index}.npz"
                episode(1100 + index, f"cli-cal-{index}", length=6).save(path)
                calibration_paths.append(str(path))
            episode(1201, "cli-test").save(root / "test.npz")
            (root / "actions.json").write_text(json.dumps([[0.0, 0.0, 0.0]] * 3))
            (root / "geometry.json").write_text(json.dumps({"robot_bodies": [{"name": "tool", "position_indices": [0, 1, 2], "radius_m": 0.05}],
                                                           "object_radii_m": {"obstacle": 0.1}, "frame": "world"}))
            arguments = ["predictive-guard", "calibrate", "--model", str(root / "model.pt"), "--episodes", *calibration_paths,
                         "--output", str(root / "calibration.json")]
            with patch("sys.argv", arguments), redirect_stdout(io.StringIO()):
                cli_main()
            arguments = ["predictive-guard", "inspect", "--model", str(root / "model.pt"), "--calibration", str(root / "calibration.json"),
                         "--episode", str(root / "test.npz"), "--at", "2", "--actions", str(root / "actions.json"),
                         "--geometry", str(root / "geometry.json"), "--output", str(root / "report.json")]
            with patch("sys.argv", arguments), redirect_stdout(io.StringIO()):
                cli_main()
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(len(report["steps"]), 3)
            self.assertEqual(report["prediction_model_id"], self.model.model_id)

    def test_rule_bound_margin_calibration_and_sensor_support(self) -> None:
        episodes = [episode(1300 + index, f"margin-cal-{index}", length=6) for index in range(9)]
        geometries = {record.group: GEOMETRY for record in episodes}
        calibration = calibrate_safety_margins(self.model, episodes, geometries)
        self.assertEqual(calibration.scope, "safety_margin")
        self.assertGreaterEqual(calibration.margin_error_m, 0)
        record = episodes[0]
        measured = record.history(2, 3)
        trace = self.model.predict(measured, record.actions[2:5])
        from predictive_guard.safety import check_steps
        with self.assertRaises(ValueError):
            check_steps(measured, trace, replace(GEOMETRY, minimum_clearance_m=0.2), calibration)
        invalid = [replace(record, valid=np.zeros_like(record.valid)) for record in episodes]
        with self.assertRaises(ValueError):
            calibrate_safety_margins(self.model, invalid, geometries)


if __name__ == "__main__":
    unittest.main()
