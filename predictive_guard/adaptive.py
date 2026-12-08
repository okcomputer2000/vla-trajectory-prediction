"""Per-transition RLS adaptation with preservation of a base prediction region."""

from __future__ import annotations

import threading
from dataclasses import replace

import numpy as np
import torch

from .calibration import Calibration
from .models import CoupledDynamics
from .types import ActionSpec, PredictionTrace, StateHistory


class RecursiveAffine:
    """Vector-output regularized RLS with exponential forgetting."""

    def __init__(self, input_dim: int, output_dim: int, *, forgetting: float = 0.98,
                 prior_precision: float = 1.0, observation_variance: float = 1e-3) -> None:
        values = (forgetting, prior_precision, observation_variance)
        if not np.isfinite(values).all() or min(input_dim, output_dim) < 1 or not 0 < forgetting <= 1 or min(prior_precision, observation_variance) <= 0:
            raise ValueError("invalid recursive-regression configuration")
        self.input_dim, self.output_dim = input_dim, output_dim
        self.forgetting, self.observation_variance = forgetting, observation_variance
        self.theta = np.zeros((output_dim, input_dim))
        self.covariance = np.eye(input_dim) / prior_precision
        self.updates = 0

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, float]:
        features = np.asarray(features, dtype=np.float64)
        if features.shape != (self.input_dim,) or not np.isfinite(features).all():
            raise ValueError("invalid recursive-regression features")
        variance = self.observation_variance * (1 + float(features @ self.covariance @ features))
        return self.theta @ features, max(variance, self.observation_variance)

    def update(self, features: np.ndarray, target: np.ndarray) -> None:
        features, target = np.asarray(features, dtype=np.float64), np.asarray(target, dtype=np.float64)
        if target.shape != (self.output_dim,) or not np.isfinite(target).all():
            raise ValueError("invalid recursive-regression target")
        prediction, _ = self.predict(features)
        covariance_features = self.covariance @ features
        gain = covariance_features / (self.forgetting + float(features @ covariance_features))
        theta = self.theta + np.outer(target - prediction, gain)
        covariance = (self.covariance - np.outer(gain, covariance_features)) / self.forgetting
        covariance = (covariance + covariance.T) * 0.5
        if not np.isfinite(theta).all() or not np.isfinite(covariance).all():
            raise ValueError("recursive update became numerically unstable")
        self.theta, self.covariance = theta, covariance
        self.updates += 1


class AdaptiveJointPredictor:
    """Update two affine residual heads from each aligned, executed step.

    For any adapted center, the reported halfwidth adds its displacement from
    the calibrated base center. This encloses the original prediction region.
    Posterior spread is an extra heuristic margin. Observed calibration
    violations invalidate safe labels until fresh calibration is installed.
    """

    def __init__(self, base: CoupledDynamics, calibration: Calibration, *, forgetting: float = 0.98,
                 prior_precision: float = 1.0, observation_variance: float = 1e-3,
                 max_normalized_correction: float = 2.0, uncertainty_multiplier: float = 2.0,
                 max_sensor_age_s: float = 0.3, trust_gating: bool = True) -> None:
        if not base.fitted or base.model_id != calibration.model_id:
            raise ValueError("online heads need a trained and matching calibrated base")
        if not np.isfinite((max_normalized_correction, uncertainty_multiplier)).all() or max_normalized_correction <= 0 or uncertainty_multiplier < 0:
            raise ValueError("invalid adaptation clipping or uncertainty configuration")
        self.base, self.calibration = base, calibration
        self._base_id = base.model_id
        config = base.config
        self.system_head = RecursiveAffine(1 + config.robot_dim + config.object_dim + config.action_dim, config.robot_dim,
                                          forgetting=forgetting, prior_precision=prior_precision, observation_variance=observation_variance)
        self.environment_head = RecursiveAffine(1 + 2 * config.robot_dim + config.object_dim + config.action_dim, config.object_dim,
                                               forgetting=forgetting, prior_precision=prior_precision, observation_variance=observation_variance)
        self.max_correction, self.uncertainty_multiplier = max_normalized_correction, uncertainty_multiplier
        if not np.isfinite(max_sensor_age_s) or max_sensor_age_s <= 0:
            raise ValueError("sensor age budget must be finite and positive")
        self.max_sensor_age_s = max_sensor_age_s
        self.trust_gating = trust_gating
        self.system_trust = 0.0 if trust_gating else 1.0
        self.environment_trust = 0.0 if trust_gating else 1.0
        self._running_errors: dict[str, tuple[float, float]] = {}
        self._robot_mask = base.robot_prediction_mask.cpu().numpy().copy()
        self._object_mask = base.object_prediction_mask.cpu().numpy().copy()
        self._robot_center, self._robot_unit = base.robot_center.detach().cpu().numpy().copy(), base.robot_unit.detach().cpu().numpy().copy()
        self._object_center, self._object_unit = base.object_center.detach().cpu().numpy().copy(), base.object_unit.detach().cpu().numpy().copy()
        self._action_center, self._action_unit = base.action_center.detach().cpu().numpy().copy(), base.action_unit.detach().cpu().numpy().copy()
        self._lock = threading.RLock()
        self._last_update_time = -np.inf
        self._calibration_current = True

    @property
    def model_id(self) -> str:
        return self.base.model_id

    @property
    def action_spec(self) -> ActionSpec:
        return self.base.action_spec

    @property
    def updates(self) -> int:
        return self.system_head.updates

    @property
    def calibration_is_current(self) -> bool:
        return self._calibration_current

    def invalidate_calibration(self) -> None:
        with self._lock:
            self._calibration_current = False

    def _update_trust(self, name: str, target: np.ndarray, correction: np.ndarray, dimensions: int | None) -> float:
        base_error = float(np.mean(target[..., :dimensions] ** 2))
        corrected_error = float(np.mean((target - correction)[..., :dimensions] ** 2))
        previous = self._running_errors.get(name, (base_error, corrected_error))
        running = (0.95 * previous[0] + 0.05 * base_error, 0.95 * previous[1] + 0.05 * corrected_error)
        self._running_errors[name] = running
        if not self.trust_gating:
            return 1.0
        if self.updates < 4:
            return 0.0
        return float(np.clip(1 - running[1] / max(running[0], 1e-10), 0, 1))

    def _features(self, robot: np.ndarray, objects: np.ndarray, action: np.ndarray,
                  next_robot: np.ndarray | None = None) -> tuple[np.ndarray, list[np.ndarray]]:
        system = np.concatenate(([1.0], robot, objects.mean(axis=0), action))
        environment = [] if next_robot is None else [np.concatenate(([1.0], robot, next_robot, object_state, action)) for object_state in objects]
        return system, environment

    def update_transition(self, before: StateHistory, executed_action: np.ndarray, after: StateHistory) -> None:
        """Measure at t+dt, then update; reject stale or duplicate transitions."""
        if self.model_id != self._base_id:
            raise ValueError("base network changed; recreate heads with fresh calibration")
        if before.object_ids != after.object_ids or (before.source, before.frame) != (after.source, after.frame):
            raise ValueError("transition object identities or provenance changed")
        if not np.isclose(after.times[-1] - before.times[-1], self.action_spec.period_s, rtol=1e-4, atol=1e-6):
            raise ValueError("measured next state is not one control period later")
        if after.robot.shape[1:] != before.robot.shape[1:] or after.environment.shape[1:] != before.environment.shape[1:]:
            raise ValueError("measured transition state dimensions changed")
        for measured in (before, after):
            if not measured.valid.all() or np.any(measured.times[-1] - measured.observed_at > self.max_sensor_age_s):
                raise ValueError("online learning needs fresh valid measured states")
        action = np.asarray(executed_action, dtype=np.float64)
        if len(after.times) > 1 and np.isclose(after.times[-2], before.times[-1], atol=1e-6):
            if not np.allclose(after.actions[-1], action) or not np.allclose(after.robot[-2], before.robot[-1]) or not np.allclose(after.environment[-2], before.environment[-1]):
                raise ValueError("recorded applied action or previous state disagrees with the supplied transition")
        prediction = self.base.predict(before, action[None, :])
        robot_residual = (after.robot[-1] - prediction.robot_mean[0]) / self._robot_unit * self._robot_mask
        object_residual = (after.environment[-1] - prediction.environment_mean[0]) / self._object_unit * self._object_mask
        robot = (before.robot[-1] - self._robot_center) / self._robot_unit
        objects = (before.environment[-1] - self._object_center) / self._object_unit
        control = (action - self._action_center) / self._action_unit
        next_robot = (prediction.robot_mean[0] - self._robot_center) / self._robot_unit
        with self._lock:
            if before.times[-1] < self._last_update_time - 1e-6:
                raise ValueError("duplicate or out-of-order measured transition")
            system_features, _ = self._features(robot, objects, control)
            correction, _ = self.system_head.predict(system_features)
            clipped = np.clip(correction, -self.max_correction, self.max_correction)
            deployed_clipped = clipped * self.system_trust
            corrected_next_robot = next_robot + deployed_clipped
            _, object_features = self._features(robot, objects, control, corrected_next_robot)
            def fixed_system_correction(robot_state: torch.Tensor, object_state: torch.Tensor, control_state: torch.Tensor,
                                        predicted_robot: torch.Tensor) -> torch.Tensor:
                return predicted_robot + torch.tensor(deployed_clipped, device=predicted_robot.device, dtype=predicted_robot.dtype)[None]
            conditional = self.base.predict(before, action[None, :], system_correction=fixed_system_correction)
            conditional_object_residual = (after.environment[-1] - conditional.environment_mean[0]) / self._object_unit * self._object_mask
            object_corrections = np.array([np.clip(self.environment_head.predict(features)[0], -self.max_correction, self.max_correction)
                                           for features in object_features])
            self.system_trust = self._update_trust("system", robot_residual, clipped, self.base.config.robot_prediction_dim)
            self.environment_trust = self._update_trust("environment", conditional_object_residual, object_corrections, self.base.config.object_prediction_dim)
            self.system_head.update(system_features, robot_residual)
            for features, residual in zip(object_features, conditional_object_residual):
                self.environment_head.update(features, residual)
            self._last_update_time = float(after.times[-1])
            score = max(float(np.max(np.abs(robot_residual * self._robot_unit) / prediction.robot_scale[0])),
                        float(np.max(np.abs(object_residual * self._object_unit) / prediction.environment_scale[0])))
            if self.calibration.scope != "safety_margin" and score > self.calibration.multiplier + 1e-8:
                self._calibration_current = False

    def predict(self, history: StateHistory, actions: np.ndarray) -> PredictionTrace:
        if self.model_id != self._base_id:
            raise ValueError("base network changed; adaptive heads must be reset")
        with self._lock:
            anchor = self.base.predict(history, actions)
            if self.updates == 0 or max(self.system_trust, self.environment_trust) <= 1e-4:
                return replace(anchor, adaptation_id=self.updates)
            robot_spreads, object_spreads = [], []
            def correct_system(robot: torch.Tensor, objects: torch.Tensor, action: torch.Tensor,
                               next_robot: torch.Tensor) -> torch.Tensor:
                features, _ = self._features(robot[0].cpu().numpy(), objects[0].cpu().numpy(), action[0].cpu().numpy())
                residual, variance = self.system_head.predict(features)
                robot_spreads.append(np.sqrt(variance) * self._robot_unit * self.system_trust)
                correction = np.clip(residual, -self.max_correction, self.max_correction) * self.system_trust
                return next_robot + torch.tensor(correction, device=next_robot.device, dtype=next_robot.dtype)[None]
            def correct_environment(robot: torch.Tensor, objects: torch.Tensor, action: torch.Tensor,
                                    next_robot: torch.Tensor, next_objects: torch.Tensor) -> torch.Tensor:
                _, features = self._features(robot[0].cpu().numpy(), objects[0].cpu().numpy(), action[0].cpu().numpy(), next_robot[0].cpu().numpy())
                residuals, spreads = [], []
                for feature in features:
                    residual, variance = self.environment_head.predict(feature)
                    residuals.append(np.clip(residual, -self.max_correction, self.max_correction) * self.environment_trust)
                    spreads.append(np.sqrt(variance) * self._object_unit * self.environment_trust)
                object_spreads.append(np.array(spreads))
                return next_objects + torch.tensor(np.array(residuals), device=next_objects.device, dtype=next_objects.dtype)[None]
            adapted = self.base.predict(history, actions, system_correction=correct_system, environment_correction=correct_environment)
            robot_extra = np.abs(adapted.robot_mean - anchor.robot_mean) + self.uncertainty_multiplier * np.array(robot_spreads)
            object_extra = np.abs(adapted.environment_mean - anchor.environment_mean) + self.uncertainty_multiplier * np.array(object_spreads)
            return PredictionTrace(adapted.robot_mean, adapted.environment_mean, anchor.robot_scale, anchor.environment_scale,
                                   anchor.model_id, anchor.period_s, robot_extra, object_extra, self.updates)
