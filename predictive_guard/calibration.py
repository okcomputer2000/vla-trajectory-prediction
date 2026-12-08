"""Held-out group calibration of the entire autoregressive prediction horizon."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path

import numpy as np

from .data import Episode
from .models import CoupledDynamics
from .types import GeometrySpec, PredictionTrace


@dataclass(frozen=True)
class Calibration:
    model_id: str
    horizon: int
    object_count: int
    alpha: float
    multiplier: float
    groups: tuple[str, ...]
    scope: str = "full_trajectory"
    constraint_signatures: tuple[str, ...] = ()
    margin_error_m: float | None = None

    def __post_init__(self) -> None:
        if not self.model_id or self.horizon < 1 or self.object_count < 1:
            raise ValueError("calibration requires a model version, horizon and object count")
        if self.scope not in {"full_trajectory", "safety_margin"}:
            raise ValueError("unknown calibration scope")
        if self.scope == "safety_margin" and (not self.constraint_signatures or self.margin_error_m is None):
            raise ValueError("safety-margin calibration must bind rules and an error bound")
        if self.margin_error_m is not None and (not np.isfinite(self.margin_error_m) or self.margin_error_m < 0):
            raise ValueError("safety margin error must be finite and nonnegative")
        if not np.isfinite(self.alpha) or not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not np.isfinite(self.multiplier) or self.multiplier < 0:
            raise ValueError("calibration multiplier must be finite and nonnegative")
        if len(set(self.groups)) != len(self.groups) or math.ceil((len(self.groups) + 1) * (1 - self.alpha)) > len(self.groups):
            raise ValueError("too few independent calibration groups for the requested alpha")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        payload["groups"] = tuple(payload["groups"])
        payload["constraint_signatures"] = tuple(payload.get("constraint_signatures", ()))
        return cls(**payload)


def calibrate(model: CoupledDynamics, episodes: list[Episode], *, alpha: float = 0.1) -> Calibration:
    if not model.fitted or not episodes or not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("trained model, held-out episodes and alpha in (0, 1) are required")
    if {episode.group for episode in episodes} & (set(model.training_groups) | set(model.selection_groups)):
        raise ValueError("calibration groups were used for training or model selection")
    counts = {episode.environment.shape[1] for episode in episodes}
    if len(counts) != 1:
        raise ValueError("calibration currently requires a fixed object count")
    scores: dict[str, float] = {}
    config = model.config
    for episode in episodes:
        episode.validate_for(config)
        maximum = 0.0
        windows = 0
        for end in range(config.history_steps - 1, len(episode.times) - config.horizon):
            if not episode.valid[end].all() or (episode.perception is not None and not episode.perception[end].ego_valid):
                continue
            trace = model.predict(episode.history(end, config.history_steps), episode.actions[end:end + config.horizon])
            windows += 1
            truth = slice(end + 1, end + config.horizon + 1)
            robot_error = (np.abs(episode.truth_robot[truth] - trace.robot_mean) / trace.robot_scale)[..., :config.robot_prediction_dim]
            object_error = (np.abs(episode.truth_environment[truth] - trace.environment_mean) / trace.environment_scale)[..., :config.object_prediction_dim]
            maximum = max(maximum, float(np.max(robot_error)), float(np.max(object_error)))
        if windows == 0:
            raise ValueError("calibration episode has no valid sensor-supported windows")
        scores[episode.group] = max(scores.get(episode.group, 0.0), maximum)
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    if rank > len(scores):
        raise ValueError(f"need more independent groups: {len(scores)} cannot calibrate alpha={alpha}")
    multiplier = float(np.sort(list(scores.values()))[rank - 1])
    return Calibration(model.model_id, config.horizon, counts.pop(), alpha, multiplier, tuple(sorted(scores)))


def calibrate_safety_margins(model: CoupledDynamics, episodes: list[Episode], geometries: dict[str, GeometrySpec],
                             *, alpha: float = 0.1) -> Calibration:
    """Calibrate optimistic error of the minimum geometric margin in meters.

    All steps, windows and monitored constraints contribute to a group maximum.
    This calibrates the conjunction's robustness, not the entire state vector.
    """
    from .safety import check_steps, constraint_signature

    groups = tuple(sorted({episode.group for episode in episodes}))
    if not model.fitted or not groups or not 0 < alpha < 1:
        raise ValueError("trained model, independent episodes and valid alpha required")
    if set(groups) & (set(model.training_groups) | set(model.selection_groups)):
        raise ValueError("margin calibration groups were used for training or model selection")
    counts = {episode.environment.shape[1] for episode in episodes}
    if len(counts) != 1:
        raise ValueError("margin calibration requires a fixed object count")
    count = counts.pop()
    nominal = Calibration(model.model_id, model.config.horizon, count, alpha, 0.0, groups)
    scores, signatures = {}, set()
    for episode in episodes:
        episode.validate_for(model.config)
        if episode.group not in geometries or geometries[episode.group].robot_lower is not None:
            raise ValueError("every episode requires meter-valued geometric safety constraints")
        geometry = replace(geometries[episode.group], observation_error_m=0)
        signatures.add(constraint_signature(geometry))
        score, windows = 0.0, 0
        for end in range(model.config.history_steps - 1, len(episode.times) - model.config.horizon):
            if not episode.valid[end].all() or (episode.perception is not None and not episode.perception[end].ego_valid):
                continue
            measured = episode.history(end, model.config.history_steps)
            trace = model.predict(measured, episode.actions[end:end + model.config.horizon])
            truth_history = replace(measured, robot=episode.truth_robot[end + 1 - model.config.history_steps:end + 1],
                                    environment=episode.truth_environment[end + 1 - model.config.history_steps:end + 1])
            future = slice(end + 1, end + model.config.horizon + 1)
            truth = PredictionTrace(episode.truth_robot[future], episode.truth_environment[future], trace.robot_scale,
                                    trace.environment_scale, model.model_id, model.config.period_s)
            predicted_steps = check_steps(measured, trace, geometry, nominal)
            actual_steps = check_steps(truth_history, truth, geometry, nominal)
            for predicted, actual in zip(predicted_steps, actual_steps):
                if "nominal_clearance_m" not in predicted.witness or "nominal_clearance_m" not in actual.witness:
                    raise ValueError("margin calibration requires applicable geometric constraints")
                score = max(score, predicted.witness["nominal_clearance_m"] - actual.witness["nominal_clearance_m"])
            windows += 1
        if not windows:
            raise ValueError("calibration episode has no valid sensor-supported windows")
        scores[episode.group] = max(scores.get(episode.group, 0.0), score)
    rank = math.ceil((len(scores) + 1) * (1 - alpha))
    bound = float(np.sort(list(scores.values()))[rank - 1])
    return Calibration(model.model_id, model.config.horizon, count, alpha, 0.0, groups,
                       "safety_margin", tuple(sorted(signatures)), bound)
