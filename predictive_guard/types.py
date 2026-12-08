"""Time, state, action, and diagnostic contracts. Step indices are zero-based."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


def finite_array(value: Any, dimensions: int, name: str) -> np.ndarray:
    result = np.array(value, dtype=np.float64, copy=True)
    if result.ndim != dimensions or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite {dimensions}-dimensional array")
    result.setflags(write=False)
    return result


class SafetyLabel(str, Enum):
    SAFE = "safe"
    RISK = "risk"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class PerceptionSnapshot:
    """Causal local terrain evidence and estimated ego-state uncertainty."""

    frame: str
    observed_at: float
    ego_valid: bool
    position_std_m: np.ndarray
    velocity_std_mps: np.ndarray
    cell_xy: np.ndarray
    ground_z: np.ndarray
    cell_observed_at: np.ndarray
    point_support: np.ndarray
    reference_ground_z: float | None
    cell_size_m: float = 0.2
    max_age_s: float = 1.0
    maximum_drop_m: float = 0.18
    source: str = "lidar-inertial/observed-local-map/v2"
    ground_std_m: np.ndarray | None = None
    reference_std_m: float = 0.02

    def __post_init__(self) -> None:
        for name, dimensions in (("position_std_m", 1), ("velocity_std_mps", 1), ("cell_xy", 2),
                                 ("ground_z", 1), ("cell_observed_at", 1), ("point_support", 1)):
            object.__setattr__(self, name, finite_array(getattr(self, name), dimensions, name))
        count = len(self.ground_z)
        ground_std = finite_array(np.full(count, 0.02) if self.ground_std_m is None else self.ground_std_m, 1, "ground_std_m")
        if ground_std.shape != (count,) or np.any(ground_std < 0) or not np.isfinite(self.reference_std_m) or self.reference_std_m < 0:
            raise ValueError("invalid ground height uncertainty")
        object.__setattr__(self, "ground_std_m", ground_std)
        if self.position_std_m.shape != (3,) or self.velocity_std_mps.shape != (3,) or self.cell_xy.shape != (count, 2):
            raise ValueError("invalid ego uncertainty or terrain cell axes")
        if self.cell_observed_at.shape != (count,) or self.point_support.shape != (count,):
            raise ValueError("terrain evidence axes differ")
        if np.any(self.position_std_m < 0) or np.any(self.velocity_std_mps < 0) or np.any(self.point_support < 0):
            raise ValueError("uncertainty and support must be nonnegative")
        if not self.frame or not self.source or not np.isfinite(self.observed_at):
            raise ValueError("perception needs a frame, source and observation time")
        if np.any(self.cell_observed_at > self.observed_at + 1e-8):
            raise ValueError("terrain contains future observations")
        if not np.isfinite((self.cell_size_m, self.max_age_s, self.maximum_drop_m)).all() or min(self.cell_size_m, self.max_age_s, self.maximum_drop_m) <= 0:
            raise ValueError("terrain resolution, freshness and drop limit must be positive")
        if self.reference_ground_z is not None and not np.isfinite(self.reference_ground_z):
            raise ValueError("invalid observed ground reference")

    def as_dict(self) -> dict[str, Any]:
        return {name: value.tolist() if isinstance(value, np.ndarray) else value for name, value in vars(self).items()}


@dataclass(frozen=True)
class ActionSpec:
    """Explicit controller/normalization identity, never inferred from dimension."""

    identity: str
    dimension: int
    period_s: float

    def __post_init__(self) -> None:
        if not self.identity or self.dimension < 1:
            raise ValueError("action identity and a positive dimension are required")
        if not np.isfinite(self.period_s) or self.period_s <= 0:
            raise ValueError("action period must be finite and positive")


@dataclass(frozen=True)
class ActionChunk:
    actions: np.ndarray
    spec: ActionSpec
    observation_time: float
    policy_name: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        actions = finite_array(self.actions, 2, "actions")
        if actions.shape[1] != self.spec.dimension:
            raise ValueError("action dimension does not match its controller specification")
        if not np.isfinite(self.observation_time) or not self.policy_name:
            raise ValueError("policy name and finite observation time are required")
        object.__setattr__(self, "actions", actions)


@dataclass(frozen=True)
class StateHistory:
    """Aligned history; object channels begin with xyz and vxvyvz in one frame.

    History actions are controls actually applied between adjacent states.
    Source distinguishes simulator state from independently estimated tracks.
    """

    times: np.ndarray
    robot: np.ndarray
    environment: np.ndarray
    actions: np.ndarray
    object_ids: tuple[str, ...]
    observed_at: np.ndarray
    valid: np.ndarray
    source: str
    frame: str
    perception: PerceptionSnapshot | None = None

    def __post_init__(self) -> None:
        for name, dimensions in (("times", 1), ("robot", 2), ("environment", 3), ("actions", 2), ("observed_at", 1)):
            object.__setattr__(self, name, finite_array(getattr(self, name), dimensions, name))
        if not np.isin(np.asarray(self.valid), [0, 1]).all():
            raise ValueError("validity masks must contain only boolean values")
        valid = np.array(self.valid, dtype=bool, copy=True)
        valid.setflags(write=False)
        object.__setattr__(self, "valid", valid)
        length = len(self.times)
        if length < 1 or self.robot.shape[0] != length or self.environment.shape[0] != length:
            raise ValueError("state histories must have the same nonzero length")
        if self.actions.shape[0] != length - 1 or np.any(np.diff(self.times) <= 0):
            raise ValueError("history requires increasing times and one applied action per transition")
        count = self.environment.shape[1]
        if count < 1 or self.environment.shape[2] < 6:
            raise ValueError("at least one object with xyz and velocity channels is required")
        if len(self.object_ids) != count or len(set(self.object_ids)) != count:
            raise ValueError("object identities must be unique and match the object axis")
        if self.observed_at.shape != (count,) or self.valid.shape != (count,):
            raise ValueError("observation times and validity must match the object axis")
        if np.any(self.observed_at > self.times[-1] + 1e-8) or not self.source or not self.frame:
            raise ValueError("future observations and missing provenance/frame are invalid")
        if self.perception is not None and (self.perception.frame != self.frame or self.perception.observed_at > self.times[-1] + 1e-8):
            raise ValueError("perception must use the history frame and contain no future evidence")


@dataclass(frozen=True)
class RobotBody:
    name: str
    position_indices: tuple[int, int, int]
    radius_m: float


@dataclass(frozen=True)
class ForbiddenRegion:
    name: str
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    clearance_m: float = 0.2

    def __post_init__(self) -> None:
        lower, upper = finite_array(self.lower, 1, "region lower"), finite_array(self.upper, 1, "region upper")
        if not self.name or lower.shape != (3,) or upper.shape != (3,) or np.any(lower >= upper):
            raise ValueError("forbidden region needs a name and nonempty 3-D box")
        if not np.isfinite(self.clearance_m) or self.clearance_m < 0:
            raise ValueError("region clearance must be nonnegative")


@dataclass(frozen=True)
class GeometrySpec:
    """Enclosing spheres supplied by an upstream robot/object geometry adapter."""

    robot_bodies: tuple[RobotBody, ...]
    object_radii_m: dict[str, float]
    frame: str
    minimum_clearance_m: float = 0.02
    allowed_pairs: frozenset[tuple[str, str]] = frozenset()
    robot_lower: tuple[float, ...] | None = None
    robot_upper: tuple[float, ...] | None = None
    interpolation: str = "linear_centers"
    observation_error_m: float = 0.0
    forbidden_regions: tuple[ForbiddenRegion, ...] = ()
    require_perception: bool = False

    def __post_init__(self) -> None:
        if not self.robot_bodies or not self.frame:
            raise ValueError("collision bodies and frame are required")
        if self.interpolation != "linear_centers":
            raise ValueError("only explicitly linear center interpolation is implemented")
        if not np.isfinite(self.observation_error_m) or self.observation_error_m < 0:
            raise ValueError("observation position error must be finite and nonnegative")
        names = [body.name for body in self.robot_bodies]
        if len(set(names)) != len(names) or any(not name for name in names):
            raise ValueError("robot collision bodies need unique names")
        radii = [body.radius_m for body in self.robot_bodies] + list(self.object_radii_m.values())
        if any(not np.isfinite(radius) or radius < 0 for radius in radii):
            raise ValueError("sphere radii must be finite and nonnegative")
        if not np.isfinite(self.minimum_clearance_m) or self.minimum_clearance_m < 0:
            raise ValueError("clearance must be finite and nonnegative")
        for body in self.robot_bodies:
            if len(body.position_indices) != 3 or any(not isinstance(index, (int, np.integer)) for index in body.position_indices) or min(body.position_indices) < 0 or len(set(body.position_indices)) != 3:
                raise ValueError("body position indices must identify three distinct state channels")
        if (self.robot_lower is None) != (self.robot_upper is None):
            raise ValueError("both robot state bounds must be supplied together")
        if self.robot_lower is not None:
            lower = finite_array(self.robot_lower, 1, "robot_lower")
            upper = finite_array(self.robot_upper, 1, "robot_upper")
            if lower.shape != upper.shape or np.any(lower > upper):
                raise ValueError("robot state bounds are inconsistent")
        valid_pairs = {(name, object_id) for name in names for object_id in self.object_radii_m}
        if not self.allowed_pairs.issubset(valid_pairs):
            raise ValueError("allowed contact pairs reference unknown geometry")


@dataclass(frozen=True)
class PredictionTrace:
    robot_mean: np.ndarray
    environment_mean: np.ndarray
    robot_scale: np.ndarray
    environment_scale: np.ndarray
    model_id: str
    period_s: float
    robot_extra_error: np.ndarray | None = None
    environment_extra_error: np.ndarray | None = None
    adaptation_id: int = 0

    def __post_init__(self) -> None:
        for name, dimensions in (("robot_mean", 2), ("environment_mean", 3), ("robot_scale", 2), ("environment_scale", 3)):
            object.__setattr__(self, name, finite_array(getattr(self, name), dimensions, name))
        if self.robot_mean.shape != self.robot_scale.shape or self.environment_mean.shape != self.environment_scale.shape:
            raise ValueError("prediction scales must match state dimensions")
        if len(self.robot_mean) != len(self.environment_mean) or len(self.robot_mean) < 1:
            raise ValueError("prediction horizons must match and be nonempty")
        if np.any(self.robot_scale <= 0) or np.any(self.environment_scale <= 0):
            raise ValueError("prediction scales must be strictly positive")
        if not self.model_id or not np.isfinite(self.period_s) or self.period_s <= 0:
            raise ValueError("prediction version and positive sampling period are required")
        for name, shape in (("robot_extra_error", self.robot_mean.shape), ("environment_extra_error", self.environment_mean.shape)):
            value = getattr(self, name)
            if value is not None:
                value = finite_array(value, len(shape), name)
                if value.shape != shape or np.any(value < 0):
                    raise ValueError("additional prediction errors must be nonnegative and match the state shape")
                object.__setattr__(self, name, value)


@dataclass(frozen=True)
class StepDecision:
    step_index: int
    start_time: float
    end_time: float
    label: SafetyLabel
    reason: str
    witness: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GuardReport:
    decisions: tuple[StepDecision, ...]
    trace: PredictionTrace | None
    first_blocked_step: int | None
    first_risk_step: int | None
    safe_prefix_steps: int
    already_executed_steps: int
    checked_at: float
    elapsed_s: float
    scope: str = "configured sphere/linear-motion constraints and prediction region; no execution authorization"

    def as_dict(self) -> dict[str, Any]:
        return {
            "index_base": 0,
            "safe_prefix_steps": self.safe_prefix_steps,
            "already_executed_steps": self.already_executed_steps,
            "first_blocked_step": self.first_blocked_step,
            "first_risk_step": self.first_risk_step,
            "checked_at": self.checked_at,
            "elapsed_s": self.elapsed_s,
            "scope": self.scope,
            "prediction_model_id": self.trace.model_id if self.trace is not None else None,
            "adaptation_id": self.trace.adaptation_id if self.trace is not None else None,
            "steps": [
                {"step_index": decision.step_index, "start_time": decision.start_time,
                 "end_time": decision.end_time, "label": decision.label.value,
                 "reason": decision.reason, "witness": decision.witness}
                for decision in self.decisions
            ],
        }
