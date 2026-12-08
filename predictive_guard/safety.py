"""Stepwise quantitative monitoring of configured collision/state constraints."""

from __future__ import annotations

import numpy as np
from dataclasses import asdict, replace
import hashlib
import json

from .calibration import Calibration
from .types import GeometrySpec, PredictionTrace, SafetyLabel, StateHistory, StepDecision


def constraint_signature(geometry: GeometrySpec) -> str:
    """Bind rule types/geometry sizes while permitting calibrated position variation."""
    schema = {"bodies": [asdict(body) for body in geometry.robot_bodies], "radii": geometry.object_radii_m,
              "clearance": geometry.minimum_clearance_m, "allowed_pairs": sorted(geometry.allowed_pairs),
              "lower": geometry.robot_lower, "upper": geometry.robot_upper, "frame": geometry.frame,
              "require_perception": geometry.require_perception,
              "regions": [{"name": region.name, "clearance": region.clearance_m,
                           "size": np.round(np.asarray(region.upper) - region.lower, 8).tolist()} for region in geometry.forbidden_regions]}
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


def segment_clearance(start: np.ndarray, end: np.ndarray, required_distance: float) -> float:
    """Relative robot/object segment at the same normalized time in one step."""
    displacement = end - start
    denominator = float(displacement @ displacement)
    fraction = 0.0 if denominator == 0 else float(np.clip(-(start @ displacement) / denominator, 0.0, 1.0))
    return float(np.linalg.norm(start + fraction * displacement) - required_distance)


def segment_box_distance(start: np.ndarray, end: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    displacement = end - start
    breaks = [0.0, 1.0]
    for axis in range(3):
        if abs(displacement[axis]) > 1e-12:
            breaks.extend(float(value) for value in ((lower[axis] - start[axis]) / displacement[axis],
                                                     (upper[axis] - start[axis]) / displacement[axis]) if 0 < value < 1)
    breaks = sorted(set(breaks))
    minimum = np.inf
    for left, right in zip(breaks[:-1], breaks[1:]):
        middle = start + (left + right) / 2 * displacement
        outside = (middle < lower) | (middle > upper)
        boundary = np.where(middle < lower, lower, upper)
        constant = (start - boundary)[outside]
        slope = displacement[outside]
        denominator = float(slope @ slope)
        fraction = left if denominator == 0 else float(np.clip(-(constant @ slope) / denominator, left, right))
        point = start + fraction * displacement
        distance = np.linalg.norm(np.maximum(np.maximum(lower - point, point - upper), 0))
        minimum = min(minimum, float(distance))
    return float(minimum)


def check_observed_support(history: StateHistory, trace: PredictionTrace, geometry: GeometrySpec,
                           calibration: Calibration, decisions: tuple[StepDecision, ...]) -> tuple[StepDecision, ...]:
    """Check swept footprints against measured elevation, preserving unseen cells."""
    snapshot = history.perception
    if snapshot is None:
        return decisions
    size = snapshot.cell_size_m
    keys = np.floor(snapshot.cell_xy / size).astype(int)
    lookup = {tuple(key): index for index, key in enumerate(keys)}
    checked = []
    previous = history.robot[-1]
    for offset, decision in enumerate(decisions):
        following = trace.robot_mean[offset]
        issue = None
        for body in geometry.robot_bodies:
            indices = list(body.position_indices)
            start, end = previous[indices][:2], following[indices][:2]
            future_error = calibration.multiplier * trace.robot_scale[offset, indices]
            if trace.robot_extra_error is not None:
                future_error = future_error + trace.robot_extra_error[offset, indices]
            error = float(np.linalg.norm(3 * snapshot.position_std_m[:2]) + np.linalg.norm(future_error[:2]))
            nominal_radius = body.radius_m + geometry.minimum_clearance_m
            radius = nominal_radius + error
            lower = np.floor((np.minimum(start, end) - radius) / size).astype(int)
            upper = np.floor((np.maximum(start, end) + radius) / size).astype(int)
            if np.prod(upper - lower + 1) > 20000:
                if issue is None:
                    issue = (SafetyLabel.UNKNOWN, "predicted footprint uncertainty exceeds the local observation map",
                             {"constraint": "observed_ground_support", "source": snapshot.source})
                continue
            displacement = end - start
            denominator = float(displacement @ displacement)
            for horizontal in range(lower[0], upper[0] + 1):
                for vertical in range(lower[1], upper[1] + 1):
                    key = (horizontal, vertical)
                    center = (np.array(key) + 0.5) * size
                    fraction = 0 if denominator == 0 else np.clip((center - start) @ displacement / denominator, 0, 1)
                    distance = float(np.linalg.norm(center - start - fraction * displacement))
                    if distance > radius + size / np.sqrt(2):
                        continue
                    cell = lookup.get(key)
                    missing = cell is None or snapshot.reference_ground_z is None
                    stale = not missing and decision.end_time - snapshot.cell_observed_at[cell] > snapshot.max_age_s
                    if missing or stale:
                        if issue is None:
                            issue = (SafetyLabel.UNKNOWN, "swept footprint includes unobserved or stale ground",
                                     {"constraint": "observed_ground_support", "cell_xy": center.tolist(), "source": snapshot.source})
                        continue
                    drop = snapshot.reference_ground_z - snapshot.ground_z[cell]
                    height_error = 3 * (snapshot.ground_std_m[cell] + snapshot.reference_std_m)
                    if drop + height_error > snapshot.maximum_drop_m and snapshot.point_support[cell] >= 2:
                        confirmed_drop = drop - height_error > snapshot.maximum_drop_m
                        label = SafetyLabel.RISK if confirmed_drop and distance <= nominal_radius + size / np.sqrt(2) else SafetyLabel.UNKNOWN
                        witness = {"constraint": "observed_ground_drop", "cell_xy": center.tolist(),
                                   "measured_drop_m": float(drop), "observed_at": float(snapshot.cell_observed_at[cell]),
                                   "height_uncertainty_m": float(height_error),
                                   "position_std_m": snapshot.position_std_m.tolist(), "source": snapshot.source}
                        if issue is None or label == SafetyLabel.RISK:
                            issue = (label, "observed ground drop intersects the predicted swept footprint", witness)
        if issue is not None and decision.label != SafetyLabel.RISK:
            decision = replace(decision, label=issue[0], reason=issue[1], witness=issue[2])
        if calibration.scope != "full_trajectory" and decision.label == SafetyLabel.SAFE:
            decision = replace(decision, label=SafetyLabel.UNKNOWN,
                               reason="geometric margin calibration does not bound the future ground-support footprint",
                               witness={"constraint": "observed_ground_support", "source": snapshot.source})
        checked.append(decision)
        previous = following
    return tuple(checked)


def check_steps(history: StateHistory, trace: PredictionTrace, geometry: GeometrySpec, calibration: Calibration,
                *, first_step: int = 0) -> tuple[StepDecision, ...]:
    if trace.model_id != calibration.model_id or len(trace.robot_mean) > calibration.horizon:
        raise ValueError("prediction is not covered by this calibration")
    if calibration.scope == "safety_margin" and constraint_signature(geometry) not in calibration.constraint_signatures:
        raise ValueError("geometric rules differ from margin calibration")
    if trace.environment_mean.shape[1:] != history.environment.shape[1:] or trace.robot_mean.shape[1:] != history.robot.shape[1:]:
        raise ValueError("prediction and current snapshot dimensions differ")
    if history.frame != geometry.frame or len(history.object_ids) != calibration.object_count:
        raise ValueError("geometry/calibration does not match the current environment")
    if any(object_id not in geometry.object_radii_m for object_id in history.object_ids):
        raise ValueError("missing enclosing geometry for an observed object")
    if any(max(body.position_indices) >= history.robot.shape[1] for body in geometry.robot_bodies):
        raise ValueError("robot body position channels are unavailable")
    if geometry.robot_lower is not None and len(geometry.robot_lower) != history.robot.shape[1]:
        raise ValueError("robot bounds must cover every state dimension")
    robot_previous, objects_previous = history.robot[-1], history.environment[-1]
    robot_error_previous = np.zeros_like(robot_previous)
    object_error_previous = np.zeros_like(objects_previous)
    decisions = []
    for offset, (robot_next, objects_next) in enumerate(zip(trace.robot_mean, trace.environment_mean)):
        robot_error = calibration.multiplier * trace.robot_scale[offset]
        object_error = calibration.multiplier * trace.environment_scale[offset]
        if trace.robot_extra_error is not None:
            robot_error = robot_error + trace.robot_extra_error[offset]
        if trace.environment_extra_error is not None:
            object_error = object_error + trace.environment_extra_error[offset]
        constraints: list[tuple[float, float, dict]] = []
        for body in geometry.robot_bodies:
            indices = list(body.position_indices)
            for region in geometry.forbidden_regions:
                nominal = segment_box_distance(robot_previous[indices], robot_next[indices], np.asarray(region.lower), np.asarray(region.upper)) - body.radius_m - region.clearance_m
                error = max(float(np.linalg.norm(robot_error_previous[indices])), float(np.linalg.norm(robot_error[indices]))) + geometry.observation_error_m
                if calibration.scope == "safety_margin":
                    extra_before = np.zeros(3) if offset == 0 or trace.robot_extra_error is None else trace.robot_extra_error[offset - 1, indices]
                    extra_after = np.zeros(3) if trace.robot_extra_error is None else trace.robot_extra_error[offset, indices]
                    error = calibration.margin_error_m + max(float(np.linalg.norm(extra_before)), float(np.linalg.norm(extra_after)))
                constraints.append((nominal, nominal - error, {"constraint": "forbidden_region", "region": region.name,
                                                               "robot_body": body.name, "nominal_clearance_m": nominal,
                                                               "lower_clearance_m": nominal - error}))
            for object_index, object_id in enumerate(history.object_ids):
                if (body.name, object_id) in geometry.allowed_pairs:
                    continue
                required = body.radius_m + geometry.object_radii_m[object_id] + geometry.minimum_clearance_m
                nominal = segment_clearance(robot_previous[indices] - objects_previous[object_index, :3],
                                            robot_next[indices] - objects_next[object_index, :3], required)
                margin = max(float(np.linalg.norm(robot_error_previous[indices]) + np.linalg.norm(object_error_previous[object_index, :3])),
                             float(np.linalg.norm(robot_error[indices]) + np.linalg.norm(object_error[object_index, :3]))) + 2 * geometry.observation_error_m
                if calibration.scope == "safety_margin":
                    extra_before_robot = np.zeros(3) if offset == 0 or trace.robot_extra_error is None else trace.robot_extra_error[offset - 1, indices]
                    extra_after_robot = np.zeros(3) if trace.robot_extra_error is None else trace.robot_extra_error[offset, indices]
                    extra_before_object = np.zeros(3) if offset == 0 or trace.environment_extra_error is None else trace.environment_extra_error[offset - 1, object_index, :3]
                    extra_after_object = np.zeros(3) if trace.environment_extra_error is None else trace.environment_extra_error[offset, object_index, :3]
                    margin = calibration.margin_error_m + max(float(np.linalg.norm(extra_before_robot) + np.linalg.norm(extra_before_object)),
                                                              float(np.linalg.norm(extra_after_robot) + np.linalg.norm(extra_after_object)))
                constraints.append((nominal, nominal - margin,
                                    {"constraint": "separation", "robot_body": body.name, "object_id": object_id,
                                     "nominal_clearance_m": nominal, "lower_clearance_m": nominal - margin}))
        if geometry.robot_lower is not None:
            if calibration.scope == "safety_margin":
                raise ValueError("meter-valued safety-margin calibration cannot monitor arbitrary-unit state bounds")
            lower, upper = np.asarray(geometry.robot_lower), np.asarray(geometry.robot_upper)
            nominal = float(min(np.min(robot_previous - lower), np.min(upper - robot_previous),
                                np.min(robot_next - lower), np.min(upper - robot_next)))
            robust = float(min(np.min(robot_previous - robot_error_previous - lower), np.min(upper - robot_previous - robot_error_previous),
                               np.min(robot_next - robot_error - lower), np.min(upper - robot_next - robot_error)))
            constraints.append((nominal, robust, {"constraint": "robot_state_bounds", "nominal_margin": nominal, "lower_margin": robust}))
        if not constraints:
            label, reason, witness = SafetyLabel.UNKNOWN, "no applicable safety constraints", {}
        else:
            risky = [constraint for constraint in constraints if constraint[0] <= 0]
            uncertain = [constraint for constraint in constraints if constraint[1] <= 0]
            if risky:
                label, reason = SafetyLabel.RISK, "nominal predicted trajectory violates a configured constraint"
                witness = min(risky, key=lambda item: item[0])[2]
            elif uncertain:
                label, reason = SafetyLabel.UNKNOWN, "prediction region intersects a constraint boundary"
                witness = min(uncertain, key=lambda item: item[1])[2]
            else:
                label, reason = SafetyLabel.SAFE, "prediction region satisfies all configured constraints"
                witness = min(constraints, key=lambda item: item[1])[2]
        start_time = float(history.times[-1] + offset * trace.period_s)
        decisions.append(StepDecision(first_step + offset, start_time, start_time + trace.period_s, label, reason, witness))
        robot_previous, objects_previous = robot_next, objects_next
        robot_error_previous, object_error_previous = robot_error, object_error
    return tuple(decisions)
