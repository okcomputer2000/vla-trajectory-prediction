"""Swept robot boxes against predicted observed surfaces, with explicit scope."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .field_data import FieldObservation, PROTOCOL
from .field_models import FieldForecast
from .field_simulation import ROBOT_BOXES


def surface_clearance(robot: np.ndarray, points: np.ndarray, velocities: np.ndarray) -> np.ndarray:
    relative = points - robot[:3]
    cosine, sine = np.cos(robot[6]), np.sin(robot[6])
    relative = relative @ np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
    distances = []
    for index, (center, half) in enumerate(ROBOT_BOXES):
        separation = np.abs(relative - center) - half
        signed = np.linalg.norm(np.maximum(separation, 0), axis=-1) + np.minimum(np.max(separation, axis=-1), 0)
        if index == 0:
            support_contact = (relative[:, 2] <= -0.17) & (np.abs(velocities[:, 2]) < .2)
            signed = np.where(support_contact, np.inf, signed)
        if index == 3:
            intended = (relative[:, 0] >= 0.365) & (relative[:, 2] > 0.30) & (relative[:, 2] < 0.59) & (np.abs(velocities[:, 2]) < 0.3)
            signed = np.where(intended, np.inf, signed)
        distances.append(signed)
    return np.min(distances, axis=0)


@dataclass(frozen=True)
class FieldBounds:
    model_id: str
    source: str
    radius_by_step: tuple[float, ...]
    calibration_groups: tuple[str, ...]
    quantile: float = 0.95
    score: str = "surface-displacement"

    def __post_init__(self) -> None:
        if (not self.model_id or not self.calibration_groups or not len(self.radius_by_step)
                or not np.isfinite(self.radius_by_step).all() or min(self.radius_by_step) < 0
                or not 0 < self.quantile < 1 or self.score not in ("surface-displacement", "clearance-overestimate")):
            raise ValueError("invalid empirical field error bounds")


def observed_frontier_fraction(observation: FieldObservation, robot: np.ndarray) -> float:
    """Sampled ray evidence for newly entered forward/top box faces, not volume proof."""
    rays = observation.coverage_points - observation.sensor_origin
    ranges = np.linalg.norm(rays, axis=-1)
    if not len(ranges):
        return 0.0
    directions = rays / np.maximum(ranges[:, None], 1e-6)
    samples = []
    cosine, sine = np.cos(robot[6]), np.sin(robot[6])
    rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
    for center, half in ROBOT_BOXES:
        for across in (-.8, 0, .8):
            for vertical in (-.8, 0, .8):
                samples.append(np.array(center) + [half[0], across * half[1], vertical * half[2]])
                samples.append(np.array(center) + [vertical * half[0], across * half[1], half[2]])
    samples = np.array(samples) @ rotation.T + robot[:3]
    initial = observation.robot[-1]
    initial_cosine, initial_sine = np.cos(initial[6]), np.sin(initial[6])
    initial_rotation = np.array([[initial_cosine, -initial_sine, 0], [initial_sine, initial_cosine, 0], [0, 0, 1]])
    initial_local = (samples - initial[:3]) @ initial_rotation
    already_occupied = np.zeros(len(samples), dtype=bool)
    for center, half in ROBOT_BOXES:
        already_occupied |= np.all(np.abs(initial_local - center) <= np.array(half) + .01, axis=1)
    samples = samples[~already_occupied]
    if not len(samples):
        return 1.0
    relative = samples - observation.sensor_origin
    distances = np.linalg.norm(relative, axis=-1)
    alignment = relative / np.maximum(distances[:, None], 1e-6) @ directions.T
    evidence = (alignment > np.cos(.12)) & (ranges[None] > distances[:, None] - .06)
    return float(evidence.any(axis=1).mean())


def check_surfaces(observation: FieldObservation, forecast: FieldForecast, *, bounds: FieldBounds | None = None,
                   surface_padding_m: float = 0.035, substeps: int = 8) -> dict:
    if forecast.model_id == "" or substeps < 1 or forecast.period_s <= 0:
        raise ValueError("invalid surface safety forecast")
    if bounds is not None and (bounds.model_id != forecast.model_id or bounds.source != observation.source
                               or len(bounds.radius_by_step) < len(forecast.robot)):
        raise ValueError("uncertainty bounds do not match the forecast")
    if observation.source != PROTOCOL:
        raise ValueError("incompatible field observation")
    if not observation.valid.any() or len(forecast.initial_velocity) != len(observation.queries):
        raise ValueError("no compatible observed surface geometry")
    points = observation.queries + forecast.initial_velocity * observation.query_age[:, None]
    robot = observation.robot[-1]
    velocity = forecast.initial_velocity
    records = []
    for step, (next_robot, next_points, next_velocity) in enumerate(zip(forecast.robot, forecast.points, forecast.velocities)):
        clearance = np.inf
        evidence_index, evidence_fraction = None, None
        for fraction in np.linspace(0, 1, substeps + 1):
            values = surface_clearance(robot * (1 - fraction) + next_robot * fraction,
                                       points * (1 - fraction) + next_points * fraction,
                                       velocity * (1 - fraction) + next_velocity * fraction)
            values = np.where(observation.valid, values, np.inf)
            nearest = int(values.argmin())
            if values[nearest] < clearance:
                clearance, evidence_index, evidence_fraction = float(values[nearest]), nearest, float(fraction)
        margin = surface_padding_m + observation.position_std_m
        uncertainty = bounds.radius_by_step[step] if bounds else np.inf
        coverage = observed_frontier_fraction(observation, next_robot)
        if not observation.ego_valid or observation.time - observation.latest_scan_at > 0.25:
            label, reason = "unknown", "localization or scan is unavailable/stale"
        elif clearance <= 0:
            label, reason = "unsafe", "predicted observed surface intersects robot swept geometry"
        elif clearance <= margin + uncertainty:
            label, reason = "unknown", "prediction error envelope reaches robot geometry"
        elif coverage < .9:
            label, reason = "unknown", "new swept frontier has insufficient sampled ray evidence"
        else:
            label, reason = "safe", "observed-surface clearance exceeds empirical error envelope"
        records.append(dict(step=step + 1, label=label, clearance_m=clearance, uncertainty_m=uncertainty,
                            observed_frontier_fraction=coverage, query_index=evidence_index, interval_fraction=evidence_fraction,
                            time_after_s=(step + 1) * forecast.period_s, reason=reason))
        robot, points, velocity = next_robot, next_points, next_velocity
    blocked = next((item["step"] for item in records if item["label"] != "safe"), None)
    unsafe = next((item["step"] for item in records if item["label"] == "unsafe"), None)
    return dict(steps=records, safe_prefix=blocked - 1 if blocked else len(records), first_blocked=blocked,
                first_unsafe=unsafe, scope="observed surfaces only; occluded/unobserved space is not certified free",
                certificate=False, controller_gating_implemented=False)
