"""Unitree L1 specification-inspired rolling LiDAR and point-only tracking.

Ray directions approximate the published scan rates, not proprietary mirror
firmware. Geometric raycasting is MuJoCo's; noise, reflectance and transport
settings are explicit simulation assumptions. No object state is a sensor API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class LidarConfig:
    minimum_range_m: float = 0.05
    range_at_90_percent_m: float = 30.0
    range_at_10_percent_m: float = 15.0
    rotation_hz: float = 11.0
    vertical_scan_hz: float = 180.0
    effective_points_per_second: int = 21600
    density_fraction: float = 1.0
    range_noise_std_m: float = 0.01
    dropout_probability: float = 0.02
    transport_delay_s: float = 0.015
    mounting_roll_deg: float = 180.0
    mount_height_m: float = 0.43
    mounting_pitch_deg: float = 0.0
    mount_forward_m: float = 0.0

    def __post_init__(self) -> None:
        values = tuple(vars(self).values())
        if not np.isfinite(values).all() or not 0 < self.density_fraction <= 1 or not 0 <= self.dropout_probability < 1:
            raise ValueError("invalid LiDAR density/dropout configuration")
        if min(self.minimum_range_m, self.rotation_hz, self.vertical_scan_hz, self.effective_points_per_second) <= 0:
            raise ValueError("LiDAR ranges and scan rates must be positive")
        if min(self.range_noise_std_m, self.transport_delay_s) < 0 or self.minimum_range_m >= self.range_at_10_percent_m:
            raise ValueError("invalid LiDAR noise, transport delay or range")


@dataclass(frozen=True)
class PointCloud:
    points_world: np.ndarray
    point_times: np.ndarray
    intensity: np.ndarray
    capture_start: float
    capture_end: float
    available_at: float

    def __post_init__(self) -> None:
        points = np.array(self.points_world, dtype=np.float64, copy=True)
        times = np.array(self.point_times, dtype=np.float64, copy=True)
        intensity = np.array(self.intensity, dtype=np.float64, copy=True)
        if points.ndim != 2 or points.shape[1] != 3 or times.shape != (len(points),) or intensity.shape != times.shape:
            raise ValueError("point cloud arrays have inconsistent axes")
        if not all(np.isfinite(value).all() for value in (points, times, intensity)):
            raise ValueError("point cloud must contain finite measurements")
        if not np.isfinite((self.capture_start, self.capture_end, self.available_at)).all() or not self.capture_start <= self.capture_end <= self.available_at:
            raise ValueError("cloud timestamps must be synchronized and causal")
        if len(times) and (times.min() < self.capture_start - 1e-6 or times.max() > self.capture_end + 1e-6):
            raise ValueError("per-point timestamps lie outside their scan")
        for name, value in (("points_world", points), ("point_times", times), ("intensity", intensity)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class RawLidarScan:
    """Sensor-frame returns; no simulator pose or object identities are exposed."""

    points_sensor: np.ndarray
    point_times: np.ndarray
    intensity: np.ndarray
    capture_start: float
    capture_end: float
    available_at: float

    def __post_init__(self) -> None:
        checked = PointCloud(self.points_sensor, self.point_times, self.intensity,
                             self.capture_start, self.capture_end, self.available_at)
        object.__setattr__(self, "points_sensor", checked.points_world)
        object.__setattr__(self, "point_times", checked.point_times)
        object.__setattr__(self, "intensity", checked.intensity)


def cloud_from_unitree(points_xyz: np.ndarray, intensity: np.ndarray, relative_times: np.ndarray, *, stamp: float,
                       sensor_positions: np.ndarray, sensor_rotations: np.ndarray, received_at: float) -> PointCloud:
    """Deskew SDK x/y/z/intensity/time fields using synchronized per-point poses.

    The caller supplies calibrated LiDAR-to-world poses, including the mount
    transform. Unitree's IMU translation is not silently treated as identical
    to the LiDAR origin. This adapter does not open a hardware connection.
    """
    points = np.asarray(points_xyz, dtype=np.float64)
    relative = np.asarray(relative_times, dtype=np.float64)
    positions, rotations = np.asarray(sensor_positions), np.asarray(sensor_rotations)
    if points.ndim != 2 or points.shape[1] != 3 or relative.shape != (len(points),):
        raise ValueError("invalid SDK point arrays")
    if positions.shape != points.shape or rotations.shape != (len(points), 3, 3) or np.any(relative < 0):
        raise ValueError("one calibrated pose and nonnegative time are required per point")
    if not np.isfinite(positions).all() or not np.isfinite(rotations).all():
        raise ValueError("invalid sensor poses")
    if not np.allclose(rotations @ np.swapaxes(rotations, -1, -2), np.eye(3), atol=1e-5) or not np.allclose(np.linalg.det(rotations), 1, atol=1e-5):
        raise ValueError("sensor rotations must be proper rotations")
    times = stamp + relative
    end = float(times.max()) if len(times) else stamp
    world = np.einsum("nij,nj->ni", rotations, points) + positions
    return PointCloud(world, times, intensity, stamp, end, received_at)


class RollingLidar:
    """First-return rays with rolling scan, self exclusion and delayed delivery."""

    def __init__(self, config: LidarConfig | None = None, *, seed: int = 0,
                 labels_only_callback: Callable[[float, int, np.ndarray], None] | None = None) -> None:
        self.config = config or LidarConfig()
        self.random = np.random.default_rng(seed)
        self._next_ray = 0.0
        self._start = 0.0
        self._points: list[np.ndarray] = []
        self._times: list[float] = []
        self._intensities: list[float] = []
        self._pending: list[RawLidarScan] = []
        self.latest: RawLidarScan | None = None
        self.emitted_rays = 0
        self._labels_only_callback = labels_only_callback

    def advance(self, model: object, data: object, robot_body: int) -> list[RawLidarScan]:
        import mujoco

        config = self.config
        spacing = 1 / (config.effective_points_per_second * config.density_fraction)
        origin = np.array(data.xpos[robot_body]) + data.xmat[robot_body].reshape(3, 3) @ np.array([config.mount_forward_m, 0, config.mount_height_m])
        roll = np.deg2rad(config.mounting_roll_deg)
        pitch = np.deg2rad(config.mounting_pitch_deg)
        rotation = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]]) @ np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
        geometry_id = np.empty(1, dtype=np.int32)
        while self._next_ray <= data.time + 1e-9:
            point_time = self._next_ray
            azimuth = 2 * np.pi * config.rotation_hz * point_time
            elevation = np.pi / 4 * (1 + np.sin(2 * np.pi * config.vertical_scan_hz * point_time))
            sensor_direction = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
            direction = data.xmat[robot_body].reshape(3, 3) @ rotation @ sensor_direction
            distance = mujoco.mj_ray(model, data, origin, direction, None, 1, robot_body, geometry_id)
            self.emitted_rays += 1
            if distance >= config.minimum_range_m and geometry_id[0] >= 0:
                reflectivity = float(np.clip(np.mean(model.geom_rgba[geometry_id[0], :3]), 0.1, 0.9))
                maximum = np.interp(reflectivity, [0.1, 0.9], [config.range_at_10_percent_m, config.range_at_90_percent_m])
                if distance <= maximum and self.random.random() >= config.dropout_probability:
                    noisy = max(config.minimum_range_m, distance + self.random.normal(0, config.range_noise_std_m))
                    self._points.append(noisy * sensor_direction)
                    self._times.append(point_time)
                    self._intensities.append(reflectivity / (1 + distance * distance))
                    if self._labels_only_callback is not None:
                        self._labels_only_callback(point_time, int(geometry_id[0]), origin + distance * direction)
            self._next_ray += spacing
            if self._next_ray - self._start >= 1 / config.rotation_hz:
                end = self._next_ray
                cloud = RawLidarScan(np.array(self._points).reshape(-1, 3), np.array(self._times), np.array(self._intensities),
                                    self._start, end, end + config.transport_delay_s)
                self._pending.append(cloud)
                self._points, self._times, self._intensities = [], [], []
                self._start = end
        delivered = []
        while self._pending and self._pending[0].available_at <= data.time + 1e-9:
            self.latest = self._pending.pop(0)
            delivered.append(self.latest)
        return delivered

class PointCloudTracker:
    """Known-size single-object sphere fit and causal constant-velocity filter.

    This restricted detector is for the initial one-vehicle simulation; it
    never receives MuJoCo object IDs, positions or velocities. Radius/height
    are object-class priors, not oracle center measurements.
    """

    def __init__(self, radius_m: float = 0.24) -> None:
        self.radius = radius_m
        self.state: np.ndarray | None = None
        self.covariance = np.eye(4)
        self.time = 0.0
        self.measurement_time = -100.0
        self.acceleration = np.zeros(2)
        self.points = 0

    def consume(self, cloud: PointCloud, sensor_position: np.ndarray, *, position_std_m: float = 0.0) -> None:
        from scipy.spatial import cKDTree

        mask = (cloud.points_world[:, 2] > 0.08) & (cloud.points_world[:, 2] < 0.5)
        points, times = cloud.points_world[mask], cloud.point_times[mask]
        if len(points) < 6:
            return
        tree = cKDTree(points[:, :2])
        remaining = set(range(len(points)))
        clusters = []
        while remaining:
            frontier, component = [remaining.pop()], []
            while frontier:
                index = frontier.pop()
                component.append(index)
                neighbors = set(tree.query_ball_point(points[index, :2], 0.18)) & remaining
                remaining.difference_update(neighbors)
                frontier.extend(neighbors)
            if len(component) >= 6:
                clusters.append(component)
        if not clusters:
            return
        candidates = []
        for chosen in clusters:
            selected = points[chosen]
            mean = selected[:, :2].mean(axis=0)
            away = mean - sensor_position[:2]
            guess = mean + self.radius * away / max(np.linalg.norm(away), 1e-6)
            def residual(center: np.ndarray) -> np.ndarray:
                return np.linalg.norm(selected - np.r_[center, self.radius], axis=1) - self.radius
            fitted = least_squares(residual, guess, loss="soft_l1", f_scale=0.02, max_nfev=20)
            error = float(np.sqrt(np.mean(residual(fitted.x) ** 2)))
            if fitted.success and error < 0.035 and np.linalg.norm(fitted.x - mean) < self.radius * 2:
                candidates.append((len(chosen) / (1 + error * 100), chosen, fitted.x))
        if not candidates:
            return
        _, chosen, center = max(candidates, key=lambda candidate: candidate[0])
        points, times = points[chosen], times[chosen]
        timestamp = float(times.mean())
        if timestamp <= self.measurement_time:
            return
        self.points = len(points)
        if self.state is None:
            self.state = np.r_[center, [0.0, 0.0]]
            self.covariance = np.diag([0.02, 0.02, 1, 1])
            self.time = timestamp
        else:
            interval = timestamp - self.time
            transition = np.eye(4)
            transition[:2, 2:] = np.eye(2) * interval
            process = np.vstack((np.eye(2) * interval ** 2 / 2, np.eye(2) * interval))
            predicted = transition @ self.state
            covariance = transition @ self.covariance @ transition.T + 4 * process @ process.T
            observation = np.eye(4)[:2]
            noise = np.eye(2) * (0.025 ** 2 + position_std_m ** 2)
            innovation = center - observation @ predicted
            if np.linalg.norm(innovation) > 0.8:
                return
            gain = np.linalg.solve(observation @ covariance @ observation.T + noise, observation @ covariance).T
            updated = predicted + gain @ innovation
            if interval > 0:
                self.acceleration = 0.7 * self.acceleration + 0.3 * (updated[2:] - self.state[2:]) / interval
            self.state, self.time = updated, timestamp
            self.covariance = (np.eye(4) - gain @ observation) @ covariance
        self.measurement_time = timestamp

    def observe(self, now: float) -> tuple[np.ndarray, bool, float]:
        features = np.zeros(12)
        age = now - self.measurement_time
        if self.state is None:
            return features, False, now
        features[:2] = self.state[:2] + self.state[2:] * (now - self.time)
        features[2] = self.radius
        features[3:5] = self.state[2:]
        features[6:8] = np.clip(self.acceleration, -8, 8)
        features[9] = float(np.exp(-max(age, 0)))
        features[10], features[11] = min(age, 10), np.log1p(self.points)
        return features, age < 0.3, self.measurement_time
