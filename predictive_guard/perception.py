"""Sensor-only local state estimation and observed ground-support mapping.

The compact scan-to-map frontend is for the translation-only mobile testbed,
not a replacement for a validated six-degree-of-freedom LIO implementation.
No simulator state, scene name or semantic map enters these classes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .radar import LidarConfig, PointCloud, RawLidarScan
from .types import PerceptionSnapshot


@dataclass(frozen=True)
class ImuSample:
    captured_at: float
    available_at: float
    specific_force: np.ndarray
    angular_velocity: np.ndarray

    def __post_init__(self) -> None:
        if not np.isfinite((self.captured_at, self.available_at)).all() or self.available_at < self.captured_at:
            raise ValueError("IMU delivery must be causal")
        for name in ("specific_force", "angular_velocity"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError("IMU measurements need three finite channels")
            value.setflags(write=False)
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class InertialNoise:
    """Explicit benchmark assumptions, not specifications of a chosen device."""

    acceleration_std: float = 0.08
    gyro_std: float = 0.002
    acceleration_bias_std: float = 0.06
    gyro_bias_std: float = 0.001
    bias_walk_std: float = 0.003
    latency_s: float = 0.005
    dropout_probability: float = 0.01

    def __post_init__(self) -> None:
        if not np.isfinite(tuple(vars(self).values())).all() or min(vars(self).values()) < 0 or self.dropout_probability >= 1:
            raise ValueError("invalid inertial noise assumptions")


class LidarInertialEstimator:
    """Causal inertial propagation and robust translational point-to-plane ICP."""

    def __init__(self, lidar: LidarConfig, *, initial_body_height_m: float = 0.22) -> None:
        self.lidar = lidar
        self.state = np.zeros(9)
        self.state[2] = initial_body_height_m
        self.covariance = np.diag([0.01 ** 2] * 3 + [0.04 ** 2] * 3 + [0.08 ** 2] * 3)
        self.rotation = np.eye(3)
        self.gyro_bias = np.zeros(3)
        self.acceleration = np.zeros(3)
        self.angular_velocity = np.zeros(3)
        self.time = 0.0
        self.last_scan_at = -10.0
        self.last_observable_scan_at = -10.0
        self.registration_rank = 0
        self.registration_rmse = 1.0
        self.map_points = np.empty((0, 3))
        self.latest: PointCloud | None = None
        self._poses = [(0.0, self.state[:3].copy(), self.rotation.copy())]
        self._initial_imu: list[np.ndarray] = []
        self._initial_gyro: list[np.ndarray] = []

    def consume_imu(self, sample: ImuSample, *, now: float, stationary_initialization: bool = False) -> None:
        if sample.available_at > now + 1e-8 or sample.captured_at <= self.time:
            raise ValueError("IMU is unavailable or not monotonically captured")
        interval = sample.captured_at - self.time
        if stationary_initialization:
            self._initial_imu.append(sample.specific_force)
            self._initial_gyro.append(sample.angular_velocity)
            self.state[6:9] = np.mean(self._initial_imu, axis=0) - np.array([0, 0, 9.81])
            self.gyro_bias = np.mean(self._initial_gyro, axis=0)
        angular_velocity = sample.angular_velocity - self.gyro_bias
        self.angular_velocity = angular_velocity.copy()
        self.rotation = self.rotation @ Rotation.from_rotvec(angular_velocity * interval).as_matrix()
        self.acceleration = self.rotation @ (sample.specific_force - self.state[6:9]) + np.array([0, 0, -9.81])
        self.state[:3] += self.state[3:6] * interval + self.acceleration * interval ** 2 / 2
        self.state[3:6] += self.acceleration * interval
        transition = np.eye(9)
        transition[:3, 3:6] = np.eye(3) * interval
        transition[:3, 6:9] = -self.rotation * interval ** 2 / 2
        transition[3:6, 6:9] = -self.rotation * interval
        process = np.zeros((9, 3))
        process[:3] = self.rotation * interval ** 2 / 2
        process[3:6] = self.rotation * interval
        self.covariance = transition @ self.covariance @ transition.T + process @ process.T * 0.3 ** 2
        self.covariance[6:9, 6:9] += np.eye(3) * 0.01 ** 2 * interval
        self.time = sample.captured_at
        self._poses.append((self.time, self.state[:3].copy(), self.rotation.copy()))
        self._poses = [pose for pose in self._poses if pose[0] >= self.time - 1.0]

    def _deskew(self, scan: RawLidarScan) -> tuple[np.ndarray, np.ndarray]:
        if len(scan.point_times) and (scan.point_times.min() < self._poses[0][0] - 1e-6 or scan.point_times.max() > self.time + 1e-6):
            raise ValueError("IMU pose history does not cover point timestamps")
        pose_times = np.array([pose[0] for pose in self._poses])
        positions = np.array([pose[1] for pose in self._poses])
        interpolated = np.column_stack([np.interp(scan.point_times, pose_times, positions[:, axis]) for axis in range(3)])
        indices = np.clip(np.searchsorted(pose_times, scan.point_times, side="right") - 1, 0, len(pose_times) - 1)
        rotations = np.array([self._poses[index][2] for index in indices]).reshape(-1, 3, 3)
        mount = Rotation.from_euler("y", self.lidar.mounting_pitch_deg, degrees=True).as_matrix() @ Rotation.from_euler("x", self.lidar.mounting_roll_deg, degrees=True).as_matrix()
        points_body = scan.points_sensor @ mount.T + np.array([self.lidar.mount_forward_m, 0, self.lidar.mount_height_m])
        return np.einsum("nij,nj->ni", rotations, points_body) + interpolated, interpolated

    def consume_scan(self, scan: RawLidarScan, *, now: float) -> PointCloud:
        if scan.available_at > now + 1e-8 or scan.capture_end <= self.last_scan_at:
            raise ValueError("scan is unavailable or older than the active map")
        points, _ = self._deskew(scan)
        static = (points[:, 2] < 0.08) | (points[:, 2] > 0.6)
        source = points[static][::2]
        correction = np.zeros(3)
        rank = 0
        if len(self.map_points) >= 30 and len(source) >= 30:
            tree = cKDTree(self.map_points)
            _, neighbors = tree.query(self.map_points, k=min(10, len(self.map_points)))
            patches = self.map_points[neighbors]
            centered = patches - patches.mean(axis=1, keepdims=True)
            _, eigenvectors = np.linalg.eigh(np.einsum("nki,nkj->nij", centered, centered))
            normals = eigenvectors[:, :, 0]
            for _ in range(8):
                distances, matches = tree.query(source + correction)
                selected = distances < 0.25
                if selected.sum() < 20:
                    break
                plane_normals = normals[matches[selected]]
                residual = np.einsum("ni,ni->n", plane_normals, source[selected] + correction - self.map_points[matches[selected]])
                robust = np.abs(residual) < 0.08
                plane_normals, residual = plane_normals[robust], residual[robust]
                if len(residual) < 20:
                    break
                information = plane_normals.T @ plane_normals
                eigenvalues = np.linalg.eigvalsh(information)
                rank = int(np.sum(eigenvalues > max(float(eigenvalues.max()) * 0.005, 1)))
                if rank < 3:
                    break
                update = np.linalg.solve(information + np.eye(3) * 1e-4, -plane_normals.T @ residual)
                correction += update
                self.registration_rmse = float(np.sqrt(np.mean(residual ** 2)))
                if np.linalg.norm(update) < 1e-4:
                    break
            if rank == 3 and np.linalg.norm(correction) < 0.35:
                observation = np.eye(9)[:3]
                noise = np.eye(3) * max(self.registration_rmse, 0.015) ** 2
                gain = np.linalg.solve(observation @ self.covariance @ observation.T + noise, observation @ self.covariance).T
                adjustment = gain @ correction
                self.state += adjustment
                identity = np.eye(9) - gain @ observation
                self.covariance = identity @ self.covariance @ identity.T + gain @ noise @ gain.T
                points += adjustment[:3]
                self._poses = [(stamp, position + adjustment[:3], rotation) for stamp, position, rotation in self._poses]
                self.last_observable_scan_at = scan.capture_end
            else:
                rank = 0
        if not len(self.map_points) or rank == 3:
            combined = np.vstack((self.map_points, points[static]))
            _, unique = np.unique(np.floor(combined / 0.08).astype(int), axis=0, return_index=True)
            self.map_points = combined[np.sort(unique)][-6000:]
        self.registration_rank = rank
        self.last_scan_at = scan.capture_end
        self.latest = PointCloud(points, scan.point_times, scan.intensity, scan.capture_start, scan.capture_end, scan.available_at)
        return self.latest

    def estimate(self, now: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        if now < self.time - 1e-8:
            raise ValueError("cannot estimate a past snapshot using later IMU data")
        delay = now - self.time
        state = self.state[:6].copy()
        state[:3] += state[3:6] * delay
        state[3:6] += self.acceleration * delay
        position_std = np.sqrt(np.maximum(np.diag(self.covariance)[:3], 0)) + 0.005 * now + delay * 0.2
        velocity_std = np.sqrt(np.maximum(np.diag(self.covariance)[3:6], 0)) + delay * 0.3
        valid = now - self.last_observable_scan_at < 0.35 and delay < 0.05 and max(position_std) < 0.2
        return state, position_std, velocity_std, bool(valid)

    def sectors(self, position: np.ndarray, now: float, count: int = 12) -> np.ndarray:
        ranges, support = np.full(count, self.lidar.range_at_90_percent_m), np.zeros(count)
        age = 1.0
        if self.latest is not None:
            relative = self.latest.points_world[self.latest.points_world[:, 2] > 0.08] - position
            bins = np.floor((np.arctan2(relative[:, 1], relative[:, 0]) + np.pi) / (2 * np.pi) * count).astype(int) % count
            distances = np.linalg.norm(relative[:, :2], axis=1)
            for index in range(count):
                selected = distances[bins == index]
                if len(selected):
                    ranges[index], support[index] = selected.min(), np.log1p(len(selected))
            age = min(now - self.latest.capture_end, 1.0)
        return np.r_[ranges, support, age]


class ObservedGroundMap:
    """Sparse elevation evidence inferred from returns, never from scene bounds."""

    def __init__(self, *, cell_size_m: float = 0.2, maximum_drop_m: float = 0.18, max_age_s: float = 1.0) -> None:
        self.cell_size = cell_size_m
        self.maximum_drop = maximum_drop_m
        self.max_age = max_age_s
        self.reference: float | None = None
        self.cells: dict[tuple[int, int], tuple[float, float, int, float]] = {}
        self.reference_std = 0.02

    def consume(self, cloud: PointCloud, estimated_robot_position: np.ndarray, *, position_std_m: float = 0.0) -> None:
        points = cloud.points_world
        if self.reference is None:
            nearby = points[np.linalg.norm(points[:, :2] - estimated_robot_position[:2], axis=1) < 1.0]
            nearby = nearby[nearby[:, 2] < estimated_robot_position[2] - 0.1]
            if len(nearby) < 10:
                return
            bins = np.round(nearby[:, 2] / 0.04).astype(int)
            values, counts = np.unique(bins, return_counts=True)
            selected = bins == values[np.argmax(counts)]
            self.reference = float(np.median(nearby[selected, 2]))
            self.reference_std = max(float(np.std(nearby[selected, 2])), 0.01) + position_std_m
        selected = points[:, 2] < self.reference + 0.1
        ground, timestamps = points[selected], cloud.point_times[selected]
        keys = np.floor(ground[:, :2] / self.cell_size).astype(int)
        for key in np.unique(keys, axis=0):
            matching = np.all(keys == key, axis=1)
            if matching.sum() < 2:
                continue
            heights = ground[matching, 2]
            if np.quantile(heights, 0.8) - np.quantile(heights, 0.2) > 0.12:
                continue
            height = float(np.median(heights))
            scatter = float(np.median(np.abs(heights - height))) * 1.4826
            self.cells[tuple(key)] = (height, float(timestamps[matching].max()), int(matching.sum()),
                                      max(scatter, 0.01) + position_std_m)
        self.cells = {key: value for key, value in self.cells.items() if cloud.capture_end - value[1] < 5}

    def snapshot(self, *, now: float, position_std: np.ndarray, velocity_std: np.ndarray, ego_valid: bool,
                 ego_observed_at: float) -> PerceptionSnapshot:
        keys = list(self.cells)
        values = np.array([self.cells[key] for key in keys]).reshape(-1, 4)
        return PerceptionSnapshot("local_start", ego_observed_at, ego_valid, position_std, velocity_std,
                                  (np.array(keys).reshape(-1, 2) + 0.5) * self.cell_size,
                                  values[:, 0], values[:, 1], values[:, 2], self.reference,
                                  self.cell_size, self.max_age, self.maximum_drop,
                                  ground_std_m=values[:, 3], reference_std_m=self.reference_std)
