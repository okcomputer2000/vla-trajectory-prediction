"""Causal surface-field observations, separate from offline material labels."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.utils.data import Dataset

from .radar import PointCloud


PROTOCOL = "lidar-surface-field/push-drop-v4"
ROBOT_CHANNELS = ("x", "y", "z", "vx", "vy", "vz", "yaw", "yaw_rate")


@dataclass(frozen=True)
class FieldObservation:
    time: float
    robot: np.ndarray
    past_actions: np.ndarray
    queries: np.ndarray
    query_age: np.ndarray
    neighborhoods: np.ndarray
    valid: np.ndarray
    coverage_points: np.ndarray
    sensor_origin: np.ndarray
    ego_valid: bool
    position_std_m: float
    latest_scan_at: float
    source: str = PROTOCOL

    def __post_init__(self) -> None:
        for name in ("robot", "past_actions", "queries", "query_age", "neighborhoods", "valid", "coverage_points", "sensor_origin"):
            value = np.array(getattr(self, name), copy=True)
            if not np.isfinite(value).all():
                raise ValueError("field observations must be finite")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        count = len(self.queries)
        if self.robot.ndim != 2 or self.robot.shape[1] != 8 or self.queries.shape != (count, 3):
            raise ValueError("invalid robot or query axes")
        if self.query_age.shape != (count,) or self.valid.shape != (count,) or np.any(self.query_age < 0):
            raise ValueError("invalid query timing or mask")
        if self.neighborhoods.ndim != 4 or self.neighborhoods.shape[:2] != (len(self.robot), count) or self.neighborhoods.shape[-1] != 5:
            raise ValueError("neighborhoods require history/query/neighbor/features axes")
        if self.past_actions.shape != (len(self.robot) - 1, 2) or self.sensor_origin.shape != (3,):
            raise ValueError("invalid executed controls or sensor origin")
        if self.coverage_points.ndim != 2 or self.coverage_points.shape[1] != 3:
            raise ValueError("coverage points need xyz")
        if not np.isfinite((self.time, self.position_std_m, self.latest_scan_at)).all() or self.latest_scan_at > self.time + 1e-7 or self.position_std_m < 0:
            raise ValueError("invalid field observation provenance")

    def tensors(self, device: str | torch.device = "cpu") -> tuple[torch.Tensor, ...]:
        return tuple(torch.tensor(np.array(value), dtype=torch.float32, device=device).unsqueeze(0)
                     for value in (self.robot, self.past_actions, self.queries, self.query_age, self.neighborhoods, self.valid))


def select_queries(cloud: PointCloud, *, count: int, reference_time: float,
                   lower: tuple[float, float, float] = (-0.5, -1.7, 0.04),
                   upper: tuple[float, float, float] = (3.2, 1.7, 2.8)) -> tuple[np.ndarray, np.ndarray]:
    """Geometry-only voxel sampling. No future motion or material labels."""
    points = cloud.points_world
    inside = np.all((points >= lower) & (points <= upper), axis=1)
    indices = np.flatnonzero(inside & (cloud.point_times <= reference_time))
    if len(indices):
        _, unique = np.unique(np.floor(points[indices] / 0.045).astype(int), axis=0, return_index=True)
        indices = indices[np.sort(unique)]
        if len(indices) > count:
            indices = indices[np.linspace(0, len(indices) - 1, count, dtype=int)]
    valid = np.arange(count) < len(indices)
    return np.pad(indices, (0, max(count - len(indices), 0)), mode="constant")[:count], valid


def neighborhood_features(clouds: list[PointCloud], queries: np.ndarray, *, now: float,
                          neighbors: int = 8, radius_m: float = 1.2) -> np.ndarray:
    """Shared local temporal neighborhoods, without object association or IDs."""
    features = np.zeros((len(clouds), len(queries), neighbors, 5), dtype=np.float32)
    for history_index, cloud in enumerate(clouds):
        if cloud.available_at > now + 1e-7 or np.any(cloud.point_times > now + 1e-7):
            raise ValueError("future LiDAR data cannot enter a field observation")
        if not len(cloud.point_times):
            continue
        distances, indices = cKDTree(cloud.points_world).query(queries, k=min(neighbors, len(cloud.point_times)))
        if indices.ndim == 1:
            indices, distances = indices[:, None], distances[:, None]
        width = indices.shape[1]
        relative = cloud.points_world[indices] - queries[:, None]
        valid = distances <= radius_m
        features[history_index, :, :width, :3] = np.where(valid[..., None], relative, 0)
        features[history_index, :, :width, 3] = np.where(valid, now - cloud.point_times[indices], 0)
        features[history_index, :, :width, 4] = valid
    return features


@dataclass
class FieldEpisode:
    observations: dict[str, np.ndarray]
    actions: np.ndarray
    truth_robot: np.ndarray
    truth_points: np.ndarray
    truth_velocities: np.ndarray
    truth_initial_velocity: np.ndarray
    material_labels: np.ndarray
    contact_times: np.ndarray
    group: str
    metadata: dict

    def observation(self, index: int) -> FieldObservation:
        observed = self.observations
        return FieldObservation(float(observed["times"][index]), observed["robot"][index], observed["past_actions"][index],
                                observed["queries"][index], observed["query_age"][index], observed["neighborhoods"][index],
                                observed["valid"][index], observed["coverage_points"][index][observed["coverage_valid"][index]],
                                observed["sensor_origin"][index], bool(observed["ego_valid"][index]),
                                float(observed["position_std_m"][index]), float(observed["latest_scan_at"][index]),
                                self.metadata.get("protocol", "lidar-surface-field/push-drop-v1"))

    def save(self, path: str | Path) -> None:
        payload = {"observed_" + name: value for name, value in self.observations.items()}
        np.savez_compressed(path, **payload, actions=self.actions, truth_robot=self.truth_robot,
                            truth_points=self.truth_points, truth_velocities=self.truth_velocities,
                            truth_initial_velocity=self.truth_initial_velocity, material_labels=self.material_labels,
                            contact_times=self.contact_times, group=np.array(self.group),
                            metadata=np.array(json.dumps(self.metadata)))

    @classmethod
    def load(cls, path: str | Path) -> "FieldEpisode":
        with np.load(path, allow_pickle=False) as archive:
            observed = {name.removeprefix("observed_"): archive[name] for name in archive.files if name.startswith("observed_")}
            labels = {name: archive[name] for name in ("actions", "truth_robot", "truth_points", "truth_velocities",
                                                      "truth_initial_velocity", "material_labels", "contact_times")}
            return cls(observed, **labels, group=str(archive["group"].item()), metadata=json.loads(str(archive["metadata"].item())))


class FieldWindows(Dataset):
    def __init__(self, episodes: list[FieldEpisode]) -> None:
        self.episodes = episodes
        self.indices = [(episode_index, index) for episode_index, episode in enumerate(episodes)
                        for index in range(len(episode.actions)) if episode.observations["ego_valid"][index]
                        and episode.observations["valid"][index].sum() >= 16]
        if not self.indices:
            raise ValueError("no sensor-supported training windows")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        episode_index, frame = self.indices[index]
        episode = self.episodes[episode_index]
        observed = episode.observations
        inputs = tuple(observed[name][frame] for name in ("robot", "past_actions", "queries", "query_age", "neighborhoods", "valid"))
        targets = (episode.actions[frame], episode.truth_robot[frame], episode.truth_points[frame],
                   episode.truth_velocities[frame], episode.truth_initial_velocity[frame],
                   observed["supervision_mask"][frame])
        return tuple(torch.tensor(np.array(value), dtype=torch.float32) for value in inputs + targets)
