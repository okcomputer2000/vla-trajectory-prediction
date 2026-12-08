"""Pickle-free episodes and causal windows. Split by independent rollout group."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .models import ModelConfig
from .types import PerceptionSnapshot, StateHistory, finite_array


@dataclass(frozen=True)
class Episode:
    times: np.ndarray
    robot: np.ndarray
    environment: np.ndarray
    actions: np.ndarray
    object_ids: tuple[str, ...]
    group: str
    action_identity: str
    source: str
    frame: str
    truth_robot: np.ndarray | None = None
    truth_environment: np.ndarray | None = None
    observed_at: np.ndarray | None = None
    valid: np.ndarray | None = None
    perception: tuple[PerceptionSnapshot, ...] | None = None

    def __post_init__(self) -> None:
        for name, dimensions in (("times", 1), ("robot", 2), ("environment", 3), ("actions", 2)):
            object.__setattr__(self, name, finite_array(getattr(self, name), dimensions, name))
        if len(self.times) < 2 or not self.group or not self.action_identity:
            raise ValueError("episode needs at least two states and explicit group/action identities")
        StateHistory(self.times, self.robot, self.environment, self.actions, self.object_ids,
                     np.full(len(self.object_ids), self.times[-1]), np.ones(len(self.object_ids), dtype=bool), self.source, self.frame)
        for name, measured in (("truth_robot", self.robot), ("truth_environment", self.environment)):
            value = getattr(self, name)
            value = measured if value is None else finite_array(value, measured.ndim, name)
            if value.shape != measured.shape:
                raise ValueError("truth and observation state axes must match")
            object.__setattr__(self, name, value)
        shape = self.environment.shape[:2]
        observed_at = np.broadcast_to(self.times[:, None], shape).copy() if self.observed_at is None else finite_array(self.observed_at, 2, "observed_at")
        valid = np.ones(shape, dtype=bool) if self.valid is None else np.array(self.valid, dtype=bool)
        if observed_at.shape != shape or valid.shape != shape or np.any(observed_at > self.times[:, None] + 1e-8):
            raise ValueError("invalid observation timestamps or validity axes")
        object.__setattr__(self, "observed_at", observed_at)
        object.__setattr__(self, "valid", valid)
        if self.perception is not None:
            if len(self.perception) != len(self.times):
                raise ValueError("one perception snapshot is required per observation")
            for timestamp, snapshot in zip(self.times, self.perception):
                if snapshot.frame != self.frame or snapshot.observed_at > timestamp + 1e-8:
                    raise ValueError("perception frame or timestamps differ from the episode")

    def validate_for(self, config: ModelConfig) -> None:
        if (self.robot.shape[1], self.environment.shape[2], self.actions.shape[1]) != (config.robot_dim, config.object_dim, config.action_dim):
            raise ValueError("episode dimensions do not match model configuration")
        if (self.source, self.frame, self.action_identity) != (config.source, config.frame, config.action_identity):
            raise ValueError("episode provenance/action semantics differ from model configuration")
        if not np.allclose(np.diff(self.times), config.period_s, rtol=1e-4, atol=1e-6):
            raise ValueError("episode period differs from the model period")
        if len(self.times) < config.history_steps + config.horizon:
            raise ValueError("episode too short for the configured history and prediction horizon")

    def history(self, end: int, length: int) -> StateHistory:
        if not 0 <= end < len(self.times) or length < 1 or end + 1 < length:
            raise ValueError("invalid history slice")
        start = end + 1 - length
        return StateHistory(self.times[start:end + 1], self.robot[start:end + 1],
                            self.environment[start:end + 1], self.actions[start:end], self.object_ids,
                            self.observed_at[end], self.valid[end], self.source, self.frame,
                            self.perception[end] if self.perception is not None else None)

    def save(self, path: str | Path) -> None:
        metadata = {name: getattr(self, name) for name in ("object_ids", "group", "action_identity", "source", "frame")}
        extra = {} if self.perception is None else {"perception_json": np.array(json.dumps([snapshot.as_dict() for snapshot in self.perception]))}
        np.savez_compressed(path, times=self.times, robot=self.robot, environment=self.environment,
                            actions=self.actions, metadata=np.array(json.dumps(metadata)), truth_robot=self.truth_robot,
                            truth_environment=self.truth_environment, observed_at=self.observed_at, valid=self.valid, **extra)

    @classmethod
    def load(cls, path: str | Path) -> "Episode":
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            metadata["object_ids"] = tuple(metadata["object_ids"])
            extra = {name: archive[name] for name in ("truth_robot", "truth_environment", "observed_at", "valid") if name in archive}
            if "perception_json" in archive:
                extra["perception"] = tuple(PerceptionSnapshot(**snapshot) for snapshot in json.loads(str(archive["perception_json"].item())))
            return cls(**{name: archive[name] for name in ("times", "robot", "environment", "actions")}, **metadata, **extra)


def require_disjoint(*splits: list[Episode]) -> None:
    groups: set[str] = set()
    for split in splits:
        current = {episode.group for episode in split}
        if current & groups:
            raise ValueError("training/calibration/validation groups overlap")
        groups.update(current)


class TrajectoryWindows(Dataset):
    def __init__(self, episodes: list[Episode], config: ModelConfig) -> None:
        if not episodes:
            raise ValueError("at least one episode is required")
        self.episodes, self.config = episodes, config
        self.indices: list[tuple[int, int]] = []
        for episode_index, episode in enumerate(episodes):
            episode.validate_for(config)
            self.indices.extend((episode_index, end) for end in range(config.history_steps - 1, len(episode.times) - config.horizon)
                                if episode.valid[end].all() and (episode.perception is None or episode.perception[end].ego_valid))
        if not self.indices:
            raise ValueError("no causal training windows with valid current tracks")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        episode_index, end = self.indices[index]
        episode = self.episodes[episode_index]
        start = end + 1 - self.config.history_steps
        stop = end + 1 + self.config.horizon
        arrays = (episode.robot[start:end + 1], episode.environment[start:end + 1], episode.actions[start:end],
                  episode.actions[end:stop - 1], episode.truth_robot[end + 1:stop], episode.truth_environment[end + 1:stop])
        return tuple(torch.tensor(np.array(value), dtype=torch.float32) for value in arrays)
