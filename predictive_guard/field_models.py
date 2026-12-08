"""Coupled robot dynamics and action-conditioned unlabelled surface motion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .field_data import FieldObservation, FieldWindows, PROTOCOL


@dataclass(frozen=True)
class FieldConfig:
    history_steps: int = 4
    horizon: int = 7
    period_s: float = 0.1
    hidden_dim: int = 48
    source: str = PROTOCOL

    def __post_init__(self) -> None:
        if min(self.history_steps, self.horizon, self.hidden_dim) < 1 or not np.isfinite(self.period_s) or self.period_s <= 0:
            raise ValueError("invalid field model configuration")


@dataclass(frozen=True)
class FieldForecast:
    robot: np.ndarray
    points: np.ndarray
    velocities: np.ndarray
    initial_velocity: np.ndarray
    period_s: float
    model_id: str

    def __post_init__(self) -> None:
        horizon = len(self.robot)
        count = len(self.initial_velocity)
        if (self.robot.shape != (horizon, 8) or self.points.shape != (horizon, count, 3)
                or self.velocities.shape != self.points.shape or self.initial_velocity.shape != (count, 3)
                or not all(np.isfinite(value).all() for value in (self.robot, self.points, self.velocities, self.initial_velocity))
                or horizon < 1 or count < 1 or not np.isfinite(self.period_s) or self.period_s <= 0 or not self.model_id):
            raise ValueError("invalid surface forecast axes or values")


class SurfaceEnvironmentModel(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.local = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.history = nn.GRU(36, width, batch_first=True)
        self.initial_velocity = nn.Sequential(nn.Linear(width + 3, width), nn.SiLU(), nn.Linear(width, 3))
        self.transition = nn.Sequential(nn.Linear(width + 25, width), nn.SiLU(), nn.Linear(width, 6))
        self.rollout_memory = nn.GRUCell(16, width)
        nn.init.zeros_(self.transition[-1].weight)
        nn.init.zeros_(self.transition[-1].bias)

    def encode(self, neighborhoods: torch.Tensor, queries: torch.Tensor, ages: torch.Tensor) -> torch.Tensor:
        batch, length, count = neighborhoods.shape[:3]
        local = self.local(neighborhoods)
        local = local.masked_fill(neighborhoods[..., 4:5] < 0.5, -1e4).amax(dim=3)
        local = torch.where(neighborhoods[..., 4].sum(dim=3, keepdim=True) > 0, local, 0)
        query_context = torch.cat((queries, ages[..., None]), dim=-1)
        inputs = torch.cat((local, query_context[:, None].expand(-1, length, -1, -1)), dim=-1)
        _, memory = self.history(inputs.permute(0, 2, 1, 3).reshape(batch * count, length, -1))
        return memory[0].reshape(batch, count, -1)


class SurfaceSystemModel(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.history = nn.GRU(10, width, batch_first=True)
        self.transition = nn.Sequential(nn.Linear(3 * width + 10, width), nn.SiLU(), nn.Linear(width, 8))
        self.rollout_memory = nn.GRUCell(10, width)
        nn.init.zeros_(self.transition[-1].weight)
        nn.init.zeros_(self.transition[-1].bias)


class CoupledSurfaceDynamics(nn.Module):
    def __init__(self, config: FieldConfig) -> None:
        super().__init__()
        self.config = config
        self.system = SurfaceSystemModel(config.hidden_dim)
        self.environment = SurfaceEnvironmentModel(config.hidden_dim)
        self.training_groups: tuple[str, ...] = ()
        self.fitted = False
        self._version: str | None = None

    def forward(self, robot_history: torch.Tensor, past_actions: torch.Tensor, queries: torch.Tensor,
                ages: torch.Tensor, neighborhoods: torch.Tensor, valid: torch.Tensor,
                candidate_actions: torch.Tensor) -> tuple[torch.Tensor, ...]:
        batch, count = queries.shape[:2]
        point_memory = self.environment.encode(neighborhoods, queries, ages)
        initial_velocity = self.environment.initial_velocity(torch.cat((point_memory, queries - robot_history[:, -1:, :3]), dim=-1))
        velocity = initial_velocity
        points = queries + velocity * ages[..., None]
        applied = torch.cat((past_actions.new_zeros(batch, 1, 2), past_actions), dim=1)
        _, system_memory = self.system.history(torch.cat((robot_history, applied), dim=-1))
        system_memory = system_memory[0]
        robot = robot_history[:, -1]
        robot_predictions, point_predictions, velocity_predictions = [], [], []
        interval = self.config.period_s
        for step in range(candidate_actions.shape[1]):
            action = candidate_actions[:, step]
            average = (point_memory * valid[..., None]).sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp(min=1)
            maximum = point_memory.masked_fill(valid[..., None] < 0.5, -1e4).amax(dim=1)
            context = torch.cat((average, maximum), dim=-1)
            residual = self.system.transition(torch.cat((system_memory, context, robot, action), dim=-1))
            next_velocity = robot[:, 3:6] + interval * residual[:, 3:6]
            next_position = robot[:, :3] + interval * (robot[:, 3:6] + next_velocity) / 2 + interval * residual[:, :3]
            next_yaw_rate = robot[:, 7:8] + interval * residual[:, 7:8]
            next_yaw = robot[:, 6:7] + interval * (robot[:, 7:8] + next_yaw_rate) / 2 + interval * residual[:, 6:7]
            next_robot = torch.cat((next_position, next_velocity, next_yaw, next_yaw_rate), dim=-1)
            shared = torch.cat((robot, next_robot, action), dim=-1)[:, None].expand(-1, count, -1)
            point_inputs = torch.cat((point_memory, points - robot[:, None, :3], velocity, shared,
                                      torch.linalg.vector_norm(points - robot[:, None, :3], dim=-1, keepdim=True)), dim=-1)
            change = self.environment.transition(point_inputs)
            next_point_velocity = velocity + interval * change[..., 3:6]
            next_points = points + interval * (velocity + next_point_velocity) / 2 + interval * change[..., :3]
            updated_inputs = torch.cat((next_points - next_robot[:, None, :3], next_point_velocity,
                                        action[:, None].expand(-1, count, -1), next_robot[:, None].expand(-1, count, -1)), dim=-1)
            point_memory = self.environment.rollout_memory(updated_inputs.reshape(batch * count, -1), point_memory.reshape(batch * count, -1)).reshape(batch, count, -1)
            system_memory = self.system.rollout_memory(torch.cat((next_robot, action), dim=-1), system_memory)
            robot, points, velocity = next_robot, next_points, next_point_velocity
            robot_predictions.append(robot)
            point_predictions.append(points)
            velocity_predictions.append(velocity)
        return torch.stack(robot_predictions, dim=1), torch.stack(point_predictions, dim=1), torch.stack(velocity_predictions, dim=1), initial_velocity

    @property
    def model_id(self) -> str:
        if self._version is None:
            digest = hashlib.sha256(json.dumps(asdict(self.config), sort_keys=True).encode())
            digest.update(json.dumps(self.training_groups).encode())
            for name, value in self.state_dict().items():
                digest.update(name.encode())
                digest.update(value.detach().cpu().numpy().tobytes())
            self._version = digest.hexdigest()
        return self._version

    def predict(self, observation: FieldObservation, actions: np.ndarray) -> FieldForecast:
        if not self.fitted or observation.source != self.config.source or len(observation.robot) != self.config.history_steps:
            raise ValueError("field model is untrained or observation protocol differs")
        actions = np.asarray(actions)
        if actions.ndim != 2 or actions.shape[1] != 2 or not 0 < len(actions) <= self.config.horizon or not np.isfinite(actions).all():
            raise ValueError("invalid candidate field-model controls")
        if not np.any(observation.valid):
            raise ValueError("no observed surface queries")
        device = next(self.parameters()).device
        self.eval()
        with torch.inference_mode():
            predicted = self(*observation.tensors(device), torch.tensor(actions, device=device, dtype=torch.float32)[None])
        arrays = tuple(value[0].detach().cpu().numpy() for value in predicted)
        if not all(np.isfinite(value).all() for value in arrays):
            raise ValueError("nonfinite field forecast")
        return FieldForecast(*arrays, self.config.period_s, self.model_id)


def field_loss(model: CoupledSurfaceDynamics, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
    robot, points, velocities, initial_velocity = model(*batch[:7])
    mask = batch[5][:, None] * batch[11]
    motion = torch.linalg.vector_norm(batch[9], dim=-1)
    weights = mask * (1 + torch.clamp(motion * 5, max=15))
    point_loss = ((points - batch[8]).square().sum(dim=-1) * weights).sum() / weights.sum().clamp(min=1)
    velocity_loss = ((velocities - batch[9]).square().sum(dim=-1) * weights).sum() / weights.sum().clamp(min=1)
    initial_mask = batch[5]
    initial_loss = ((initial_velocity - batch[10]).square().sum(dim=-1) * initial_mask).sum() / initial_mask.sum().clamp(min=1)
    robot_loss = (robot[..., :3] - batch[7][..., :3]).square().mean() + 0.1 * (robot[..., 3:] - batch[7][..., 3:]).square().mean()
    return robot_loss * 5 + point_loss + velocity_loss * 0.05 + initial_loss * 0.1


def train_fields(model: CoupledSurfaceDynamics, training: list, validation: list, *, epochs: int = 20,
                 learning_rate: float = 0.002, batch_size: int = 12, device: str = "cpu") -> list[dict]:
    if {episode.group for episode in training} & {episode.group for episode in validation}:
        raise ValueError("training and validation episode groups overlap")
    if not training or not validation:
        raise ValueError("training and validation both require independent source episodes")
    for episode in [*training, *validation]:
        observed_config = episode.metadata.get("config", {})
        if (episode.metadata.get("protocol") != model.config.source
                or observed_config.get("history_steps") != model.config.history_steps
                or observed_config.get("horizon") != model.config.horizon
                or not np.isclose(observed_config.get("period_s", -1), model.config.period_s)):
            raise ValueError("training episode protocol or time axes differ from the model")
    model.to(device)
    train_loader = DataLoader(FieldWindows(training), batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(FieldWindows(validation), batch_size=batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    history, best, best_weights = [], np.inf, None
    for epoch in range(epochs):
        model.train()
        training_losses = []
        for batch in train_loader:
            batch = tuple(value.to(device) for value in batch)
            optimizer.zero_grad(set_to_none=True)
            loss = field_loss(model, batch)
            if not torch.isfinite(loss):
                raise ValueError("surface dynamics training diverged")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            training_losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            validation_losses = [float(field_loss(model, tuple(value.to(device) for value in batch))) for batch in validation_loader]
        record = {"epoch": epoch + 1, "train": float(np.mean(training_losses)), "validation": float(np.mean(validation_losses))}
        history.append(record)
        print(json.dumps(record), flush=True)
        if record["validation"] < best:
            best = record["validation"]
            best_weights = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    if best_weights is None:
        raise ValueError("no valid field model selected")
    model.load_state_dict(best_weights)
    model.training_groups = tuple(episode.group for episode in training)
    model.fitted, model._version = True, None
    return history


def save_fields(model: CoupledSurfaceDynamics, path: str | Path) -> None:
    torch.save({"config": asdict(model.config), "weights": model.state_dict(), "groups": model.training_groups,
                "model_id": model.model_id}, path)


def load_fields(path: str | Path, *, device: str = "cpu") -> CoupledSurfaceDynamics:
    saved = torch.load(path, map_location=device, weights_only=True)
    model = CoupledSurfaceDynamics(FieldConfig(**saved["config"])).to(device)
    model.load_state_dict(saved["weights"])
    model.training_groups, model.fitted = tuple(saved["groups"]), True
    if model.model_id != saved["model_id"]:
        raise ValueError("field checkpoint hash mismatch")
    return model
