"""Two coupled recurrent transition models with a controlled Markov latent state."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Callable

import numpy as np
import torch
from torch import nn

from .types import ActionSpec, PredictionTrace, StateHistory


@dataclass(frozen=True)
class ModelConfig:
    robot_dim: int
    object_dim: int
    action_dim: int
    action_identity: str
    period_s: float
    source: str
    frame: str
    history_steps: int = 5
    horizon: int = 10
    hidden_dim: int = 64
    robot_prediction_dim: int | None = None
    object_prediction_dim: int | None = None
    kinematic_prior: bool = False

    def __post_init__(self) -> None:
        ActionSpec(self.action_identity, self.action_dim, self.period_s)
        if min(self.robot_dim, self.history_steps, self.horizon, self.hidden_dim) < 1 or self.object_dim < 6:
            raise ValueError("invalid model dimensions")
        if not self.source or not self.frame:
            raise ValueError("training source and coordinate frame are required")
        if self.kinematic_prior and (self.robot_dim < 6 or self.object_dim < 6):
            raise ValueError("kinematic prior requires xyz/velocity as the first six channels")
        for size, full in ((self.robot_prediction_dim, self.robot_dim), (self.object_prediction_dim, self.object_dim)):
            if size is not None and not 1 <= size <= full:
                raise ValueError("predicted channel count must fit the input state")

    @property
    def action_spec(self) -> ActionSpec:
        return ActionSpec(self.action_identity, self.action_dim, self.period_s)


class SystemModel(nn.Module):
    """Predict actual robot-state increments conditioned on environment and controls."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.memory = nn.GRUCell(config.robot_dim + config.object_dim + config.action_dim, config.hidden_dim)
        self.transition = nn.Sequential(
            nn.Linear(config.hidden_dim + config.action_dim, config.hidden_dim), nn.SiLU(),
            nn.Linear(config.hidden_dim, config.robot_dim),
        )

    def observe(self, robot: torch.Tensor, objects: torch.Tensor, action: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        return self.memory(torch.cat((robot, objects.mean(dim=1), action), dim=-1), memory)

    def predict(self, robot: torch.Tensor, action: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        return robot + self.transition(torch.cat((memory, action), dim=-1))


class EnvironmentModel(nn.Module):
    """Shared per-object dynamics; pooled context captures robot/object interaction."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.hidden_dim = config.hidden_dim
        self.memory = nn.GRUCell(config.robot_dim + 2 * config.object_dim + config.action_dim, config.hidden_dim)
        self.transition = nn.Sequential(
            nn.Linear(config.hidden_dim + 2 * config.robot_dim + config.action_dim, config.hidden_dim), nn.SiLU(),
            nn.Linear(config.hidden_dim, config.object_dim),
        )

    def observe(self, robot: torch.Tensor, objects: torch.Tensor, action: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        batch, count, _ = objects.shape
        context = torch.cat((robot, objects.mean(dim=1), action), dim=-1)
        inputs = torch.cat((objects, context[:, None].expand(-1, count, -1)), dim=-1)
        return self.memory(inputs.reshape(batch * count, -1), memory.reshape(batch * count, -1)).reshape(batch, count, -1)

    def predict(self, robot: torch.Tensor, next_robot: torch.Tensor, objects: torch.Tensor,
                action: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        context = torch.cat((robot, next_robot, action), dim=-1)
        return objects + self.transition(torch.cat((memory, context[:, None].expand(-1, objects.shape[1], -1)), dim=-1))


class CoupledDynamics(nn.Module):
    """Autoregressive joint rollout; future observed states are never inference inputs."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.system = SystemModel(config)
        self.environment = EnvironmentModel(config)
        for prefix, dimension in (("robot", config.robot_dim), ("object", config.object_dim), ("action", config.action_dim)):
            self.register_buffer(f"{prefix}_center", torch.zeros(dimension))
            self.register_buffer(f"{prefix}_unit", torch.ones(dimension))
        robot_mask = torch.arange(config.robot_dim) < (config.robot_prediction_dim or config.robot_dim)
        object_mask = torch.arange(config.object_dim) < (config.object_prediction_dim or config.object_dim)
        self.register_buffer("robot_prediction_mask", robot_mask.float())
        self.register_buffer("object_prediction_mask", object_mask.float())
        self.fitted = False
        self.training_groups: tuple[str, ...] = ()
        self.selection_groups: tuple[str, ...] = ()
        self.robot_error_scale: torch.Tensor | None = None
        self.object_error_scale: torch.Tensor | None = None
        if config.kinematic_prior:
            for head in (self.system.transition[-1], self.environment.transition[-1]):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def integrate(self, current: torch.Tensor, proposed: torch.Tensor, center: torch.Tensor, unit: torch.Tensor) -> torch.Tensor:
        velocity = (current[..., 3:6] + proposed[..., 3:6]) / 2 * unit[3:6] + center[3:6]
        position = current[..., :3] + self.config.period_s * velocity / unit[:3]
        position = position + self.config.period_s * (proposed[..., :3] - current[..., :3])
        return torch.cat((position, proposed[..., 3:]), dim=-1)

    def forward(self, robot_history: torch.Tensor, object_history: torch.Tensor,
                past_actions: torch.Tensor, candidate_actions: torch.Tensor,
                system_correction: Callable | None = None, environment_correction: Callable | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        robot_history = (robot_history - self.robot_center) / self.robot_unit
        object_history = (object_history - self.object_center) / self.object_unit
        past_actions = (past_actions - self.action_center) / self.action_unit
        candidate_actions = (candidate_actions - self.action_center) / self.action_unit
        batch, length, count, _ = object_history.shape
        robot_memory = robot_history.new_zeros(batch, self.config.hidden_dim)
        object_memory = robot_history.new_zeros(batch, count, self.config.hidden_dim)
        initial_action = robot_history.new_zeros(batch, self.config.action_dim)
        for history_index in range(length):
            previous = initial_action if history_index == 0 else past_actions[:, history_index - 1]
            robot = robot_history[:, history_index]
            objects = object_history[:, history_index]
            robot_memory = self.system.observe(robot, objects, previous, robot_memory)
            object_memory = self.environment.observe(robot, objects, previous, object_memory)
        robot_predictions, object_predictions = [], []
        for step in range(candidate_actions.shape[1]):
            action = candidate_actions[:, step]
            next_robot = self.system.predict(robot, action, robot_memory)
            next_robot = robot + (next_robot - robot) * self.robot_prediction_mask
            if self.config.kinematic_prior:
                next_robot = self.integrate(robot, next_robot, self.robot_center, self.robot_unit)
            if system_correction is not None:
                next_robot = system_correction(robot, objects, action, next_robot)
            next_objects = self.environment.predict(robot, next_robot, objects, action, object_memory)
            next_objects = objects + (next_objects - objects) * self.object_prediction_mask
            if self.config.kinematic_prior:
                next_objects = self.integrate(objects, next_objects, self.object_center, self.object_unit)
            if environment_correction is not None:
                next_objects = environment_correction(robot, objects, action, next_robot, next_objects)
            robot_memory = self.system.observe(next_robot, next_objects, action, robot_memory)
            object_memory = self.environment.observe(next_robot, next_objects, action, object_memory)
            robot, objects = next_robot, next_objects
            robot_predictions.append(robot * self.robot_unit + self.robot_center)
            object_predictions.append(objects * self.object_unit + self.object_center)
        return torch.stack(robot_predictions, dim=1), torch.stack(object_predictions, dim=1)

    @property
    def action_spec(self) -> ActionSpec:
        return self.config.action_spec

    @property
    def model_id(self) -> str:
        digest = hashlib.sha256(json.dumps(asdict(self.config), sort_keys=True).encode())
        digest.update(json.dumps(sorted(self.training_groups)).encode())
        digest.update(json.dumps(sorted(self.selection_groups)).encode())
        digest.update(str(self.fitted).encode())
        for name, value in self.state_dict().items():
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        for name in ("robot_error_scale", "object_error_scale"):
            value = getattr(self, name)
            if value is not None:
                digest.update(name.encode())
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def predict(self, history: StateHistory, actions: np.ndarray, *, system_correction: Callable | None = None,
                environment_correction: Callable | None = None) -> PredictionTrace:
        if not self.fitted:
            raise ValueError("dynamics model has not been trained")
        actions = np.asarray(actions)
        if actions.ndim != 2 or actions.shape[1] != self.config.action_dim or not 0 < len(actions) <= self.config.horizon:
            raise ValueError("candidate actions have an unsupported shape or horizon")
        if not np.isfinite(actions).all():
            raise ValueError("candidate actions must be finite")
        if len(history.times) < self.config.history_steps:
            raise ValueError("insufficient measured history")
        if history.robot.shape[1] != self.config.robot_dim or history.environment.shape[2] != self.config.object_dim:
            raise ValueError("state dimensions differ from model training")
        if history.actions.shape[1] != self.config.action_dim:
            raise ValueError("history action dimension differs from model training")
        if history.source != self.config.source or history.frame != self.config.frame:
            raise ValueError("state source/frame differs from training")
        if not np.allclose(np.diff(history.times), self.config.period_s, rtol=1e-4, atol=1e-6):
            raise ValueError("history sampling period differs from training")
        device = next(self.parameters()).device
        def tensor(value: np.ndarray) -> torch.Tensor:
            return torch.tensor(np.array(value), dtype=torch.float32, device=device).unsqueeze(0)
        length = self.config.history_steps
        self.eval()
        with torch.inference_mode():
            robot, objects = self(tensor(history.robot[-length:]), tensor(history.environment[-length:]),
                                  tensor(history.actions[-(length - 1):] if length > 1 else history.actions[:0]), tensor(actions),
                                  system_correction, environment_correction)
        robot_mean = robot[0].cpu().numpy().astype(np.float64)
        object_mean = objects[0].cpu().numpy().astype(np.float64)
        robot_scale = self.robot_unit if self.robot_error_scale is None else self.robot_error_scale
        object_scale = self.object_unit if self.object_error_scale is None else self.object_error_scale
        return PredictionTrace(robot_mean, object_mean,
                               np.broadcast_to(robot_scale.cpu().numpy(), robot_mean.shape).copy(),
                               np.broadcast_to(object_scale.cpu().numpy(), object_mean.shape).copy(),
                               self.model_id, self.config.period_s)
