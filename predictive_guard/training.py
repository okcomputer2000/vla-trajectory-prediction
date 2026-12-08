"""Small-model training and versioned, weights-only checkpoints."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import Episode, TrajectoryWindows
from .models import CoupledDynamics, ModelConfig


def normalized_loss(model: CoupledDynamics, batch: tuple[torch.Tensor, ...]) -> torch.Tensor:
    robot, objects = model(*batch[:4])
    robot_error = ((robot - batch[4]) / model.robot_unit)[..., :model.config.robot_prediction_dim]
    object_error = ((objects - batch[5]) / model.object_unit)[..., :model.config.object_prediction_dim]
    return robot_error.square().mean() + object_error.square().mean()


def fit(model: CoupledDynamics, episodes: list[Episode], *, epochs: int = 20, batch_size: int = 32,
        learning_rate: float = 1e-3, seed: int = 0, warm_start: bool = False) -> list[float]:
    if epochs < 1 or batch_size < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("positive epochs, batch size and learning rate are required")
    dataset = TrajectoryWindows(episodes, model.config)
    if len({episode.environment.shape[1] for episode in episodes}) != 1:
        raise ValueError("one training batch requires a fixed object count; use separate compatible datasets")
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    if warm_start and not model.fitted:
        raise ValueError("warm-start requires an already trained model")
    if not warm_start:
        values = {"robot": np.concatenate([episode.robot for episode in episodes]),
                  "object": np.concatenate([episode.environment.reshape(-1, model.config.object_dim) for episode in episodes]),
                  "action": np.concatenate([episode.actions for episode in episodes])}
        truths = {"robot": np.concatenate([episode.truth_robot for episode in episodes]),
                  "object": np.concatenate([episode.truth_environment.reshape(-1, model.config.object_dim) for episode in episodes])}
        with torch.no_grad():
            for prefix, samples in values.items():
                getattr(model, f"{prefix}_center").copy_(torch.tensor(samples.mean(axis=0), device=device, dtype=torch.float32))
                deviation = samples.std(axis=0)
                if prefix in truths:
                    deviation = np.maximum(deviation, truths[prefix].std(axis=0))
                getattr(model, f"{prefix}_unit").copy_(torch.tensor(np.maximum(deviation, 1e-3), device=device, dtype=torch.float32))
    model.fitted = False
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
    losses = []
    model.train()
    for _ in range(epochs):
        total, count = 0.0, 0
        for batch in loader:
            batch = tuple(value.to(device) for value in batch)
            optimizer.zero_grad(set_to_none=True)
            loss = normalized_loss(model, batch)
            if not torch.isfinite(loss):
                raise ValueError("training diverged; active model must not be replaced")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(batch[0])
            count += len(batch[0])
        losses.append(total / count)
    model.training_groups = tuple(sorted(set(model.training_groups if warm_start else ()) | {episode.group for episode in episodes}))
    model.fitted = True
    model.eval()
    return losses


def evaluate(model: CoupledDynamics, episodes: list[Episode]) -> float:
    dataset = TrajectoryWindows(episodes, model.config)
    device = next(model.parameters()).device
    total, count = 0.0, 0
    model.eval()
    with torch.inference_mode():
        for sample in dataset:
            batch = tuple(value.unsqueeze(0).to(device) for value in sample)
            total += normalized_loss(model, batch).item()
            count += 1
    result = total / count
    if not np.isfinite(result):
        raise ValueError("nonfinite validation loss")
    return result


def save_model(model: CoupledDynamics, path: str | Path) -> None:
    if not model.fitted:
        raise ValueError("cannot export an untrained model")
    torch.save({"format_version": 1, "config": asdict(model.config), "state_dict": model.state_dict(),
                "training_groups": list(model.training_groups), "selection_groups": list(model.selection_groups),
                "model_id": model.model_id, "robot_error_scale": model.robot_error_scale,
                "object_error_scale": model.object_error_scale}, path)


def load_model(path: str | Path, device: str = "cpu") -> CoupledDynamics:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint["format_version"] != 1:
        raise ValueError("unsupported checkpoint version")
    model = CoupledDynamics(ModelConfig(**checkpoint["config"])).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.training_groups = tuple(checkpoint["training_groups"])
    model.selection_groups = tuple(checkpoint["selection_groups"])
    model.robot_error_scale = checkpoint.get("robot_error_scale")
    model.object_error_scale = checkpoint.get("object_error_scale")
    model.fitted = True
    model.eval()
    if model.model_id != checkpoint["model_id"]:
        raise ValueError("checkpoint content/version mismatch")
    return model


def fit_error_scales(model: CoupledDynamics, training: list[Episode], *, maximum_windows: int = 256) -> None:
    """Learn residual normalization on training data, never calibration/test data."""
    if not model.fitted or maximum_windows < 1:
        raise ValueError("trained model and positive window budget required")
    if not {episode.group for episode in training}.issubset(set(model.training_groups)):
        raise ValueError("residual scale fitting is restricted to model-training groups")
    dataset = TrajectoryWindows(training, model.config)
    indices = np.linspace(0, len(dataset) - 1, min(len(dataset), maximum_windows), dtype=int)
    robot_errors, object_errors = [], []
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        for index in indices:
            batch = tuple(value.unsqueeze(0).to(device) for value in dataset[int(index)])
            robot, objects = model(*batch[:4])
            robot_errors.append((robot - batch[4]).square().mean(dim=(0, 1)))
            object_errors.append((objects - batch[5]).square().mean(dim=(0, 1, 2)))
    model.robot_error_scale = torch.stack(robot_errors).mean(dim=0).sqrt().clamp(min=0.005)
    model.object_error_scale = torch.stack(object_errors).mean(dim=0).sqrt().clamp(min=0.005)
