"""Offline training, calibration and inspection of recorded action chunks."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from .calibration import Calibration, calibrate
from .data import Episode, require_disjoint
from .models import CoupledDynamics, ModelConfig
from .pipeline import PredictiveGuard
from .training import evaluate, fit, load_model, save_model
from .types import ActionChunk, ForbiddenRegion, GeometrySpec, RobotBody


def read_json(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_episodes(paths: list[str]) -> list[Episode]:
    return [Episode.load(path) for path in paths]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=1, help="bound PyTorch CPU parallelism")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--config", required=True)
    train.add_argument("--episodes", nargs="+", required=True)
    train.add_argument("--validation", nargs="+", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--seed", type=int, default=0)
    calibrator = commands.add_parser("calibrate")
    calibrator.add_argument("--model", required=True)
    calibrator.add_argument("--episodes", nargs="+", required=True)
    calibrator.add_argument("--alpha", type=float, default=0.1)
    calibrator.add_argument("--output", required=True)
    inspector = commands.add_parser("inspect")
    inspector.add_argument("--model", required=True)
    inspector.add_argument("--calibration", required=True)
    inspector.add_argument("--episode", required=True)
    inspector.add_argument("--at", type=int, required=True, help="state index of current snapshot")
    inspector.add_argument("--actions", required=True, help="JSON array of proposed controls, without future observed states")
    inspector.add_argument("--geometry", required=True)
    inspector.add_argument("--already-executed", type=int, default=0)
    inspector.add_argument("--max-age", type=float, default=0.1)
    inspector.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == "train":
        episodes, validation = load_episodes(args.episodes), load_episodes(args.validation)
        require_disjoint(episodes, validation)
        torch.manual_seed(args.seed)
        model = CoupledDynamics(ModelConfig(**read_json(args.config)))
        losses = fit(model, episodes, epochs=args.epochs, seed=args.seed)
        validation_loss = evaluate(model, validation)
        model.selection_groups = tuple(sorted({episode.group for episode in validation}))
        save_model(model, args.output)
        print(json.dumps({"model_id": model.model_id, "losses": losses, "validation_loss": validation_loss,
                          "parameters": sum(parameter.numel() for parameter in model.parameters())}))
    elif args.command == "calibrate":
        model = load_model(args.model)
        calibration = calibrate(model, load_episodes(args.episodes), alpha=args.alpha)
        calibration.save(args.output)
        print(json.dumps(asdict(calibration)))
    else:
        model, calibration = load_model(args.model), Calibration.load(args.calibration)
        episode = Episode.load(args.episode)
        payload = read_json(args.geometry)
        payload["robot_bodies"] = tuple(RobotBody(**body) for body in payload["robot_bodies"])
        payload["allowed_pairs"] = frozenset(tuple(pair) for pair in payload.get("allowed_pairs", []))
        payload["forbidden_regions"] = tuple(ForbiddenRegion(**region) for region in payload.get("forbidden_regions", []))
        geometry = GeometrySpec(**payload)
        history = episode.history(args.at, model.config.history_steps)
        actions = np.array(read_json(args.actions))
        chunk = ActionChunk(actions, model.action_spec, float(history.times[-1]), "recorded_candidate")
        guard = PredictiveGuard(model, calibration, geometry, model.action_spec, max_state_age_s=args.max_age)
        report = guard.inspect(chunk, history, checked_at=float(history.times[-1]), already_executed_steps=args.already_executed)
        Path(args.output).write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")
        print(json.dumps(report.as_dict()))
