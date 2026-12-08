"""Offline attribution of forecast errors; material labels never enter the predictor."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .field_data import FieldEpisode
from .field_models import load_fields
from .field_safety import surface_clearance


def diagnose(output: Path, seed: int) -> None:
    torch.set_num_threads(2)
    model = load_fields(output / "model.pt")
    episode = FieldEpisode.load(output / "episodes" / f"test_{seed}.npz")
    print(json.dumps(dict(release=episode.metadata["release_at"], contact=episode.contact_times[:1].tolist())))
    for index in range(0, len(episode.actions)):
        observed = episode.observation(index)
        forecast = model.predict(observed, episode.actions[index])
        clearance = surface_clearance(forecast.robot[0], forecast.points[0], forecast.velocities[0])
        clearance = np.where(observed.valid, clearance, np.inf)
        nearest = int(clearance.argmin())
        fan = (episode.material_labels[index] == 2) & observed.valid.astype(bool)
        error = np.linalg.norm(forecast.points[:, fan] - episode.truth_points[index][:, fan], axis=-1)
        print(json.dumps(dict(time=round(observed.time, 2), clearance=round(float(clearance[nearest]), 3),
                              material=int(episode.material_labels[index, nearest]), query=observed.queries[nearest].round(2).tolist(),
                              predicted=forecast.points[0, nearest].round(2).tolist(),
                              robot=forecast.robot[0, :3].round(2).tolist(),
                              fan_v=forecast.initial_velocity[fan].mean(0).round(2).tolist() if fan.any() else None,
                              fan_truth_v=episode.truth_initial_velocity[index, fan].mean(0).round(2).tolist() if fan.any() else None,
                              fan_error=round(float(error.mean()), 3) if fan.any() else None)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=400)
    arguments = parser.parse_args()
    diagnose(arguments.output, arguments.seed)
