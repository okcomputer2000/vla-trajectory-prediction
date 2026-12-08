"""Bounded train/calibrate/test push-drop experiment; never feeds labels to inference."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from .field_data import FieldEpisode
from .field_models import CoupledSurfaceDynamics, FieldConfig, FieldForecast, load_fields, save_fields, train_fields
from .field_safety import FieldBounds, check_surfaces
from .field_simulation import PushDropConfig, collect_push_drop


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def evaluate_episode(model: CoupledSurfaceDynamics, episode: FieldEpisode, bounds: FieldBounds | None = None) -> tuple[dict, list]:
    frames, robot_errors, table_errors, fan_errors, fan_velocity_errors, timings, robot_velocity_errors = [], [], [], [], [], [], []
    observed_falling_errors, fan_horizon_errors, fan_warnings, unrelated_alarm_frames = [], [], [], 0
    first_contact = float(episode.contact_times[0]) if len(episode.contact_times) else None
    for index in range(len(episode.actions)):
        observation = episode.observation(index)
        if not observation.ego_valid:
            continue
        start = time.perf_counter()
        forecast = model.predict(observation, episode.actions[index])
        if next(model.parameters()).is_cuda:
            torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000)
        report = check_surfaces(observation, forecast, bounds=bounds)
        position_error = np.linalg.norm(forecast.points - episode.truth_points[index], axis=-1)
        robot_error = np.linalg.norm(forecast.robot[:, :3] - episode.truth_robot[index, :, :3], axis=-1)
        robot_errors.extend(robot_error.tolist())
        robot_velocity_errors.extend(np.linalg.norm(forecast.robot[:, 3:6] - episode.truth_robot[index, :, 3:6], axis=-1).tolist())
        for label, collection in ((1, table_errors), (2, fan_errors)):
            mask = (episode.material_labels[index] == label) & observation.valid.astype(bool)
            if mask.any():
                collection.extend(position_error[:, mask].ravel().tolist())
        fan_mask = (episode.material_labels[index] == 2) & observation.valid.astype(bool)
        if fan_mask.any():
            fan_velocity_errors.extend(np.linalg.norm(forecast.velocities[:, fan_mask] - episode.truth_velocities[index, :, fan_mask].transpose(1, 0, 2), axis=-1).ravel().tolist())
            if observation.time >= episode.metadata["release_at"] + .15 and (first_contact is None or observation.time < first_contact):
                observed_falling_errors.extend(position_error[:, fan_mask].ravel().tolist())
                fan_horizon_errors.append(position_error[:, fan_mask].mean(axis=1).tolist())
        alarm_records = [item for item in report["steps"] if item["label"] == "unsafe"]
        fan_alarm = any(episode.material_labels[index, item["query_index"]] == 2 for item in alarm_records)
        if fan_alarm:
            fan_warnings.append(observation.time)
        if alarm_records and not fan_alarm:
            unrelated_alarm_frames += 1
        records = [dict(item, uncertainty_m=item["uncertainty_m"] if np.isfinite(item["uncertainty_m"]) else None) for item in report["steps"]]
        frames.append(dict(time=observation.time, report=dict(report, steps=records), robot=forecast.robot.tolist(),
                           robot_error_m=robot_error.tolist(), fan_observed_points=int(fan_mask.sum()),
                           alarm_attributed_to_fan_offline=fan_alarm,
                           actual_contact_within_chunk=bool(first_contact is not None and observation.time < first_contact <= observation.time + model.config.horizon * model.config.period_s)))
    warnings = [frame for frame in frames if frame["report"]["first_unsafe"] is not None
                and (first_contact is None or frame["time"] < first_contact)]
    metrics = dict(group=episode.group, contact_at_s=first_contact, table_displacement_m=episode.metadata["table_displacement_m"],
                   robot_position_mean_error_m=float(np.mean(robot_errors)), robot_velocity_mean_error_mps=float(np.mean(robot_velocity_errors)),
                   table_surface_mean_error_m=float(np.mean(table_errors)), fan_surface_mean_error_m=float(np.mean(fan_errors)) if fan_errors else None,
                   fan_velocity_mean_error_mps=float(np.mean(fan_velocity_errors)) if fan_velocity_errors else None,
                   inference_median_ms=float(np.median(timings)), inference_p95_ms=float(np.quantile(timings, .95)),
                   first_warning_at_s=warnings[0]["time"] if warnings else None,
                   warning_lead_s=first_contact - warnings[0]["time"] if first_contact is not None and warnings else None,
                   nominal_alarm_frames=len(warnings), safe_steps=sum(item["label"] == "safe" for frame in frames for item in frame["report"]["steps"]),
                   first_fan_warning_s=fan_warnings[0] if fan_warnings else None,
                   fan_warning_lead_s=first_contact - fan_warnings[0] if first_contact is not None and fan_warnings else None,
                   fan_alarm_frames_before_release=sum(stamp < episode.metadata["release_at"] for stamp in fan_warnings),
                   unrelated_alarm_frames=unrelated_alarm_frames,
                   observed_fall_surface_mean_error_m=float(np.mean(observed_falling_errors)) if observed_falling_errors else None,
                   observed_fall_error_by_horizon_m=np.mean(fan_horizon_errors, axis=0).tolist() if fan_horizon_errors else None,
                   unknown_steps=sum(item["label"] == "unknown" for frame in frames for item in frame["report"]["steps"]),
                   total_steps=sum(len(frame["report"]["steps"]) for frame in frames),
                   sensor_position_rmse_m=episode.metadata["sensor_estimate_position_rmse_m"],
                   sensor_velocity_rmse_mps=episode.metadata["sensor_estimate_velocity_rmse_mps"])
    return metrics, frames


def calibrate(model: CoupledSurfaceDynamics, episodes: list[FieldEpisode]) -> FieldBounds:
    if set(model.training_groups) & {episode.group for episode in episodes}:
        raise ValueError("calibration episode leakage")
    scores = []
    for episode in episodes:
        for index in range(len(episode.actions)):
            observation = episode.observation(index)
            if not observation.ego_valid:
                continue
            forecast = model.predict(observation, episode.actions[index])
            current_points = episode.truth_points[index, 0] - episode.truth_velocities[index, 0] * model.config.period_s
            current_robot = observation.robot.copy()
            actual_index = round(observation.time / model.config.period_s)
            current_robot[-1] = np.array(episode.metadata["true_robot"])[actual_index]
            truth_observation = replace(observation, queries=current_points, query_age=np.zeros(len(current_points)),
                                        robot=current_robot, position_std_m=0)
            truth_forecast = FieldForecast(episode.truth_robot[index], episode.truth_points[index],
                                          episode.truth_velocities[index], episode.truth_initial_velocity[index],
                                          model.config.period_s, model.model_id)
            predicted = check_surfaces(observation, forecast)["steps"]
            actual = check_surfaces(truth_observation, truth_forecast)["steps"]
            scores.append([max(0., predicted_step["clearance_m"] - actual_step["clearance_m"])
                           for predicted_step, actual_step in zip(predicted, actual)])
    radius = np.quantile(scores, .95, axis=0)
    return FieldBounds(model.model_id, model.config.source, tuple(radius), tuple(episode.group for episode in episodes),
                       score="clearance-overestimate")


def plot_example(model: CoupledSurfaceDynamics, episode: FieldEpisode, frames: list, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    contact = float(episode.contact_times[0]) if len(episode.contact_times) else episode.metadata["release_at"] + .7
    eligible = np.flatnonzero((episode.observations["times"] > episode.metadata["release_at"] + .13) & (episode.observations["times"] < contact - .12))
    index = int(eligible[-1] if len(eligible) else 10)
    observation = episode.observation(index)
    forecast = model.predict(observation, episode.actions[index])
    np.savez_compressed(path.with_suffix(".npz"), observed_robot=observation.robot, queries=observation.queries,
                        valid=observation.valid, predicted_robot=forecast.robot, predicted_points=forecast.points,
                        predicted_velocities=forecast.velocities, truth_robot=episode.truth_robot[index],
                        truth_points=episode.truth_points[index], material_labels_scoring_only=episode.material_labels[index],
                        snapshot_time=np.array(observation.time), actions=episode.actions[index])
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    valid = observation.valid.astype(bool)
    fan = (episode.material_labels[index] == 2) & valid
    table = (episode.material_labels[index] == 1) & valid
    axes[0].scatter(observation.queries[table, 0], observation.queries[table, 2], s=8, c="peru", label="Observed table surfaces")
    axes[0].scatter(observation.queries[fan, 0], observation.queries[fan, 2], s=10, c="royalblue", label="Observed falling surfaces")
    for step in (1, 3, 5):
        axes[0].scatter(forecast.points[step, fan, 0], forecast.points[step, fan, 2], s=10, alpha=.6, label=f"Predicted +{(step+1)*.1:.1f}s")
        axes[0].scatter(episode.truth_points[index, step, fan, 0], episode.truth_points[index, step, fan, 2], s=10, marker="x", c="black", alpha=.4)
    from .field_simulation import ROBOT_BOXES
    for center, half in ROBOT_BOXES:
        position = forecast.robot[3, :3] + center
        axes[0].add_patch(Rectangle((position[0] - half[0], position[2] - half[2]), 2*half[0], 2*half[2], fill=False, color="crimson"))
    axes[0].set(xlabel="Local x (m)", ylabel="Height z (m)", title=f"Snapshot {observation.time:.1f}s; black x = future truth", ylim=(0, 2.7))
    axes[0].legend(fontsize=7)
    times = episode.observations["times"]
    clearances = []
    for frame in frames:
        clearances.append(min(item["clearance_m"] for item in frame["report"]["steps"]))
    axes[1].plot([frame["time"] for frame in frames], clearances, label="Minimum predicted swept clearance")
    axes[1].axvline(episode.metadata["release_at"], linestyle=":", c="gray", label="Release (scoring only)")
    if len(episode.contact_times):
        axes[1].axvline(contact, linestyle="--", c="crimson", label="Actual first robot/fan contact")
    axes[1].axhline(.035, linestyle=":", c="orange")
    axes[1].set(xlabel="Snapshot time (s)", ylabel="Clearance (m)", title="Prediction before contact")
    axes[1].legend(fontsize=8)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def run(output: Path, *, epochs: int = 30, train_count: int = 16, reuse_model: bool = False,
        data_root: Path | None = None, checkpoint: Path | None = None) -> None:
    output.mkdir(parents=True, exist_ok=True)
    data_path = data_root if data_root is not None else output / "episodes"
    data_path.mkdir(exist_ok=True)
    torch.manual_seed(1203)
    torch.set_num_threads(4)
    partitions = {"train": list(range(100, 100 + train_count)), "validation": list(range(200, 204)),
                  "calibration": list(range(300, 304)), "test": list(range(500, 504))}
    groups = {}
    for partition, seeds in partitions.items():
        episodes = []
        for index, seed in enumerate(seeds):
            path = data_path / f"{partition}_{seed}.npz"
            if path.exists():
                episode = FieldEpisode.load(path)
            else:
                episode = collect_push_drop(PushDropConfig(seed, offset=index % 2 == 1),
                                            sensor_archive=output / "representative_raw_sensor.npz" if partition == "test" and index == 0 else None)
                episode.save(path)
            episodes.append(episode)
            print(json.dumps(dict(partition=partition, seed=seed, windows=len(episode.actions), contact=bool(len(episode.contact_times)),
                                  displacement=episode.metadata["table_displacement_m"])), flush=True)
        groups[partition] = episodes
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if reuse_model:
        model = load_fields(checkpoint if checkpoint is not None else output / "model.pt", device=device)
    else:
        model = CoupledSurfaceDynamics(FieldConfig())
        history = train_fields(model, groups["train"], groups["validation"], epochs=epochs, device=device)
        save_fields(model, output / "model.pt")
        write_json(output / "training.json", history)
    bounds = calibrate(model, groups["calibration"])
    write_json(output / "calibration.json", asdict(bounds))
    results = []
    for index, episode in enumerate(groups["test"]):
        metrics, frames = evaluate_episode(model, episode, bounds)
        write_json(output / f"test_{episode.group}.json", dict(metrics=metrics, frames=frames))
        results.append(metrics)
        if index == 0:
            plot_example(model, episode, frames, output / "prediction.png")
        print(json.dumps(metrics), flush=True)
    write_json(output / "summary.json", dict(protocol=model.config.source, model_id=model.model_id,
               parameters=sum(value.numel() for value in model.parameters()), device=device, tests=results,
               scope="Controlled simulated LiDAR/IMU mobile push/drop; scripted actions, no pi0.5, no controller interception; empirical bounds are not a formal certificate"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--train-count", type=int, default=16)
    parser.add_argument("--reuse-model", action="store_true")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    run(args.output, epochs=args.epochs, train_count=args.train_count, reuse_model=args.reuse_model,
        data_root=args.data_root, checkpoint=args.checkpoint)
