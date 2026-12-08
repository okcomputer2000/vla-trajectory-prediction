"""Small MuJoCo sensor/dynamics experiment with episode-disjoint splits."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from .calibration import Calibration, calibrate, calibrate_safety_margins
from .adaptive import AdaptiveJointPredictor
from .data import Episode, require_disjoint
from .models import CoupledDynamics, ModelConfig
from .pipeline import PredictiveGuard
from .safety import check_steps
from .simulation import ACTION_IDENTITY, PERIOD, SCENARIOS, SOURCE, SceneConfig, collect
from .training import fit, fit_error_scales, load_model, save_model
from .types import ActionChunk, ForbiddenRegion, GeometrySpec, PredictionTrace, RobotBody, SafetyLabel


def geometry_for(metadata: dict, *, scoring_only: bool = False) -> GeometrySpec:
    regions = ()
    if scoring_only and metadata["pool_box"] is not None:
        lower, upper = metadata["pool_box"]
        regions = (ForbiddenRegion("swimming_pool", tuple(lower), tuple(upper), 0.2),)
    return GeometrySpec((RobotBody("mobile_base", (0, 1, 2), 0.22),), {"track_0": 0.24}, "local_start",
                        minimum_clearance_m=0.05, observation_error_m=0.025, forbidden_regions=regions,
                        require_perception=not scoring_only)


def collect_split(root: Path, name: str, count: int, seed_start: int, density: float) -> list[Episode]:
    directory = root / "data" / name
    directory.mkdir(parents=True, exist_ok=True)
    episodes = []
    for index in range(count):
        path = directory / f"{index:03d}.npz"
        metadata_path = path.with_suffix(".json")
        if path.exists() and metadata_path.exists():
            cached = json.loads(metadata_path.read_text())["config"]
            expected = asdict(SceneConfig(seed_start + index, SCENARIOS[index % len(SCENARIOS)], density_fraction=density))
            episode = Episode.load(path)
            if cached != expected or episode.source != SOURCE or episode.perception is None:
                raise ValueError("cached scene/sensor configuration differs; use another output directory")
            episodes.append(episode)
            continue
        record = collect(SceneConfig(seed_start + index, SCENARIOS[index % len(SCENARIOS)], density_fraction=density))
        record.episode.save(path)
        metadata_path.write_text(json.dumps(record.metadata, indent=2), encoding="utf-8")
        if name == "test":
            for cloud_index, cloud in enumerate(record.clouds):
                np.savez_compressed(directory / f"{index:03d}-cloud-{cloud_index}.npz", points_sensor=cloud.points_sensor,
                                    point_times=cloud.point_times, intensity=cloud.intensity,
                                    capture_start=cloud.capture_start, capture_end=cloud.capture_end, available_at=cloud.available_at)
        episodes.append(record.episode)
        if (index + 1) % 6 == 0:
            print(json.dumps({"collect": name, "done": index + 1, "total": count}), flush=True)
    return episodes


def calibrate_margins(model: CoupledDynamics, episodes: list[Episode], root: Path) -> Calibration:
    geometries = {episode.group: geometry_for(json.loads((root / "data" / "calibration" / f"{index:03d}.json").read_text()))
                  for index, episode in enumerate(episodes)}
    return calibrate_safety_margins(model, episodes, geometries)


def evaluate_effect(model: CoupledDynamics, calibration: Calibration, episodes: list[Episode], root: Path,
                    *, subset: str = "test", stride: int = 5, online: bool = False) -> dict:
    totals = {"windows": 0, "risky_windows": 0, "nominal_risk_hits": 0, "nominal_false_alarms": 0,
              "any_warning_hits": 0, "unsafe_accepted_as_all_safe": 0, "safe_windows": 0, "all_safe_windows": 0,
              "unknown_windows": 0, "unavailable_tracks": 0}
    anticipatory = {"currently_safe_windows": 0, "future_risky_windows": 0, "risk_hits": 0, "risk_hits_before_true_step": 0,
                   "unsafe_prefix_windows": 0, "safe_windows": 0, "false_alarms": 0}
    lead_times, step_errors, updates = [], [], 0
    errors_robot, errors_object, velocity_robot, velocity_object = [], [], [], []
    end_robot, end_object, timings, details = [], [], [], []
    scenario_metrics: dict[str, dict] = {}
    for episode_index, episode in enumerate(episodes):
        metadata = json.loads((root / "data" / subset / f"{episode_index:03d}.json").read_text())
        geometry = geometry_for(metadata)
        scoring_geometry = geometry_for(metadata, scoring_only=True)
        predictor = AdaptiveJointPredictor(model, calibration, prior_precision=10, max_normalized_correction=0.15) if online else model
        guard = PredictiveGuard(predictor, calibration, geometry, model.action_spec, max_state_age_s=0.35)
        updated_to = model.config.history_steps - 2
        scenario = metadata["config"]["scenario"]
        scenario_count = scenario_metrics.setdefault(scenario, {"windows": 0, "risky": 0, "risk_hits": 0, "warnings": 0, "physical_contact_frames": 0, "fallen_frames": 0})
        scenario_count["physical_contact_frames"] += sum(metadata["physical_contact"])
        scenario_count["fallen_frames"] += sum(metadata["fallen"])
        for end in range(model.config.history_steps - 1, len(episode.times) - model.config.horizon, stride):
            if online:
                while updated_to < end - 1:
                    updated_to += 1
                    if episode.valid[updated_to].all() and episode.valid[updated_to + 1].all():
                        before = episode.history(updated_to, model.config.history_steps)
                        after = episode.history(updated_to + 1, model.config.history_steps)
                        try:
                            guard.observe_transition(before, episode.actions[updated_to], after)
                            updates += 1
                        except ValueError:
                            continue
            horizon = model.config.horizon
            measured = episode.history(end, model.config.history_steps)
            true_measured = replace(measured, robot=episode.truth_robot[end + 1 - model.config.history_steps:end + 1],
                                    environment=episode.truth_environment[end + 1 - model.config.history_steps:end + 1])
            future = slice(end + 1, end + horizon + 1)
            oracle = PredictionTrace(episode.truth_robot[future], episode.truth_environment[future],
                                     np.ones_like(episode.truth_robot[future]), np.ones_like(episode.truth_environment[future]), "truth-only-for-scoring", PERIOD)
            truth_calibration = Calibration("truth-only-for-scoring", horizon, 1, 0.1, 0.0, tuple(f"test-{index}" for index in range(9)))
            true_steps = check_steps(true_measured, oracle, replace(scoring_geometry, observation_error_m=0), truth_calibration)
            true_first = next((decision.step_index for decision in true_steps if decision.label == SafetyLabel.RISK), None)
            stationary = PredictionTrace(np.repeat(true_measured.robot[-1][None], 1, axis=0),
                                         np.repeat(true_measured.environment[-1][None], 1, axis=0),
                                         np.ones_like(true_measured.robot[-1][None]), np.ones_like(true_measured.environment[-1][None]),
                                         "truth-only-for-scoring", PERIOD)
            currently_safe = check_steps(true_measured, stationary, replace(scoring_geometry, observation_error_m=0), truth_calibration)[0].label == SafetyLabel.SAFE
            controls = episode.actions[end:end + horizon]
            chunk = ActionChunk(controls, model.action_spec, float(measured.times[-1]), "scripted-candidate")
            report = guard.inspect(chunk, measured, checked_at=float(measured.times[-1]))
            totals["windows"] += 1
            scenario_count["windows"] += 1
            risky = true_first is not None
            predicted = report.first_risk_step is not None
            warning = report.first_blocked_step is not None
            if currently_safe:
                anticipatory["currently_safe_windows"] += 1
                anticipatory["future_risky_windows"] += int(risky)
                anticipatory["risk_hits"] += int(risky and predicted)
                anticipatory["risk_hits_before_true_step"] += int(risky and predicted and report.first_risk_step <= true_first)
                anticipatory["unsafe_prefix_windows"] += int(risky and report.safe_prefix_steps > true_first)
                anticipatory["safe_windows"] += int(not risky)
                anticipatory["false_alarms"] += int(not risky and predicted)
                if risky and predicted:
                    lead_times.append((true_first + 1) * PERIOD)
                    step_errors.append(abs(report.first_risk_step - true_first))
            totals["risky_windows"] += int(risky)
            totals["safe_windows"] += int(not risky)
            totals["nominal_risk_hits"] += int(risky and predicted)
            totals["nominal_false_alarms"] += int(not risky and predicted)
            totals["any_warning_hits"] += int(risky and warning)
            totals["unsafe_accepted_as_all_safe"] += int(risky and not warning)
            totals["all_safe_windows"] += int(not warning)
            totals["unknown_windows"] += int(any(decision.label == SafetyLabel.UNKNOWN for decision in report.decisions))
            totals["unavailable_tracks"] += int(not measured.valid.all())
            scenario_count["risky"] += int(risky)
            scenario_count["risk_hits"] += int(risky and predicted)
            scenario_count["warnings"] += int(risky and warning)
            if report.trace is not None:
                trace = report.trace
                robot_error = np.linalg.norm(trace.robot_mean[:, :3] - episode.truth_robot[future, :3], axis=-1)
                object_error = np.linalg.norm(trace.environment_mean[:, :, :3] - episode.truth_environment[future, :, :3], axis=-1)
                errors_robot.extend(robot_error.tolist())
                errors_object.extend(object_error.ravel().tolist())
                end_robot.append(float(robot_error[-1]))
                end_object.append(float(object_error[-1].mean()))
                velocity_robot.extend(np.linalg.norm(trace.robot_mean[:, 3:6] - episode.truth_robot[future, 3:6], axis=-1).tolist())
                velocity_object.extend(np.linalg.norm(trace.environment_mean[:, :, 3:6] - episode.truth_environment[future, :, 3:6], axis=-1).ravel().tolist())
            timings.append(report.elapsed_s * 1000)
            details.append({"episode": episode_index, "scenario": scenario, "state_index": end,
                            "currently_safe": currently_safe,
                            "true_first_risk_step": true_first, "report": report.as_dict(),
                            "robot_prediction": report.trace.robot_mean[:, :6].tolist() if report.trace is not None else None,
                            "object_prediction": report.trace.environment_mean[:, :, :6].tolist() if report.trace is not None else None})
    def average(values: list) -> float | None:
        return float(np.mean(values)) if values else None
    result = {**totals, "robot_ade_m": average(errors_robot), "object_ade_m": average(errors_object),
              "robot_fde_m": average(end_robot), "object_fde_m": average(end_object),
              "robot_velocity_error_mps": average(velocity_robot), "object_velocity_error_mps": average(velocity_object),
              "nominal_risk_recall": totals["nominal_risk_hits"] / max(totals["risky_windows"], 1),
              "nominal_false_alarm_rate": totals["nominal_false_alarms"] / max(totals["safe_windows"], 1),
              "warning_recall_including_unknown": totals["any_warning_hits"] / max(totals["risky_windows"], 1),
              "all_safe_fraction": totals["all_safe_windows"] / max(totals["windows"], 1),
              "latency_p50_ms": float(np.quantile(timings, 0.5)), "latency_p95_ms": float(np.quantile(timings, 0.95)),
              "scenarios": scenario_metrics, "calibration_multiplier": calibration.multiplier,
              "calibration_margin_error_m": calibration.margin_error_m,
              "window_stride": stride, "horizon_s": model.config.horizon * PERIOD}
    result["anticipatory"] = {**anticipatory, "risk_recall": anticipatory["risk_hits"] / max(anticipatory["future_risky_windows"], 1),
                              "false_alarm_rate": anticipatory["false_alarms"] / max(anticipatory["safe_windows"], 1),
                              "risk_step_absolute_error": average(step_errors), "true_risk_lead_s_when_detected": average(lead_times)}
    result["online_updates"] = updates
    return {"summary": result, "details": details}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-episodes", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--density", type=float, default=1.0)
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--kinematic", action="store_true")
    parser.add_argument("--reuse-model", action="store_true")
    parser.add_argument("--residual-scales", action="store_true")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--fresh-final", action="store_true")
    parser.add_argument("--margin-calibration", action="store_true")
    parser.add_argument("--online-label", default="")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    args.output.mkdir(parents=True, exist_ok=True)
    training = collect_split(args.output, "train", args.train_episodes, 1000, args.density)
    validation = collect_split(args.output, "validation", 12, 2000, args.density)
    calibration_episodes = collect_split(args.output, "calibration", 12, 3000, args.density)
    testing = collect_split(args.output, "test", 18, 4000, args.density)
    require_disjoint(training, validation, calibration_episodes, testing)
    config = ModelConfig(training[0].robot.shape[1], 12, 2, ACTION_IDENTITY, PERIOD, training[0].source, training[0].frame,
                         history_steps=6, horizon=12, hidden_dim=64, robot_prediction_dim=6,
                         object_prediction_dim=6, kinematic_prior=args.kinematic)
    model_path = args.output / f"{args.name}.pt"
    if args.reuse_model:
        model = load_model(model_path)
        config, losses, training_time = model.config, [], 0.0
        training_record = args.output / f"{args.name}-training.json"
        if training_record.exists():
            recorded = json.loads(training_record.read_text())
            losses, training_time = recorded["losses"], recorded["training_s"]
    else:
        model = CoupledDynamics(config)
        started = time.perf_counter()
        losses = fit(model, training, epochs=args.epochs, batch_size=64)
        training_time = time.perf_counter() - started
        model.selection_groups = tuple(episode.group for episode in validation)
        if args.residual_scales:
            fit_error_scales(model, training)
        (args.output / f"{args.name}-training.json").write_text(json.dumps({"losses": losses, "training_s": training_time}), encoding="utf-8")
        print(json.dumps({"fit_done": args.name, "first_loss": losses[0], "last_loss": losses[-1], "training_s": training_time}), flush=True)
    calibration = calibrate_margins(model, calibration_episodes, args.output) if args.margin_calibration else calibrate(model, calibration_episodes)
    artifact_name = args.name + ("-margin" if args.margin_calibration else "") + ("-online" if args.online else "")
    if args.online_label:
        artifact_name += "-" + args.online_label
    save_model(model, model_path)
    calibration.save(args.output / f"{artifact_name}-calibration.json")
    validation_results = evaluate_effect(model, calibration, validation, args.output, subset="validation", online=args.online)
    testing_results = evaluate_effect(model, calibration, testing, args.output, online=args.online)
    final_results = None
    if args.fresh_final:
        final_episodes = collect_split(args.output, "final", 18, 5000, args.density)
        require_disjoint(training, validation, calibration_episodes, testing, final_episodes)
        final_results = evaluate_effect(model, calibration, final_episodes, args.output, subset="final", online=args.online)
    payload = {"name": args.name, "config": asdict(config), "parameters": sum(parameter.numel() for parameter in model.parameters()),
               "losses": losses, "training_s": training_time, "validation": validation_results["summary"],
               "test": testing_results["summary"], "data_counts": {"train": len(training), "validation": 12, "calibration": 12, "test": 18},
               "limitations": ["MuJoCo sphere mobile dynamics, not pi05 or full car", "approximate L1 pattern and assumed material/noise",
                               "translation-only LiDAR-inertial estimation, not validated 6DoF SLAM",
                               "ground drops sensed online; water semantics not recognized",
                               "open-loop predictive evaluation; no controller gating"]}
    payload["calibration_scope"] = calibration.scope
    payload["calibration_margin_error_m"] = calibration.margin_error_m
    if final_results is not None:
        payload["final"] = final_results["summary"]
        (args.output / f"{artifact_name}-final-predictions.json").write_text(json.dumps(final_results["details"]), encoding="utf-8")
    (args.output / f"{artifact_name}-metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (args.output / f"{artifact_name}-predictions.json").write_text(json.dumps(testing_results["details"]), encoding="utf-8")
    print(json.dumps(payload), flush=True)


if __name__ == "__main__":
    main()
