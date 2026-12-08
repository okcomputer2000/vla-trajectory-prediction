"""Train and score position trajectories around observable changes in motion."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .contact_trajectories import (
    FALLING, LANDING, REBOUNDING, SUPPORTED, ContactDynamics, MotionState,
    ballistic, forecast_trajectories,
)
from .support_switching import GRAVITY, STEP_S
from .support_switching_study import (
    CAMERA, CAMERA_AGE_S, CAMERA_DELIVERY_S, PHYSICS_S, RAYS, VERTICAL, simulate,
)


HORIZON = 4
PROTOCOL = "contact-trajectories-v3"
METHODS = ("kinematic", "single_branch", "markov_mean", "most_likely_branch", "closest_branch")


def reconstruct(depth):
    """Recover support surfaces and the observed object's rear/top landmarks."""
    points = CAMERA + depth.reshape(len(depth), -1, 1) * RAYS
    side = np.abs(VERTICAL.ravel()) > .10
    first = points[0, side]
    upper = float(np.nanmedian(first[np.abs(first[:, 2]) < .02, 2]))
    edge = float(np.quantile(first[np.abs(first[:, 2] - upper) < .008, 0], .995))
    floor_points = first[(first[:, 0] > edge + .03) & (first[:, 2] < upper - .085)]
    if len(floor_points) < 40:
        raise ValueError("Lower support surface is missing from the depth image")
    floor = float(np.median(floor_points[:, 2]))
    positions = np.full((len(depth), 2), np.nan)
    for index, frame in enumerate(points):
        lateral = np.abs(frame[:, 1])
        roi = (lateral > .025) & (lateral < .043)
        above_table = frame[:, 2] > upper + .035
        above_floor = (frame[:, 0] > edge + .008) & (frame[:, 2] > floor + .035)
        body = frame[roi & (above_table | above_floor)]
        if len(body) >= 12:
            positions[index] = [np.quantile(body[:, 0], .035), np.quantile(body[:, 2], .80)]
    height = positions[0, 1] - upper
    return positions, edge, upper, floor + height


def estimate_state(positions, index, support_top, landing_top):
    recent = positions[max(0, index - 2):index + 1]
    if len(recent) < 3 or not np.isfinite(recent).all():
        return None
    current = recent[-1]
    one_step = (recent[-1] - recent[-2]) / STEP_S
    two_steps = (recent[-1] - recent[0]) / (2 * STEP_S)
    vx = float(np.clip(.7 * one_step[0] + .3 * two_steps[0], -.15, 1.2))
    if abs(current[1] - support_top) < .009 and one_step[1] > -.35:
        return MotionState(float(current[0] + CAMERA_AGE_S * vx), float(support_top), vx, 0., SUPPORTED)
    if current[1] <= landing_top + .010 and one_step[1] > -.6:
        return MotionState(float(current[0] + CAMERA_AGE_S * vx), float(landing_top), vx, 0., LANDING)
    crossed_impact = np.min(recent[:-1, 1]) < landing_top + .015 and one_step[1] > .10
    vz = float(np.clip(one_step[1] - .5 * STEP_S * GRAVITY, -3.2, 1.8))
    if crossed_impact:
        vz = max(float(one_step[1]), .10)
    mode = REBOUNDING if vz > .08 else FALLING
    return MotionState(float(current[0] + CAMERA_AGE_S * vx),
                       float(current[1] + CAMERA_AGE_S * vz - .5 * GRAVITY * CAMERA_AGE_S**2),
                       vx, vz - CAMERA_AGE_S * GRAVITY, mode)


def audit_record(depth, encoder, commands, labels, observation):
    position, edge, upper, landing = observation
    count = len(commands)
    dense = labels["dense"]
    decision = np.arange(1, count + 1) * STEP_S
    capture = decision - CAMERA_AGE_S
    assert len(encoder) == len(depth) == count
    assert np.all(capture + CAMERA_DELIVERY_S <= decision)
    assert np.allclose(np.diff(dense[:, 0]), .002, atol=1e-8)
    decision_indices = np.rint(decision / .002).astype(int) - 1
    np.testing.assert_allclose(dense[decision_indices, 1:3], labels["decision_position"][:count])
    if not np.isfinite([edge, upper, landing]).all() or not np.isfinite(position[0]).all():
        raise ValueError("Cannot reconstruct the initially visible body and supports")
    loss, impact = labels["loss_at"], labels["impact_at"]
    if impact is not None and (loss is None or not 0. < loss < impact <= dense[-1, 0]):
        raise ValueError("Invalid loss-of-support/impact event ordering")
    free_acceleration_error = []
    rebound_height = None
    if impact is not None:
        free = (dense[:, 0] >= loss + .012) & (dense[:, 0] <= impact - .006)
        free &= ~dense[:, 5:].any(axis=1)
        continuous = free[1:] & free[:-1]
        free_acceleration_error = np.abs(np.diff(dense[:, 4])[continuous] / .002 + GRAVITY)
        if len(free_acceleration_error) < 10 or np.max(free_acceleration_error) > .02:
            raise ValueError("Free flight does not match unforced gravity")
        touchdown = dense[np.argmin(abs(dense[:, 0] - impact))]
        if abs(touchdown[2] - (labels["ground_height"] + labels["object_height"])) > .015:
            raise ValueError("Impact position does not meet the lower support")
        following = dense[(dense[:, 0] >= impact + .012) & (dense[:, 0] <= impact + .10)]
        rebound_height = float(np.max(following[:, 2]) - (labels["ground_height"] + labels["object_height"]))
    return {
        "edge_error_m": abs(edge - labels["edge"]),
        "landing_height_error_m": abs(landing - labels["ground_height"] - labels["object_height"]),
        "max_free_acceleration_error_mps2": float(max(free_acceleration_error, default=0.)),
        "observed_frames": int(np.isfinite(position).all(axis=1).sum()),
        "rebound_above_5mm": rebound_height > .005 if rebound_height is not None else None,
    }


def fit_dynamics(training):
    restitution, horizontal, rebound, supported_deceleration, edge_errors = [], [], [], [], []
    for encoder, commands, truth, observation in training:
        positions, edge, _, _ = observation
        dense = truth["dense"]
        loss_at, impact_at = truth["loss_at"], truth["impact_at"]
        if loss_at is not None:
            edge_errors.append(abs(edge - dense[np.argmin(abs(dense[:, 0] - loss_at)), 1]))
        if impact_at is not None:
            before = dense[(dense[:, 0] >= impact_at - .012) & (dense[:, 0] < impact_at)]
            after = dense[(dense[:, 0] >= impact_at) & (dense[:, 0] <= impact_at + .034)]
            restitution.append(float(np.clip(after[:, 4].max() / max(-before[-1, 4], .01), 0., .85)))
            following = dense[(dense[:, 0] >= impact_at + .012) & (dense[:, 0] <= impact_at + .10)]
            rebound.append(following[:, 2].max() > truth["ground_height"] + truth["object_height"] + .005)
            horizontal.append(float(np.clip(after[min(8, len(after) - 1), 3] / max(before[-1, 3], .02), 0., 1.)))
        for index in range(2, len(commands) - 1):
            start = quantized_state(dense, (index + 1) * STEP_S)
            end = quantized_state(dense, (index + 2) * STEP_S)
            if (commands[index] <= 0. and positions[index, 0] - encoder[index] > .015
                    and (loss_at is None or end[0] < loss_at) and start[3] > end[3] > .03):
                supported_deceleration.append((start[3] - end[3]) / STEP_S)
    if len(restitution) < 5:
        raise ValueError("Too few training impacts for the rebound model")
    restitution = np.asarray(restitution)
    rebounds = np.asarray(rebound)
    if rebounds.all() or not rebounds.any():
        raise ValueError("Training requires both rebound and settling impacts")
    deccel = float(np.median(supported_deceleration)) if supported_deceleration else 3.
    return ContactDynamics(
        float(np.clip(deccel, .3, 7.)),
        float(np.median(restitution[rebounds])) if rebounds.any() else 0.,
        float(np.median(horizontal)),
        float((rebounds.sum() + .5) / (len(rebounds) + 1)),
        float(np.clip(np.quantile(edge_errors, .90) + .006, .010, .035)),
    )


def quantized_state(dense, time):
    return dense[round(time / PHYSICS_S) - 1]


def run_replay(encoder, commands, truth, observation, dynamics):
    observations, edge, _, landing = observation
    support_top = observations[0, 1]
    windows = len(commands) - HORIZON + 1
    errors = np.full((windows, len(METHODS), HORIZON), np.nan)
    branch_count = np.zeros(windows, dtype=int)
    phases = np.empty((windows, HORIZON), dtype=np.int8)
    forecasts = np.full((windows, len(METHODS), HORIZON, 2), np.nan)
    times = (1 + np.arange(windows)) * STEP_S
    estimates = []
    latency = []
    impact_branch_count = 0
    for index, decision in enumerate(times):
        future_times = decision + np.arange(1, HORIZON + 1) * STEP_S
        loss = truth["loss_at"] if truth["loss_at"] is not None else np.inf
        impact = truth["impact_at"] if truth["impact_at"] is not None else np.inf
        phases[index] = np.where(future_times < loss, 0, np.where(
            future_times < impact, np.where(decision < loss, 1, 2), np.where(decision < impact, 3, 4)))
        initial = estimate_state(observations, index, support_top, landing)
        if initial is None:
            continue
        command = commands[index:index + HORIZON]
        started = perf_counter()
        pusher, paths = forecast_trajectories(initial, encoder[index], command, edge, landing, dynamics)
        latency.append((perf_counter() - started) * 1000)
        _, nominal = forecast_trajectories(initial, encoder[index], command, edge, landing, dynamics, split=False)
        trajectories = np.array([[[state.x, state.z, state.vx, state.vz, state.mode]
                                  for state in path.states[1:]] for path in paths])
        weights = np.array([path.weight for path in paths])
        np.testing.assert_allclose(weights.sum(), 1., atol=1e-12)
        branch_count[index] = len(paths)
        if np.any(trajectories[:, :, -1] == REBOUNDING) and np.any(trajectories[:, :, -1] == LANDING):
            impact_branch_count += 1
        estimates.append((index, weights, trajectories, pusher))
        kinematic = [ballistic(initial, step * STEP_S) if initial.mode in (FALLING, REBOUNDING)
                     else MotionState(initial.x + initial.vx * step * STEP_S, initial.z,
                                      initial.vx, 0., initial.mode)
                     for step in range(1, HORIZON + 1)]
        forecasts[index, 0] = [[state.x, state.z] for state in kinematic]
        forecasts[index, 1] = [[state.x, state.z] for state in nominal[0].states[1:]]
        forecasts[index, 2] = np.einsum("p,phc->hc", weights, trajectories[:, :, :2])
        forecasts[index, 3] = trajectories[weights.argmax(), :, :2]
        target = truth["decision_position"][index + 1:index + HORIZON + 1]
        closest = np.argmin(np.linalg.norm(trajectories[:, :, :2] - target, axis=-1).mean(axis=-1))
        forecasts[index, 4] = trajectories[closest, :, :2]
        errors[index] = np.linalg.norm(forecasts[index] - target, axis=-1)
    return errors, phases, forecasts, branch_count, estimates, latency, impact_branch_count


def summarize(records):
    errors = np.concatenate([entry[0] for entry in records])
    phases = np.concatenate([entry[1] for entry in records])
    valid = np.isfinite(errors[:, 0])
    labels = ("supported", "crosses_edge", "free_flight", "crosses_impact", "after_impact")
    result = {}
    for phase_index, label in enumerate(labels):
        result[label] = {}
        for step in range(HORIZON):
            group = phases[:, step] == phase_index
            usable = group & valid[:, step]
            result[label][str(round((step + 1) * STEP_S * 1000))] = dict(
                available=int(usable.sum()), total=int(group.sum()),
                p95_cm=dict(zip(METHODS, (100 * np.quantile(errors[usable, :, step], .95, axis=0)).tolist()))
                if usable.any() else None,
            )
    return result


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def main(output, smoke):
    output.mkdir(parents=True, exist_ok=False)
    splits = {"train": range(28100, 28108 if smoke else 28132),
              "test": range(28200, 28206 if smoke else 28220)}
    write_json(output / "protocol.json", dict(version=PROTOCOL, smoke=smoke, horizon=HORIZON, step_s=STEP_S,
               splits={name: list(families) for name, families in splits.items()}, variants=["long", "coast"],
               out_of_range="odd test families use shifted edge, friction and lower support height ranges",
               observation_axes=["rear_x", "top_z"],
               offline_dense_channels=["time_s", "rear_x", "top_z", "vx", "vz",
                                       "table_contact", "pusher_contact", "ground_contact"]))
    records = {split: [] for split in splits}
    audits = {}
    for split, families in splits.items():
        for family in families:
            for variant in ("long", "coast"):
                name = f"{family}_{variant}"
                depth, encoder, commands, truth = simulate(
                    family, variant, split == "test" and family % 2 == 1, impact_scene=True)
                observation = reconstruct(depth)
                audits[name] = audit_record(depth, encoder, commands, truth, observation)
                decision = (1 + np.arange(len(commands))) * STEP_S
                np.savez_compressed(output / (name + "_sensors.npz"), depth=depth, encoder=encoder,
                                    commands=commands, decision_s=decision, capture_s=decision - CAMERA_AGE_S,
                                    delivery_s=decision - CAMERA_AGE_S + CAMERA_DELIVERY_S)
                np.savez_compressed(output / (name + "_labels.npz"), **{
                    key: value if value is not None else np.nan for key, value in truth.items()
                })
                records[split].append((name, encoder, commands, truth, observation))
        print(split, len(records[split]), flush=True)
    write_json(output / "audit.json", audits)
    dynamics = fit_dynamics([record[1:] for record in records["train"]])
    write_json(output / "dynamics.json", asdict(dynamics))
    results = []
    for name, encoder, commands, truth, observation in records["test"]:
        result = run_replay(encoder, commands, truth, observation, dynamics)
        errors, phases, forecasts, branch_count, estimates, _, _ = result
        packed = {f"window_{index}": np.column_stack((weights, paths.reshape(len(paths), -1)))
                  for index, weights, paths, _ in estimates}
        pusher = np.full((len(branch_count), HORIZON), np.nan)
        for index, _, _, prediction in estimates:
            pusher[index] = prediction
        np.savez_compressed(output / (name + "_predictions.npz"), errors=errors, phases=phases,
                            forecasts=forecasts, branch_count=branch_count, pusher=pusher, **packed)
        results.append(result)
    latencies = np.concatenate([value[5] for value in results])
    branch_counts = np.concatenate([value[3] for value in results])
    summary = dict(
        train_recordings=len(records["train"]), test_recordings=len(records["test"]),
        test_impacts=sum(record[3]["impact_at"] is not None for record in records["test"]),
        train_rebounds=sum(audits[record[0]]["rebound_above_5mm"] is True for record in records["train"]),
        train_settling=sum(audits[record[0]]["rebound_above_5mm"] is False for record in records["train"]),
        test_rebounds=sum(audits[record[0]]["rebound_above_5mm"] is True for record in records["test"]),
        test_settling=sum(audits[record[0]]["rebound_above_5mm"] is False for record in records["test"]),
        impact_branch_windows=sum(value[6] for value in results),
        position=summarize(results), inference_p95_ms=float(np.quantile(latencies, .95)),
        single_path_windows=int((branch_counts == 1).sum()), multi_path_windows=int((branch_counts > 1).sum()),
    )
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.output, args.smoke)
