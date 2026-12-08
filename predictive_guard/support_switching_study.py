"""Offline comparison of mode switching before MuJoCo workbench drops."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
from scipy.stats import rankdata

from .support_switching import (ModeEstimate, STEP_S, fit_dependent_transitions, fit_fixed_transitions,
                                forecast, transition_features)


PHYSICS_S = .002
CAMERA_AGE_S = .010
CAMERA_DELIVERY_S = .008
HORIZON = 4
WINDOWS = 34
PROTOCOL = "workbench-support-switching-v3"
CAMERA = np.array([-.10, -.01, 1.35])
HORIZONTAL, VERTICAL = np.meshgrid(np.linspace(-.48, .38, 180), np.linspace(-.22, .22, 27))
RAYS = np.column_stack((HORIZONTAL.ravel(), VERTICAL.ravel(), np.zeros(HORIZONTAL.size))) - CAMERA
RAYS /= np.linalg.norm(RAYS, axis=1, keepdims=True)


@dataclass
class Observations:
    times: np.ndarray
    captured_at: np.ndarray
    position: np.ndarray
    pusher: np.ndarray
    commands: np.ndarray
    edge: float


@dataclass
class Labels:
    loss_at: float | None
    modes: np.ndarray
    future: np.ndarray


def depth_snapshot(model, data, random):
    ranges = np.empty(len(RAYS))
    ids = np.empty(len(RAYS), dtype=np.int32)
    mujoco.mj_multiRay(model, data, CAMERA, RAYS.ravel(), None, 1, -1, ids, ranges, len(RAYS), 2.)
    valid = (ranges > 0) & (random.random(len(RAYS)) > .025)
    depth = np.full(len(RAYS), np.nan, dtype=np.float32)
    depth[valid] = ranges[valid] + random.normal(0., .0018, valid.sum())
    return depth.reshape(HORIZONTAL.shape)


def extract_observations(depth, encoder, commands):
    """Estimate the fixed edge from depth and track the top of the moving body."""
    projected = CAMERA + depth.reshape(len(depth), -1, 1) * RAYS
    side = np.abs(VERTICAL.ravel()) > .10
    edge_candidates = projected[0, side]
    near_table = edge_candidates[np.abs(edge_candidates[:, 2]) < .025]
    top_height = np.median(near_table[:, 2])
    top = np.abs(edge_candidates[:, 2] - top_height) < .007
    if top.sum() < 40:
        raise ValueError("The support surface was not visible in the first capture")
    edge = float(np.quantile(edge_candidates[top, 0], .995))
    positions = np.full((len(depth), 2), np.nan)
    for index, points in enumerate(projected):
        support_side = points[:, 0] > edge + .005
        discernible_top = (points[:, 2] > top_height + .040) | (
            support_side & (points[:, 2] > top_height - .20))
        lateral = np.abs(points[:, 1])
        clear_pusher = (lateral > .025) & (lateral < .043)
        body = points[discernible_top & clear_pusher]
        if len(body) >= 12:
            positions[index] = [np.quantile(body[:, 0], .045) - edge, np.quantile(body[:, 2], .70)]
    captured_at = np.arange(len(depth)) * STEP_S + STEP_S - CAMERA_AGE_S
    return Observations(captured_at + CAMERA_AGE_S, captured_at, positions,
                        encoder - edge, commands, edge)


def simulate(family, variant, out_of_range, *, impact_scene=False):
    """Generate camera ranges, encoder deliveries and offline truth on distinct clocks."""
    random = np.random.default_rng(family)
    sensor_random = np.random.default_rng(np.random.SeedSequence([family, 1]))
    edge = random.uniform(.10, .23) if out_of_range else random.uniform(.025, .155)
    half_width = random.uniform(.027, .061)
    half_height = random.uniform(.036, .055)
    friction = random.uniform(.08, .21) if out_of_range else random.uniform(.21, .51)
    rear = edge - random.uniform(.11, .31)
    pusher_front = rear - random.uniform(.025, .085)
    width = edge + .48
    mass = random.uniform(.14, .44)
    ground_height = -.30
    ground_solver = ""
    if impact_scene:
        contact_random = np.random.default_rng(np.random.SeedSequence([family, 2]))
        ground_height = -contact_random.uniform(.24, .34) if out_of_range else -contact_random.uniform(.16, .285)
        damping_range = (.20, .50) if family % 4 < 2 else (1.3, 2.8)
        damping = contact_random.uniform(*damping_range)
        ground_solver = f'priority="1" solref=".012 {damping}" friction="{contact_random.uniform(.18, .7)} .005 .0001"'
    commands = np.zeros(WINDOWS)
    command = random.uniform(.26, .71)
    push_start = int(random.integers(3, 11))
    push_duration = int(random.integers(5, 20))
    if variant == "short":
        push_duration = max(2, push_duration - int(random.integers(3, 10)))
    if variant == "coast":
        push_duration = 0
    commands[push_start:push_start + push_duration] = command

    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <option timestep="{PHYSICS_S}" solver="Newton"/>
          <worldbody>
            <geom name="ground" type="plane" pos="0 0 {ground_height}" size="1 1 .1" {ground_solver}/>
            <geom name="support" type="box" pos="{edge-width/2} 0 -.05"
                  size="{width/2} .24 .05" friction="{friction} .005 .0001"/>
            <body name="load" pos="{rear+half_width} 0 {half_height}">
              <joint type="slide" axis="1 0 0"/>
              <joint type="slide" axis="0 0 1"/>
              <geom name="load" type="box" size="{half_width} .047 {half_height}" mass="{mass}"
                    friction="{friction} .005 .0001"/>
            </body>
            <body name="pusher" pos="{pusher_front-.02} 0 .060">
              <joint name="push_axis" type="slide" axis="1 0 0" damping=".2"/>
              <geom name="pusher" type="box" size=".02 .018 .032"
                    condim="1" mass=".5"/>
            </body>
          </worldbody>
          <actuator>
            <velocity joint="push_axis" kv="100" forcerange="-70 70"/>
          </actuator>
        </mujoco>
    """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    support_pair = {model.geom("load").id, model.geom("support").id}
    ground_pair = {model.geom("load").id, model.geom("ground").id}
    pusher_pair = {model.geom("load").id, model.geom("pusher").id}
    initial_noise = sensor_random.normal(0., .001)
    camera, encoder, original_positions, velocities, supported = [], [], [], [], []
    loss_at = None
    impact_at = None
    dense = []
    observed_support = False
    ticks_per_step = round(STEP_S / PHYSICS_S)
    capture_offset = round(CAMERA_AGE_S / PHYSICS_S)
    for tick in range(1, (WINDOWS + HORIZON) * ticks_per_step + 1):
        step_index = (tick - 1) // ticks_per_step - 1
        data.ctrl[0] = commands[step_index] if 0 <= step_index < len(commands) else 0.
        mujoco.mj_step(model, data)
        pairs = [{contact.geom1, contact.geom2} for contact in data.contact]
        has_support = support_pair in pairs
        if (observed_support and not has_support and loss_at is None
                and data.qvel[1] < -.035 and data.qpos[1] < -.001):
            if abs(rear + data.qpos[0] - edge) > .025:
                raise ValueError(f"Loss of support away from the edge in family {family}")
            loss_at = tick * PHYSICS_S
        observed_support |= has_support
        if impact_scene:
            if impact_at is None and ground_pair in pairs:
                impact_at = tick * PHYSICS_S
            dense.append([tick * PHYSICS_S, rear + data.qpos[0], 2 * half_height + data.qpos[1],
                          data.qvel[0], data.qvel[1], has_support, pusher_pair in pairs, ground_pair in pairs])
        if (tick + capture_offset) % ticks_per_step == 0 and len(camera) < WINDOWS:
            camera.append(depth_snapshot(model, data, sensor_random))
        if tick % ticks_per_step == 0:
            if len(encoder) < WINDOWS:
                encoder.append(pusher_front + data.qpos[2] + initial_noise + sensor_random.normal(0., .0008))
                supported.append(loss_at is None)
                velocities.append(float(data.qvel[0]))
            original_positions.append([rear + data.qpos[0], 2 * half_height + data.qpos[1]])

    camera, encoder = np.array(camera), np.array(encoder)
    if impact_scene:
        return camera, encoder, commands, dict(
            dense=np.asarray(dense), decision_position=np.asarray(original_positions),
            loss_at=loss_at, impact_at=impact_at, edge=edge, ground_height=ground_height,
            object_height=2 * half_height,
        )
    observations = extract_observations(camera, encoder, commands)
    modes = np.where(supported, np.where(np.abs(velocities) > .07, 1, 0), 2)
    future = np.array(original_positions)
    future[:, 0] -= observations.edge
    labels = Labels(loss_at, modes, future)
    return observations, labels, camera, encoder


def filter_step(estimate, transition, observations, index):
    measurement = observations.position[index]
    if not np.isfinite(measurement).all():
        return None
    if estimate is None:
        return ModeEstimate.initialize(measurement)
    return estimate.predict(transition, observations.pusher[index - 1],
                            observations.commands[index - 1]).observe(measurement)


def training_examples(observations, labels, fixed):
    estimate = None
    sources, targets, features = [], [], []
    for index, (source, target) in enumerate(zip(labels.modes[:-1], labels.modes[1:])):
        estimate = filter_step(estimate, fixed, observations, index)
        if estimate is not None and source != 2:
            sources.append(source)
            targets.append(target)
            features.append(transition_features(estimate.means[source], observations.pusher[index],
                                                observations.commands[index]))
    return np.array(sources), np.array(targets), np.array(features)


def replay(observations, transitions):
    """Read only simulated sensor observations and issued actions."""
    count = len(observations.times)
    risk = np.full((count, len(transitions), HORIZON), np.nan)
    positions = np.full((*risk.shape, 3, 2), np.nan)
    weights = np.full((*risk.shape, 3), np.nan)
    timings = np.full((count, len(transitions)), np.nan)
    crossing = np.full((count, HORIZON), np.nan)
    detected = np.zeros(count, dtype=bool)
    estimates = [None] * len(transitions)
    first_height = None
    for index, measurement in enumerate(observations.position):
        if index + HORIZON > count:
            break
        measured = np.all(np.isfinite(measurement))
        if first_height is None and measured:
            first_height = measurement[1]
        detected[index] = measured and first_height is not None and measurement[1] < first_height - .016
        if not measured:
            estimates = [None] * len(transitions)
            continue
        commands = observations.commands[index:index + HORIZON]
        pusher = observations.pusher[index]
        for method, transition in enumerate(transitions):
            started = perf_counter()
            estimates[method] = filter_step(estimates[method], transition, observations, index)
            probabilities, hypothesis = forecast(estimates[method], transition, pusher, commands)
            timings[index, method] = (perf_counter() - started) * 1000
            risk[index, method] = probabilities[:, 2]
            positions[index, method] = hypothesis
            weights[index, method] = probabilities
        if index >= 2 and np.isfinite(observations.position[index - 2, 0]):
            speed = max(0., (measurement[0] - observations.position[index - 2, 0]) / (2 * STEP_S))
            pushed = pusher + np.cumsum(commands) * STEP_S
            free = measurement[0] + speed * np.arange(1, HORIZON + 1) * STEP_S
            crossing[index] = np.maximum.accumulate(np.maximum(free, pushed))
    return risk, positions, weights, timings, crossing, detected


def record_scores(observations, labels, predictions):
    risk, positions, weights, timings, crossing, detected = predictions
    end = observations.times[:, None] + STEP_S * np.arange(1, HORIZON + 1)
    loss_at = float("inf") if labels.loss_at is None else labels.loss_at
    before = (observations.times < loss_at) & (np.arange(len(observations.times)) + HORIZON <= len(observations.times))
    target = ((end >= loss_at) & before[:, None])
    available = before & np.isfinite(crossing[:, -1])
    truth = labels.future[np.arange(len(before))[:, None] + np.arange(1, HORIZON + 1)]
    expected_position = np.einsum("nhsm,nhs->nhm", positions[:, 0], weights[:, 0])
    dependent_position = np.einsum("nhsm,nhs->nhm", positions[:, 1], weights[:, 1])
    errors = np.linalg.norm(np.stack((expected_position, dependent_position), axis=1)
                            - truth[:, None], axis=-1)
    return dict(times=observations.times, eligible=before, valid=available,
                target=target, risk=np.concatenate((risk, crossing[:, None, :]), axis=1),
                timings=timings, errors=errors, loss_at=labels.loss_at, detected=detected)


def threshold_at_fpr(rows, index, maximum_fpr):
    negatives = np.concatenate([row["risk"][row["valid"] & ~row["target"][:, -1], index, -1]
                                for row in rows])
    if len(negatives) == 0:
        raise ValueError("Development set has no negative windows")
    ordered = np.sort(negatives)[::-1]
    allowed = int(maximum_fpr * len(ordered))
    return float(np.nextafter(ordered[allowed], np.inf))


def score_method(rows, method, threshold):
    eligible = np.concatenate([row["eligible"] for row in rows])
    valid = np.concatenate([row["valid"] for row in rows])
    target = np.concatenate([row["target"][:, -1] for row in rows])
    values = np.concatenate([row["risk"][:, method, -1] for row in rows])
    scores, events = values[valid], target[valid]
    warnings = valid & (values >= threshold)
    positives = events.sum()
    negatives = (~events).sum()
    auc = (rankdata(scores)[events].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    leads = []
    detection_leads = []
    drop_episodes = 0
    no_drop_alerts = 0
    for row in rows:
        alerted = row["valid"] & (row["risk"][:, method, -1] >= threshold)
        if row["loss_at"] is None:
            no_drop_alerts += int(alerted.any())
            continue
        drop_episodes += 1
        true_alerts = alerted & row["target"][:, -1]
        detection = row["times"][row["detected"] & (row["times"] >= row["loss_at"])]
        if true_alerts.any():
            leads.append(float((row["loss_at"] - row["times"][true_alerts][0]) * 1000))
            if len(detection):
                detection_leads.append(float((detection[0] - row["times"][true_alerts][0]) * 1000))
    result = dict(threshold=threshold, auc=float(auc), valid_windows=int(valid.sum()),
                  eligible_windows=int(eligible.sum()), positive_windows=int(positives),
                  window_recall=float((warnings & target).sum() / (eligible & target).sum()),
                  window_fpr=float((warnings & ~target).sum() / negatives),
                  drop_episodes=drop_episodes, warned_drop_episodes=len(leads),
                  no_drop_episodes=len(rows) - drop_episodes, alerted_no_drop_episodes=no_drop_alerts,
                  median_lead_ms=float(np.median(leads)) if leads else None,
                  paired_detection_advance_ms=float(np.median(detection_leads)) if detection_leads else None,
                  paired_detection_episodes=len(detection_leads))
    if method < 2:
        latency = np.concatenate([row["timings"][row["valid"], method] for row in rows])
        errors = np.concatenate([row["errors"][row["valid"], method, :] for row in rows])
        result["filter_and_forecast_p95_ms"] = float(np.quantile(latency, .95))
        result["position_p95_cm"] = (100 * np.quantile(errors, .95, axis=0)).tolist()
        crosses_edge = target[valid]
        if crosses_edge.any():
            result["crossing_position_p95_cm"] = float(100 * np.quantile(errors[crosses_edge, -1], .95))
        result["brier"] = float(np.mean((scores - events)**2))
    return result


def score_action_pairs(entries, rows, names):
    """Compare different futures from identical sensor and executed-action histories."""
    by_family = {}
    for (family, variant, observations, _), row in zip(entries, rows):
        by_family.setdefault(family, {})[variant] = (observations, row)
    margins = {name: [] for name in names}
    families = set()
    for family, variants in by_family.items():
        long, long_row = variants["long"]
        for alternative in ("short", "coast"):
            other, other_row = variants[alternative]
            differs = np.flatnonzero(long.commands != other.commands)
            if not len(differs):
                continue
            last_identical = differs[0]
            if (not np.array_equal(long.position[:last_identical + 1], other.position[:last_identical + 1],
                                  equal_nan=True)
                    or not np.array_equal(long.pusher[:last_identical + 1], other.pusher[:last_identical + 1])):
                raise ValueError(f"Paired sensor histories differ before the first distinct command in {family}")
            same_history = np.arange(len(long.times)) <= last_identical
            available = same_history & long_row["valid"] & other_row["valid"]
            left, right = long_row["target"][:, -1], other_row["target"][:, -1]
            candidates = np.flatnonzero(available & (left != right))
            if len(candidates):
                index = candidates[-1]
                families.add(family)
                difference = long_row["risk"][index, :, -1] - other_row["risk"][index, :, -1]
                for name, margin in zip(names, difference if left[index] else -difference):
                    margins[name].append(margin)
    return dict(families=len(families), cases=len(margins[names[0]]),
                correct={name: int(np.count_nonzero(np.asarray(values) > 1e-6))
                         for name, values in margins.items()},
                ties={name: int(np.count_nonzero(np.abs(values) <= 1e-6))
                      for name, values in margins.items()})


def main(output, smoke):
    output.mkdir(parents=True, exist_ok=False)
    split = dict(train=list(range(27100, 27116 if smoke else 27148)),
                 validation=list(range(27200, 27208 if smoke else 27224)),
                 test=list(range(27300, 27312 if smoke else 27340)))
    (output / "protocol.json").write_text(json.dumps(dict(
        version=PROTOCOL, smoke=smoke, families=split, step_s=STEP_S, horizon=HORIZON,
        camera_age_s=CAMERA_AGE_S, camera_delivery_s=CAMERA_DELIVERY_S,
        target_validation_window_fpr=.05, held_out_layouts="odd test families extend edge and friction ranges",
        runtime_inputs=["simulated depth ranges", "noisy pusher encoder", "issued commands"],
        offline_labels=["loss of table support", "ground truth position", "supported motion mode"],
        source_references=["https://github.com/rlabbe/filterpy/blob/master/filterpy/kalman/IMM.py",
                           "https://proceedings.mlr.press/v54/linderman17a.html"]),
        indent=2), encoding="utf-8")
    collection = {}
    for name, families in split.items():
        collection[name] = []
        for family in families:
            for variant in ("long", "short", "coast"):
                outside = name == "test" and family % 2 == 1
                observations, labels, depth, encoder = simulate(family, variant, outside)
                np.savez_compressed(output / f"{family}_{variant}_sensors.npz", depth=depth, encoder=encoder,
                                    commands=observations.commands, capture_s=observations.captured_at,
                                    delivered_s=observations.captured_at + CAMERA_DELIVERY_S,
                                    decision_s=observations.times)
                np.savez_compressed(output / f"{family}_{variant}_labels.npz",
                                    loss_at=np.nan if labels.loss_at is None else labels.loss_at,
                                    modes=labels.modes, position=labels.future)
                collection[name].append((family, variant, observations, labels))
        print(f"{name}: {len(collection[name])} recordings", flush=True)
    transitions = [truth.modes for _, _, _, truth in collection["train"]]
    fixed, counts = fit_fixed_transitions(np.concatenate([modes[:-1] for modes in transitions]),
                                          np.concatenate([modes[1:] for modes in transitions]))
    examples = [training_examples(obs, truth, fixed) for _, _, obs, truth in collection["train"]]
    dependent = fit_dependent_transitions(fixed, *(np.concatenate(parts) for parts in zip(*examples)))
    np.savez(output / "transitions.npz", fixed=fixed.fixed, dependent=dependent.coefficients, counts=counts)
    names = ("imm", "state_dependent", "geometric_extrapolation")
    evaluated = {}
    for name in ("validation", "test"):
        evaluated[name] = []
        for family, variant, observations, labels in collection[name]:
            predictions = replay(observations, (fixed, dependent))
            scores = record_scores(observations, labels, predictions)
            evaluated[name].append(scores)
            np.savez_compressed(output / f"{family}_{variant}_predictions.npz",
                                risk=scores["risk"], valid=scores["valid"], eligible=scores["eligible"],
                                target=scores["target"], positions=predictions[1], weights=predictions[2],
                                detected=scores["detected"])
    thresholds = [threshold_at_fpr(evaluated["validation"], method, .05) for method in range(len(names))]
    summary = {}
    for group, rows in evaluated.items():
        summary[group] = {method: score_method(rows, index, thresholds[index])
                          for index, method in enumerate(names)}
    for group, group_index in (("unseen_layouts", 1), ("within_training_ranges", 0)):
        rows = [row for row, entry in zip(evaluated["test"], collection["test"]) if entry[0] % 2 == group_index]
        summary[group] = {method: score_method(rows, index, thresholds[index])
                          for index, method in enumerate(names)}
    summary["test_at_matched_fpr_diagnostic"] = {
        name: score_method(evaluated["test"], index, threshold_at_fpr(evaluated["test"], index, .05))
        for index, name in enumerate(names)
    }
    summary["test_action_pairs"] = score_action_pairs(collection["test"], evaluated["test"], names)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary["test"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    main(args.output, args.smoke)
