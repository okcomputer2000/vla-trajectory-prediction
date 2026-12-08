"""Offline data-readiness audit; no optimizer, model fitting or safety claims."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .field_data import FieldEpisode, PROTOCOL
from .field_simulation import PushDropConfig, collect_push_drop


DATASET_PROTOCOL = "push-drop/action-branches-v1"


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_episode(episode: FieldEpisode) -> dict:
    """Use truth only here for offline alignment/coverage diagnosis."""
    config = episode.metadata["config"]
    period, horizon = config["period_s"], config["horizon"]
    times = episode.observations["times"]
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("episode must contain ordered observation windows")
    if episode.metadata["protocol"] != PROTOCOL:
        raise ValueError("historical observation protocol is not current training data")
    if episode.metadata.get("dataset_protocol") != DATASET_PROTOCOL:
        raise ValueError("episode lacks the branched dataset provenance")
    if episode.group != episode.metadata["family_id"]:
        raise ValueError("branches must share their source family group")
    full_robot = np.asarray(episode.metadata["true_robot"])
    sample_times = np.asarray(episode.metadata["truth_sample_times_s"])
    if (not np.allclose(sample_times, np.arange(len(full_robot)) * period, atol=1e-8, rtol=0)
            or episode.metadata["label_clock_max_kinematic_error_m"] > 1e-9):
        raise ValueError("Cartesian geometry and physical state are sampled on different clocks")
    future_indices = np.rint(times[:, None] / period).astype(int) + np.arange(1, horizon + 1)
    if not np.allclose(episode.truth_robot, full_robot[future_indices], atol=1e-10, rtol=0):
        raise ValueError("future robot labels are not aligned to the observation clock")
    if episode.actions.shape != (len(times), horizon, 2):
        raise ValueError("candidate controls do not match future labels")
    for index in range(len(times) - 1):
        if np.isclose(times[index + 1] - times[index], period):
            if not np.array_equal(episode.actions[index, 1:], episode.actions[index + 1, :-1]):
                raise ValueError("overlapping candidate action chunks disagree")
            if not np.array_equal(episode.observations["past_actions"][index + 1, -1], episode.actions[index, 0]):
                raise ValueError("past controls do not match controls actually executed")
    if not all(np.isfinite(array).all() for array in (
            episode.actions, episode.truth_robot, episode.truth_points, episode.truth_velocities,
            episode.truth_initial_velocity, *episode.observations.values())):
        raise ValueError("nonfinite observation or supervision")
    rows = {"table": [], "fan": [], "static": []}
    robot_cv = []
    eligible = 0
    falling_visible = 0
    falling_eligible = 0
    for index, timestamp in enumerate(times):
        observation = episode.observation(index)
        if observation.latest_scan_at > timestamp or np.any(observation.query_age < 0):
            raise ValueError("future sensor evidence entered a snapshot")
        # Restrict age checks to real neighbors; padded slots have zero features.
        neighbors = observation.neighborhoods
        if np.any(neighbors[..., 3][neighbors[..., 4] > .5] < 0):
            raise ValueError("a historical neighbor comes from the future")
        valid = observation.valid.astype(bool)
        supported = observation.ego_valid and valid.sum() >= 16
        eligible += int(supported)
        # Baselines use only estimated current state / observed coordinates.
        delta = np.arange(1, horizon + 1) * period
        robot_prediction = observation.robot[-1, :3] + delta[:, None] * observation.robot[-1, 3:6]
        robot_cv.append(np.linalg.norm(robot_prediction - episode.truth_robot[index, :, :3], axis=-1))
        for name, label in (("table", 1), ("fan", 2), ("static", 0)):
            mask = valid & (episode.material_labels[index] == label)
            if mask.any():
                errors = np.linalg.norm(observation.queries[None, mask] - episode.truth_points[index][:, mask], axis=-1)
                rows[name].append(errors.mean(axis=1))
        fan = valid & (episode.material_labels[index] == 2)
        # Offline visibility check: require post-release returns AND actual
        # motion, so a fan already resting on the floor does not count as fall.
        moving = np.linalg.norm(episode.truth_initial_velocity[index], axis=-1) > .2
        sampled_after_release = timestamp - observation.query_age >= episode.metadata["release_at"] + .03
        if episode.metadata["drop_enabled"] and np.count_nonzero(fan & moving & sampled_after_release) >= 3:
            falling_visible += 1
            falling_eligible += int(supported)
    if not episode.metadata["drop_enabled"] and not np.all(episode.observations["supervision_mask"] == 1):
        raise ValueError("no-drop supervision must not be censored by an unused release schedule")
    return dict(
        group=episode.group, windows=len(times), training_eligible_windows=eligible,
        ineligible_windows=len(times) - eligible, visible_falling_windows=falling_visible,
        eligible_visible_falling_windows=falling_eligible,
        valid_query_count_min=int(episode.observations["valid"].sum(axis=1).min()),
        robot_cv_error_by_horizon_m=np.mean(robot_cv, axis=0).tolist(),
        persistence_error_by_horizon_m={name: np.mean(values, axis=0).tolist() if values else None for name, values in rows.items()},
        baseline_scope="all windows including invalid localization and unobservable future releases; no oracle velocity",
        table_displacement_m=episode.metadata["table_displacement_m"],
        sensor_position_rmse_m=episode.metadata["sensor_estimate_position_rmse_m"],
        sensor_velocity_rmse_mps=episode.metadata["sensor_estimate_velocity_rmse_mps"],
        label_clock_max_kinematic_error_m=episode.metadata["label_clock_max_kinematic_error_m"],
        robot_fan_contact=bool(len(episode.contact_times)),
        supervised_fraction=float(episode.observations["supervision_mask"].mean()),
    )


def compare_branches(first: FieldEpisode, second: FieldEpisode, branch_at_s: float) -> dict:
    """Counterfactual pair: identical observations, different commanded futures."""
    if first.group != second.group:
        raise ValueError("counterfactual branches must share a source family")
    times = first.observations["times"]
    if not np.array_equal(times, second.observations["times"]):
        raise ValueError("branch timelines disagree")
    prefix = times <= branch_at_s + 1e-8
    if not prefix.any():
        raise ValueError("branch has no shared observation history")
    maximum_difference = 0.0
    for key in first.observations:
        if key == "supervision_mask":
            continue  # Offline loss weights depend on future external interventions.
        left, right = first.observations[key][prefix], second.observations[key][prefix]
        maximum_difference = max(maximum_difference, float(np.max(np.abs(left.astype(float) - right.astype(float)))))
    if maximum_difference > 1e-10:
        raise ValueError(f"branch changed its past observations: {maximum_difference}")
    matches = np.flatnonzero(np.isclose(times, branch_at_s, atol=1e-8))
    if len(matches) != 1:
        raise ValueError("branch snapshot missing")
    index = int(matches[0])
    valid = first.observations["valid"][index].astype(bool)
    table = valid & (first.material_labels[index] == 1)
    fan = valid & (first.material_labels[index] == 2)
    if not np.array_equal(first.material_labels[index], second.material_labels[index]):
        raise ValueError("shared observation does not have matching offline material labels")
    return dict(
        first=first.metadata["variant"], second=second.metadata["variant"], shared_history_max_difference=maximum_difference,
        action_difference=float(np.max(np.abs(first.actions[index] - second.actions[index]))),
        robot_separation_by_horizon_m=np.linalg.norm(first.truth_robot[index, :, :3] - second.truth_robot[index, :, :3], axis=-1).tolist(),
        table_separation_by_horizon_m=np.linalg.norm(first.truth_points[index][:, table] - second.truth_points[index][:, table], axis=-1).mean(axis=1).tolist() if table.any() else None,
        fan_separation_by_horizon_m=np.linalg.norm(first.truth_points[index][:, fan] - second.truth_points[index][:, fan], axis=-1).mean(axis=1).tolist() if fan.any() else None,
        shared_table_queries=int(table.sum()),
    )


def collect_audit(output: Path, seeds: list[int], *, branch_at_s: float = 1.2) -> dict:
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("use at least one unique source seed")
    output.mkdir(parents=True, exist_ok=False)
    episode_dir = output / "episodes"
    episode_dir.mkdir()
    manifest = dict(dataset_protocol=DATASET_PROTOCOL, observation_protocol=PROTOCOL, purpose="data readiness, not a training/evaluation split",
                    split_unit="family_id: every action and drop variant of one source seed must stay together", seeds=seeds, records=[])
    for seed in seeds:
        # The ordinary push is paired with brake/reverse from exactly its past.
        variants = {
            "push_drop": PushDropConfig(seed, branch_at_s=branch_at_s),
            "brake_drop": PushDropConfig(seed, branch_at_s=branch_at_s, continuation="brake"),
            "reverse_drop": PushDropConfig(seed, branch_at_s=branch_at_s, continuation="reverse"),
            "push_no_drop": PushDropConfig(seed, branch_at_s=branch_at_s, enable_drop=False),
            "stationary_drop": PushDropConfig(seed, stationary=True),
        }
        for variant, config in variants.items():
            path = episode_dir / f"{seed}_{variant}.npz"
            raw = episode_dir / f"{seed}_{variant}_sensors.npz"
            episode = collect_push_drop(config, sensor_archive=raw)
            episode.group = f"push-drop-family-{seed}"
            episode.metadata.update(dataset_protocol=DATASET_PROTOCOL, family_id=episode.group, variant=variant,
                                    branch_at_s=branch_at_s if not config.stationary else None)
            episode.save(path)
            # Audit what a later training process will actually load.
            episode = FieldEpisode.load(path)
            report = audit_episode(episode)
            manifest["records"].append(dict(episode=path.relative_to(output).as_posix(), sensors=raw.relative_to(output).as_posix(),
                                            family_id=episode.group, variant=variant, config=episode.metadata["config"],
                                            episode_sha256=file_digest(path), sensors_sha256=file_digest(raw)))
            write_json(output / "manifest.json", manifest)
            print(json.dumps(dict(seed=seed, variant=variant, windows=report["windows"], eligible=report["training_eligible_windows"],
                                  falling_visible=report["eligible_visible_falling_windows"], table_displacement_m=report["table_displacement_m"])), flush=True)
    return audit_saved(output, report_name="audit.json")


def audit_saved(output: Path, *, report_name: str = "audit_review.json") -> dict:
    """Re-audit immutable saved sensor/label files; fail on checksum changes."""
    report_path = output / report_name
    if report_path.exists():
        raise FileExistsError(f"preserve previous audit: {report_path}")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["dataset_protocol"] != DATASET_PROTOCOL or manifest["observation_protocol"] != PROTOCOL:
        raise ValueError("manifest protocol does not match this audit")
    families = {}
    reports, pair_reports, gates = [], [], []
    for record in manifest["records"]:
        for file_key, digest_key in (("episode", "episode_sha256"), ("sensors", "sensors_sha256")):
            if file_digest(output / record[file_key]) != record[digest_key]:
                raise ValueError(f"saved data checksum changed: {record[file_key]}")
        episode = FieldEpisode.load(output / record["episode"])
        if episode.group != record["family_id"] or episode.metadata["variant"] != record["variant"]:
            raise ValueError("manifest and episode identities disagree")
        seed = episode.metadata["config"]["seed"]
        variants = families.setdefault(seed, {})
        if record["variant"] in variants:
            raise ValueError("duplicate variant in a source family")
        variants[record["variant"]] = episode
        reports.append(dict(seed=seed, variant=record["variant"], **audit_episode(episode)))
    if set(families) != set(manifest["seeds"]):
        raise ValueError("manifest has missing source families")
    for seed, episodes in families.items():
        if set(episodes) != {"push_drop", "brake_drop", "reverse_drop", "push_no_drop", "stationary_drop"}:
            raise ValueError("source family is missing a required diagnostic variant")
        branch_at_s = episodes["push_drop"].metadata["branch_at_s"]
        for variant in ("brake_drop", "reverse_drop"):
            pair = compare_branches(episodes["push_drop"], episodes[variant], branch_at_s)
            pair_reports.append(dict(seed=seed, **pair))
            gates.append(dict(name=f"{seed}/{variant}/action_response", passed=bool(pair["action_difference"] > .1
                              and pair["robot_separation_by_horizon_m"][-1] > .01
                              and pair["table_separation_by_horizon_m"] is not None
                              and pair["table_separation_by_horizon_m"][-1] > .01)))
        drop_pair = compare_branches(episodes["push_drop"], episodes["push_no_drop"], branch_at_s)
        pair_reports.append(dict(seed=seed, **drop_pair))
        gates.append(dict(name=f"{seed}/no_future_release_leak", passed=drop_pair["action_difference"] == 0))
        gates.append(dict(name=f"{seed}/external_motion_response", passed=bool(drop_pair["fan_separation_by_horizon_m"] is not None
                          and drop_pair["fan_separation_by_horizon_m"][-1] > .005)))
    for report in reports:
        gates.append(dict(name=f"{report['seed']}/{report['variant']}/sensor_supported_windows", passed=report["training_eligible_windows"] >= 8))
        if report["variant"] != "push_no_drop":
            gates.append(dict(name=f"{report['seed']}/{report['variant']}/observed_fall", passed=report["eligible_visible_falling_windows"] >= 2))
    summary = dict(dataset_protocol=DATASET_PROTOCOL, observation_protocol=PROTOCOL, trained=False,
                   readiness_passed=all(gate["passed"] for gate in gates), gates=gates, episodes=reports, pairs=pair_reports,
                   threshold_scope="1 cm branch separation diagnoses an action-dependent dataset, not a prediction-accuracy target",
                   limitations=["restricted mobile pusher, scripted controls, not pi0.5 or a full robot platform",
                                "two source families are diagnostics, not sufficient training or generalization evidence",
                                "no learned predictor, collision-checker validation or safety-prefix claim in this audit",
                                "first-return raycasting still omits robot self-occlusion and sub-physics-step motion"])
    write_json(report_path, summary)
    print(json.dumps(dict(readiness_passed=summary["readiness_passed"], output=str(output))), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7100, 7101])
    parser.add_argument("--branch-at", type=float, default=1.2)
    parser.add_argument("--audit-only", action="store_true", help="check hashes and saved data without simulation or training")
    args = parser.parse_args()
    summary = audit_saved(args.output) if args.audit_only else collect_audit(args.output, args.seeds, branch_at_s=args.branch_at)
    if not summary["readiness_passed"]:
        raise SystemExit(2)
