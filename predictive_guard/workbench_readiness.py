"""Collect and audit a small Panda RGB-D/LiDAR dataset; never a safety score."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .workbench_data import CONTACT_DIVERSITY_PROTOCOL, DEPTH_FIRST_PROTOCOL, FALL_AUDIT_PROTOCOL, MOVING_DEPTH_PROTOCOL, MOTION_COVERAGE_PROTOCOL, INPUT_NAMES, PROTOCOL, INTERACTION_PROTOCOL, INTERACTION_PROTOCOLS, WorkbenchEpisode, WorkbenchWindows
from .workbench_geometry import depth_gap_returns
from .workbench_simulation import BASE_POSITION, LIDAR_POSITION, WorkbenchConfig, camera_rotation, collect_workbench


VARIANTS = ("push_drop", "brake_drop", "reverse_drop", "push_no_drop", "stationary_drop")


def audit_recording(directory: Path) -> dict:
    episode = WorkbenchEpisode.load(directory / "episode.npz")
    config = episode.metadata["config"]
    dt, horizon = 1 / config["frequency"], config["horizon"]
    checks = []

    def check(condition, description):
        if not condition:
            raise ValueError(f"{directory.name}: {description}")
        checks.append(description)

    with np.load(directory / "sensors.npz", allow_pickle=False) as sensor_archive, np.load(directory / "offline_truth.npz", allow_pickle=False) as truth_archive:
        # npz entries are decompressed on every access; materialize once rather
        # than re-reading full videos for each historical frame comparison.
        sensors = {name: sensor_archive[name] for name in sensor_archive.files}
        truth = {name: truth_archive[name] for name in truth_archive.files}
        check(episode.metadata["label_clock_max_error_m"] < 1e-10, "Cartesian labels match physics clock")
        check(np.all(np.diff(truth["times"]) > 0), "monotone simulation clock")
        check(np.allclose(np.diff(truth["times"]), dt), "20 Hz observations and actions")
        camera_times = sensors["camera_times"]
        check(np.all(camera_times[:, 1] >= camera_times[:, 0]), "camera delivery follows capture")
        lengths = sensors["scan_lengths"]
        check(lengths.sum() == len(sensors["point_times"]), "raw LiDAR scan boundaries retained")
        rotation = camera_rotation(LIDAR_POSITION, np.array([0, 0, 1.])) @ np.diag([1, -1, -1])
        cloud_offset = np.r_[0, np.cumsum(lengths)]
        for i, time in enumerate(episode.times):
            step = int(round(time / dt))
            interaction = episode.metadata["protocol"] in INTERACTION_PROTOCOLS
            remaining = int(episode.horizon_valid[i].sum()) if interaction else horizon
            issued_step = step - step % horizon if interaction else step
            check(np.isclose(time, truth["times"][step]), "decision time aligned")
            check(np.array_equal(episode.actions[i, :remaining], truth["controls"][step:step + remaining]), "issued chunk equals subsequently applied commands")
            issued = np.flatnonzero(truth["issued_steps"] == issued_step)
            check(len(issued) == 1 and np.array_equal(episode.actions[i, :remaining],
                  truth["issued_chunks"][issued[0], step-issued_step:step-issued_step+remaining]), "full candidate existed at decision time")
            check(np.array_equal(episode.truth_joint[i, :remaining], truth["joints"][step + 1:step + remaining + 1]), "joint labels start one action after decision")
            if interaction:
                check(np.all(episode.actions[i, remaining:] == 0) and not episode.supervision_mask[i, remaining:].any(),
                      "unissued suffix is zero padded and excluded from supervision")
                support = episode.inputs["temporal_support"][i]
                check(np.all(support[..., 6] >= 0), "temporal support contains no future samples")
            start = step - config["history"] + 1
            check(np.array_equal(episode.inputs["past_actions"][i], truth["controls"][start:step].astype(episode.inputs["past_actions"].dtype)), "past controls precede decision")
            history_times = truth["times"][start:step + 1]
            for j, observed_at in enumerate(history_times):
                captured = observed_at - episode.inputs["camera_age"][i, j, 0]
                camera_index = int(np.argmin(abs(camera_times[:, 0] - captured)))
                check(np.isclose(camera_times[camera_index, 0], captured) and camera_times[camera_index, 1] <= observed_at + 1e-7,
                      "camera frame delivered before historical observation")
                check(np.array_equal(episode.inputs["rgb"][i, j], sensors["rgb"][camera_index]) and
                      np.array_equal(episode.inputs["depth"][i, j], sensors["depth"][camera_index]), "RGB-D matches actual delivered raw capture")
                encoder_capture = observed_at - episode.inputs["encoder_age"][i, j]
                e = int(np.argmin(abs(sensors["encoders"][:, 0] - encoder_capture)))
                check(np.isclose(sensors["encoders"][e, 0], encoder_capture) and sensors["encoders"][e, 1] <= observed_at + 1e-7,
                      "encoder measurement delivered before observation")
            eligible = np.flatnonzero(sensors["scan_times"][:, 2] <= time + 1e-7)
            scan = eligible[-1]
            raw_times = sensors["point_times"][cloud_offset[scan]:cloud_offset[scan + 1]]
            raw_points = sensors["points_sensor"][cloud_offset[scan]:cloud_offset[scan + 1]]
            selected = episode.inputs["point_valid"][i].astype(bool)
            if episode.metadata['protocol'] in (DEPTH_FIRST_PROTOCOL, MOVING_DEPTH_PROTOCOL, MOTION_COVERAGE_PROTOCOL,
                                                CONTACT_DIVERSITY_PROTOCOL, FALL_AUDIT_PROTOCOL):
                lidar = selected & (truth["query_references"][i, :, 0] < 0)
                camera = {key: episode.inputs[key][i, -1] for key in ('depth', 'camera_pose', 'camera_intrinsic')}
                camera['available_at'] = camera_times[camera_index, 1]
                if 'camera_pose' in sensors:
                    camera['camera_pose'] = sensors['camera_pose'][camera_index]
                refs = truth["query_references"][i, lidar]
                raw_indices = cloud_offset[refs[:, 1]] + refs[:, 2]
                points = sensors['points_sensor'][raw_indices] @ rotation.T + LIDAR_POSITION - BASE_POSITION
                stamps = sensors['point_times'][raw_indices]
                check(lidar.sum() <= config['queries'] // 8 and depth_gap_returns(points, stamps, camera, time).all(),
                      "LiDAR queries fill fresh gaps in delivered depth views")
            for q, age, ref in zip(episode.inputs["queries"][i][selected], episode.inputs["query_age"][i][selected],
                                   truth["query_references"][i][selected]):
                view, frame, row, column = ref
                if view < 0:
                    stamp = sensors["point_times"][cloud_offset[frame] + row]
                    point = sensors["points_sensor"][cloud_offset[frame] + row]
                    check(sensors["scan_times"][frame, 2] <= time + 1e-7 and np.isclose(stamp, time-age)
                          and np.allclose(q, point @ rotation.T + LIDAR_POSITION - BASE_POSITION, atol=2e-7),
                          "query originates in delivered raw LiDAR with fixed calibration")
                else:
                    stamp = camera_times[frame, 0]
                    z = sensors["depth"][frame, view, row, column]
                    optical = np.linalg.solve(episode.inputs["camera_intrinsic"][i, -1, view], [column, row, 1]) * z
                    pose = episode.inputs["camera_pose"][i, -1, view]
                    check(camera_times[frame, 1] <= time + 1e-7 and np.isclose(stamp, time-age)
                          and np.allclose(q, pose[:3, :3] @ optical + pose[:3, 3], atol=2e-7),
                          "query originates in delivered metric depth and estimated camera pose")
        bodies = truth["body_names"].tolist()
        cube = truth["body_positions"][:, bodies.index("cube_main")]
        fan = truth["body_positions"][:, bodies.index("falling_body")]
        cube_motion = np.linalg.norm(cube - cube[0], axis=-1)
        # Identity-based statistics are offline diagnostics only, never selectors
        # for runtime queries or hidden inputs into either predictor.
        moving_fan = (episode.material_labels == 2)[:, None] & (np.linalg.norm(episode.truth_velocity, axis=-1) > .2)
        release = episode.metadata["scene_offline"]["release_at_s"]
        observed_motion = ((episode.times[:, None] - episode.inputs["query_age"]) > release + .08)
        observed_motion &= episode.inputs["point_valid"].astype(bool)
        falling_windows = (moving_fan[:, 0] & observed_motion).any(1)
        report = dict(family_id=episode.metadata["family_id"], variant=config["variant"], windows=len(episode.times),
                      checks=sorted(set(checks)), check_instances=len(checks),
                      cube_max_displacement_m=float(cube_motion.max()), fan_vertical_motion_m=float(fan[:, 2].max() - fan[:, 2].min()),
                      moving_fan_observed_windows=int(falling_windows.sum()),
                      moving_fan_future_windows=int(moving_fan.any((1, 2)).sum()),
                      moving_fan_supervised_points=int((moving_fan * episode.supervision_mask).sum()),
                      queries_by_material={str(k): int(((episode.material_labels == k) * episode.inputs["point_valid"]).sum()) for k in range(4)},
                      first_fan_robot_contact_s=min(episode.metadata["contact_times_s"], default=None),
                      valid_queries_fraction=float(episode.inputs["point_valid"].mean()),
                      camera_age_range_s=[float(episode.inputs["camera_age"].min()), float(episode.inputs["camera_age"].max())])
    return report


def compare_branches(first: WorkbenchEpisode, second: WorkbenchEpisode, at: float | None = None) -> dict:
    branch = first.metadata["config"]["branch_at_s"] if at is None else at
    a = int(np.argmin(abs(first.times - branch)))
    b = int(np.argmin(abs(second.times - branch)))
    if first.metadata["family_id"] != second.metadata["family_id"] or not np.isclose(first.times[a], branch) or not np.isclose(second.times[b], branch):
        raise ValueError("branch comparison requires one source and aligned decision times")
    for key in INPUT_NAMES:
        if not np.array_equal(first.inputs[key][a], second.inputs[key][b]):
            raise ValueError(f"branch past differs: {key}")
    separation = np.linalg.norm(first.truth_points[a] - second.truth_points[b], axis=-1)
    by_material = {}
    for name, label in (("cube", 1), ("fan", 2), ("robot", 3)):
        selected = (first.material_labels[a] == label) & first.inputs["point_valid"][a].astype(bool)
        by_material[name] = dict(visible_queries=int(selected.sum()),
                                 maximum_separation_by_horizon_m=separation[:, selected].max(-1).tolist() if selected.any() else None)
    return dict(source=first.metadata["family_id"], other=second.metadata["config"]["variant"], decision_at_s=branch,
                identical_delivered_past=True, action_max_difference=float(np.max(abs(first.actions[a] - second.actions[b]))),
                joint_separation_by_horizon=np.linalg.norm(first.truth_joint[a, :, :7] - second.truth_joint[b, :, :7], axis=-1).tolist(),
                surface_separation_by_horizon_m=separation.max(-1).tolist(), by_material=by_material)


def model_diagnostic(episode: WorkbenchEpisode) -> dict:
    from time import perf_counter
    import torch
    from torch.utils.data import DataLoader
    from .workbench_models import CoupledWorkbenchDynamics, workbench_loss
    torch.manual_seed(19)
    torch.set_num_threads(2)
    batch = next(iter(DataLoader(WorkbenchWindows([episode]), batch_size=2)))
    model = CoupledWorkbenchDynamics()
    output = model(batch)
    loss = workbench_loss(output, batch)
    loss.backward()
    blank = model(dict(batch, rgb=torch.zeros_like(batch["rgb"])))
    latency = {}
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        model = model.to(device).eval()
        sample = {key: value[:1].to(device) for key, value in batch.items()}
        timings = []
        with torch.inference_mode():
            for repetition in range(23):
                if device == "cuda":
                    torch.cuda.synchronize()
                start = perf_counter()
                model(sample)
                if device == "cuda":
                    torch.cuda.synchronize()
                if repetition >= 3:
                    timings.append((perf_counter() - start) * 1000)
        latency[device] = dict(p50_ms=float(np.percentile(timings, 50)), p95_ms=float(np.percentile(timings, 95)),
                              timed_calls=20, scope="batch 1 forward only; excludes sensing, transfer, safety and VLA",
                              implementation="PyTorch eager; no compilation", trained=False)
    return dict(trained=False, optimizer_steps=0, parameters=sum(p.numel() for p in model.parameters()),
                finite_forward_and_backward=bool(torch.isfinite(loss)),
                vision_gradient_l1=float(model.vision.network[0].weight.grad.abs().sum()),
                rgb_blank_output_change={key: float((output[key] - blank[key]).detach().abs().max()) for key in ("joint", "points")},
                output_shapes={key: list(value.shape) for key, value in output.items()},
                latency=latency,
                interpretation="input and gradient connectivity only; no predictive accuracy or safety claim")


def audit_kinematics(scene: Path) -> dict:
    import mujoco
    import torch
    from .workbench_kinematics import PandaKinematics
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    fk = PandaKinematics().double()
    random = np.random.default_rng(510)
    maximum = 0.
    for _ in range(30):
        q = np.r_[random.uniform(-1, 1, 7), random.uniform(0, .04, 2)]
        data.qpos[:9] = q
        mujoco.mj_forward(model, data)
        position, rotation = fk(torch.tensor(q)[None])
        ids = [model.body(name).id for name in fk.names]
        truth = data.xpos[ids] - data.xpos[model.body("robot0_base").id]
        maximum = max(maximum, float(abs(position[0].detach().numpy() - truth).max()))
        np.testing.assert_allclose(position[0].detach().numpy(), truth, atol=2e-7)
        np.testing.assert_allclose(rotation[0].detach().numpy(), data.xmat[ids].reshape(-1, 3, 3), atol=2e-7)
    return dict(random_configurations=30, maximum_position_difference_m=maximum,
                interpretation="known kinematic chain agreement; not learned dynamics accuracy")


def review_saved(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["sha256"].items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected:
            raise ValueError(f"recording changed: {relative}")
    paths = sorted(path.parent for path in root.glob("*/episode.npz"))
    episodes = [WorkbenchEpisode.load(path / "episode.npz") for path in paths]
    mapping = {(episode.metadata["family_id"], episode.metadata["config"]["variant"]): episode for episode in episodes}
    pairs = [compare_branches(episode, mapping[family, variant], at=2.8 if variant == "push_no_drop" else None)
             for (family, name), episode in mapping.items() if name == "push_drop"
             for variant in ("brake_drop", "reverse_drop", "push_no_drop") if (family, variant) in mapping]
    return dict(protocol=PROTOCOL, purpose="immutable saved-data re-audit, no training", all_recorded_hashes_match=True,
                recordings=[audit_recording(path) for path in paths], same_past_branches=pairs,
                model=model_diagnostic(episodes[0]), kinematics=audit_kinematics(paths[0] / "scene.xml"))


def write_camera_review(directory: Path):
    from PIL import Image, ImageDraw
    with np.load(directory / "sensors.npz", allow_pickle=False) as sensors:
        times = [0, 1.6, 2.8, 3.2, 4.4]
        canvas = Image.new("RGB", (5 * 224, 2 * 246), "white")
        draw = ImageDraw.Draw(canvas)
        for column, time in enumerate(times):
            index = int(np.argmin(abs(sensors["camera_times"][:, 0] - time)))
            for view, name in enumerate(("external RGB-D", "wrist RGB-D")):
                canvas.paste(Image.fromarray(sensors["rgb"][index, view]).resize((224, 224)), (column * 224, view * 246 + 22))
                draw.text((column * 224 + 4, view * 246 + 4), f"{time:.2f}s | {name}", fill="black")
        canvas.save(directory / "camera_review.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[8100, 8101])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--branch-at", type=float, default=2.4)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.audit_only:
        report = args.output / "audit_review.json"
        if report.exists():
            raise ValueError("saved audit review exists; retain it")
        summary = review_saved(args.output)
        report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(str(report), flush=True)
        return
    if args.output.exists():
        raise ValueError("use a new dataset directory; historical recordings are immutable")
    args.output.mkdir(parents=True)
    # Freeze first, not after collection: future runs must be reproducible even
    # when development continues in the working tree while a job is running.
    from importlib.metadata import version
    source_names = ("workbench_data.py", "workbench_simulation.py", "workbench_models.py", "workbench_kinematics.py",
                    "workbench_readiness.py", "radar.py", "field_data.py", "assets/panda_kinematics.json")
    source_hashes = {}
    for name in source_names:
        source = Path(__file__).with_name(name) if "/" not in name else Path(__file__).parent / name
        content = source.read_bytes()
        target = args.output / "implementation" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        source_hashes[name] = hashlib.sha256(content).hexdigest()
    versions = {name: version(name) for name in ("numpy", "torch", "mujoco", "robosuite", "scipy", "Pillow")}
    (args.output / "implementation" / "versions.json").write_text(json.dumps(versions, indent=2), encoding="utf-8")
    recordings, episodes = [], {}
    for seed in args.seeds:
        for variant in args.variants:
            directory = args.output / f"{seed}_{variant}"
            print(f"collecting {directory.name}", flush=True)
            episode = collect_workbench(WorkbenchConfig(seed=seed, variant=variant, branch_at_s=args.branch_at), directory)
            episodes[seed, variant] = episode
            report = audit_recording(directory)
            recordings.append(report)
            write_camera_review(directory)
            (directory / "audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({key: report[key] for key in ("windows", "cube_max_displacement_m", "moving_fan_observed_windows")}), flush=True)
    pairs = []
    for seed in args.seeds:
        if (seed, "push_drop") in episodes:
            for variant in ("brake_drop", "reverse_drop", "push_no_drop"):
                if (seed, variant) in episodes:
                    pairs.append(compare_branches(episodes[seed, "push_drop"], episodes[seed, variant]))
    summary = dict(protocol=PROTOCOL, purpose="small untrained sensor/model readiness diagnostic; not final research evaluation",
                   recordings=recordings, same_past_branches=pairs, model=model_diagnostic(next(iter(episodes.values()))),
                   kinematics=audit_kinematics(args.output / f"{args.seeds[0]}_{args.variants[0]}" / "scene.xml"),
                   source_families=args.seeds, splits="no training or test split was used; all episodes are development diagnostics")
    (args.output / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    files = {str(path.relative_to(args.output)): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(args.output.rglob("*")) if path.is_file()}
    (args.output / "manifest.json").write_text(json.dumps(dict(sha256=files, source_sha256=source_hashes, versions=versions), indent=2), encoding="utf-8")
    print(json.dumps(dict(episodes=len(recordings), windows=sum(item["windows"] for item in recordings), output=str(args.output))), flush=True)


if __name__ == "__main__":
    main()
