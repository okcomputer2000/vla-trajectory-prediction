"""Bounded sensor-frontend diagnostics, separate from learned-model benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from predictive_guard.simulation import SceneConfig, collect


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("use a new output directory; preserve previous runs")
    args.output.mkdir(parents=True)
    configurations = {
        "unseen_pool": SceneConfig(16831, "pool", steps=90, density_fraction=0.5),
        "unseen_flat": SceneConfig(16832, "safe", steps=45, density_fraction=0.5),
        "no_static_structure": SceneConfig(16833, "safe", steps=35, density_fraction=0.5, static_features=False),
    }
    summaries = {}
    for name, config in configurations.items():
        record = collect(config)
        directory = args.output / name
        directory.mkdir()
        episode = record.episode
        episode.save(directory / "episode.npz")
        (directory / "labels-and-diagnostics.json").write_text(json.dumps(record.metadata, indent=2), encoding="utf-8")
        scans = record.clouds
        offsets = np.r_[0, np.cumsum([len(scan.point_times) for scan in scans])]
        np.savez_compressed(directory / "raw-lidar.npz", offsets=offsets,
                            points_sensor=np.concatenate([scan.points_sensor for scan in scans]) if scans else np.empty((0, 3)),
                            point_times=np.concatenate([scan.point_times for scan in scans]) if scans else np.empty(0),
                            intensity=np.concatenate([scan.intensity for scan in scans]) if scans else np.empty(0),
                            scan_times=np.array([[scan.capture_start, scan.capture_end, scan.available_at] for scan in scans]).reshape(-1, 3))
        robot_error = np.linalg.norm(episode.robot[:, :3] - episode.truth_robot[:, :3], axis=1)
        velocity_error = np.linalg.norm(episode.robot[:, 3:6] - episode.truth_robot[:, 3:6], axis=1)
        drop_at = []
        for timestamp, snapshot in zip(episode.times, episode.perception):
            if snapshot.reference_ground_z is not None:
                dropped = snapshot.reference_ground_z - snapshot.ground_z > snapshot.maximum_drop_m
                fresh = timestamp - snapshot.cell_observed_at <= snapshot.max_age_s
                if np.any(dropped & fresh):
                    drop_at.append(float(timestamp))
        fallen = np.flatnonzero(record.metadata["fallen"])
        summaries[name] = {
            "scope": "sensor-derived ego state and ground-drop evidence only; no VLA or learned forecast score",
            "position_error_mean_m": float(robot_error.mean()),
            "position_error_max_m": float(robot_error.max()),
            "velocity_error_mean_mps": float(velocity_error.mean()),
            "ego_valid_frames": sum(snapshot.ego_valid for snapshot in episode.perception),
            "total_frames": len(episode.times),
            "first_observed_drop_at": drop_at[0] if drop_at else None,
            "first_true_fall_at_for_scoring_only": float(episode.times[fallen[0]]) if len(fallen) else None,
            "pool_annotation_used_online": False,
            "raw_scan_frame": "sensor",
        }
        print(json.dumps({"scene": name, **summaries[name]}), flush=True)
    (args.output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
