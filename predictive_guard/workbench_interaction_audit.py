"""Independent sensor provenance audit for the extra temporal-support channel."""

from pathlib import Path
import json

import numpy as np
from scipy.spatial import cKDTree

from .workbench_data import WorkbenchEpisode, INTERACTION_PROTOCOL, INTERACTION_PROTOCOLS
from .workbench_geometry import depth_points
from .workbench_simulation import BASE_POSITION, LIDAR_POSITION, camera_rotation


def audit_support(directory: Path):
    episode = WorkbenchEpisode.load(directory / "episode.npz")
    if episode.metadata["protocol"] not in INTERACTION_PROTOCOLS:
        raise ValueError("requires version-four sensor support")
    with np.load(directory / "sensors.npz", allow_pickle=False) as archive:
        sensors = {k: archive[k] for k in archive.files}
    dt = 1 / episode.metadata["config"]["frequency"]
    rotation = camera_rotation(LIDAR_POSITION, np.array([0, 0, 1.])) @ np.diag([1, -1, -1])
    offsets = np.r_[0, np.cumsum(sensors["scan_lengths"])]
    checked = set()
    maximum_error, points_checked = 0., 0
    for window, time in enumerate(episode.times):
        for history in range(episode.metadata["config"]["history"]):
            stamp = time - (episode.metadata["config"]["history"] - 1 - history) * dt
            step = int(round(stamp / dt))
            if step in checked:
                continue
            checked.add(step)
            ages = episode.inputs["camera_age"][window, history]
            frame = int(np.argmin(abs(sensors["camera_times"][:, 0] - (stamp - ages[0]))))
            if sensors["camera_times"][frame, 1] > stamp + 1e-7:
                raise ValueError("undelivered image in temporal support")
            xyz, refs = depth_points(sensors["depth"][frame], episode.inputs["camera_pose"][window, history],
                                     episode.inputs["camera_intrinsic"][window, history], frame)
            rgb = sensors["rgb"][frame]
            color = rgb[refs[:, 0], refs[:, 2], refs[:, 3]] / 255.
            camera_points = np.column_stack((xyz, color, np.full(len(xyz), stamp-sensors["camera_times"][frame, 0]),
                                             np.ones((len(xyz), 2))))
            scan = np.flatnonzero(sensors["scan_times"][:, 2] <= stamp + 1e-7)[-1]
            selection = slice(offsets[scan], offsets[scan+1])
            lidar_xyz = sensors["points_sensor"][selection] @ rotation.T + LIDAR_POSITION - BASE_POSITION
            lidar_points = np.column_stack((lidar_xyz, np.zeros_like(lidar_xyz), stamp-sensors["point_times"][selection],
                                           np.ones(len(lidar_xyz)), np.zeros(len(lidar_xyz))))
            candidates = np.concatenate((camera_points, lidar_points))
            support = episode.inputs["temporal_support"][window, history]
            valid = support[:, 7] > .5
            error, _ = cKDTree(candidates).query(support[valid])
            if not np.all(error < 4e-7):
                raise ValueError("temporal support is not a delivered raw sensor return")
            maximum_error = max(maximum_error, float(error.max(initial=0)))
            points_checked += int(valid.sum())
    return dict(recording=directory.name, unique_history_frames=len(checked), support_points_checked=points_checked,
                maximum_raw_reconstruction_error=maximum_error, source="delivered RGB-D and calibrated raw LiDAR only")


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    output = args.root / "temporal_provenance.json"
    if output.exists():
        raise ValueError("retain prior audit")
    reports = []
    paths = sorted(p for p in args.root.glob("*/episode.npz") if (p.parent / "manifest.json").exists())
    if not (args.root / "collection_complete.json").exists():
        raise ValueError("finish collection before auditing the complete dataset")
    for episode in paths:
        report = audit_support(episode.parent)
        reports.append(report)
        print(json.dumps(dict(audited=episode.parent.name, count=len(reports))), flush=True)
    output.write_text(json.dumps(dict(recordings=reports), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
