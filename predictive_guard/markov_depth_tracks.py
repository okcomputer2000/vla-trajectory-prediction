"""Causal sparse RGB-D tracks for a current metric motion estimate."""

import numpy as np


def track_motion(inputs):
    import cv2

    cv2.setNumThreads(1)
    queries = inputs['queries']
    ages = inputs['query_age']
    velocity = np.zeros_like(queries)
    acceleration = np.zeros_like(queries)
    usable = np.zeros(len(queries), dtype=bool)
    best = np.full(len(queries), np.inf)
    for view in range(inputs['depth'].shape[1]):
        if not np.asarray(inputs['camera_valid'][:, view], dtype=bool).all():
            continue
        depths = inputs['depth'][:, view]
        poses = inputs['camera_pose'][:, view]
        intrinsics = inputs['camera_intrinsic'][:, view]
        times = -inputs['camera_age'][:, view]
        if (np.diff(times) <= .005).any():
            continue
        rgb = [cv2.cvtColor(np.ascontiguousarray(frame[:, :, :3]), cv2.COLOR_RGB2GRAY)
               for frame in inputs['rgb'][:, view]]
        height, width = depths[-1].shape
        camera = (queries - poses[-1, :3, 3]) @ poses[-1, :3, :3]
        selected = np.flatnonzero((camera[:, 2] > .1) & (abs(ages + times[-1]) < .002) & inputs['point_valid'].astype(bool))
        projection = camera[selected] @ intrinsics[-1].T
        xy = (projection[:, :2] / projection[:, 2:]).astype(np.float32)
        pixel = np.rint(xy).astype(int)
        inside = (pixel[:, 0] >= 2) & (pixel[:, 0] < width - 2) & (pixel[:, 1] >= 2) & (pixel[:, 1] < height - 2)
        selected, xy, pixel = selected[inside], xy[inside], pixel[inside]
        depth = depths[-1][pixel[:, 1], pixel[:, 0]]
        matched = (depth > 0.) & (abs(depth - camera[selected, 2]) < .012)
        selected, xy = selected[matched], xy[matched]
        if not len(selected):
            continue

        points = np.zeros((len(selected), len(depths), 3))
        points[:, -1] = queries[selected]
        accepted = np.ones(len(selected), dtype=bool)
        roundtrip = np.zeros(len(selected))
        for frame in range(len(depths) - 2, -1, -1):
            live = np.flatnonzero(accepted)
            if not len(live):
                break
            original = xy[live, None]
            previous, status, _ = cv2.calcOpticalFlowPyrLK(rgb[frame + 1], rgb[frame], original, None,
                                                         winSize=(15, 15), maxLevel=2)
            if previous is None:
                accepted[live] = False
                break
            restored, back_status, _ = cv2.calcOpticalFlowPyrLK(rgb[frame], rgb[frame + 1], previous, None,
                                                              winSize=(15, 15), maxLevel=2)
            if restored is None:
                accepted[live] = False
                break
            error = np.linalg.norm(restored[:, 0] - original[:, 0], axis=1)
            coordinate = previous[:, 0]
            finite = np.isfinite(coordinate).all(axis=1)
            pixel = np.rint(np.where(finite[:, None], coordinate, 0.)).astype(int)
            column = pixel[:, 0].clip(1, width - 2)
            row = pixel[:, 1].clip(1, height - 2)
            depth = depths[frame][row, column]
            neighbors = depths[frame][row[:, None] + np.array([0, 0, -1, 1]),
                                      column[:, None] + np.array([-1, 1, 0, 0])]
            reliable = finite & (status[:, 0] > 0) & (back_status[:, 0] > 0) & (error < .75)
            reliable &= (column == pixel[:, 0]) & (row == pixel[:, 1]) & (depth > 0.)
            reliable &= ((neighbors > 0.) & (abs(neighbors - depth[:, None]) < .025)).sum(-1) >= 3
            xy[live] = coordinate
            optical = np.column_stack((xy[live], np.ones(len(live)))) @ np.linalg.inv(intrinsics[frame]).T * depth[:, None]
            world = optical @ poses[frame, :3, :3].T + poses[frame, :3, 3]
            reliable &= np.linalg.norm(world - points[live, frame + 1], axis=1) < 6 * (times[frame + 1] - times[frame])
            points[live, frame] = world
            accepted[live] = reliable
            roundtrip[live] += error
        local = np.flatnonzero(accepted)
        if not len(local):
            continue
        relative_time = times - times[-1]
        scale = -relative_time[0]
        normalized_time = relative_time / scale
        design = np.column_stack((normalized_time, .5 * normalized_time ** 2))
        regularized = design.T @ design + np.diag([0., .025])
        regression = np.linalg.solve(regularized, design.T)
        offset = points[local] - points[local, -1:]
        fitted = np.einsum('ij,pjk->pik', regression, offset)
        error = np.linalg.norm(np.einsum('ij,pjk->pik', design, fitted) - offset, axis=-1).max(-1)
        score = error + .004 * roundtrip[local]
        good = (error < .017) & (score < best[selected[local]])
        target = selected[local[good]]
        derivatives = fitted[good]
        age = ages[target, None]
        rate = np.clip(derivatives[:, 1] / scale**2, -25., 25.)
        velocity[target] = np.clip(derivatives[:, 0] / scale + age * rate, -6., 6.)
        acceleration[target] = rate
        best[target] = score[good]
        usable[target] = True
    return velocity, acceleration, usable


def evaluate_tracks(raw, families, output):
    from .markov_fast_observation import delivered_camera_history, fast_state
    from .workbench_data import WorkbenchEpisode
    from .workbench_learning import write_json
    from .workbench_training_audit import statistics

    if output.exists():
        raise FileExistsError(output)
    reports = {}
    for seed in families:
        directory = raw / f'{seed}_push_drop'
        episode = WorkbenchEpisode.load(directory / 'episode.npz')
        with np.load(directory / 'sensors.npz', allow_pickle=False) as archive:
            sensors = {name: archive[name] for name in ('rgb', 'depth', 'camera_times', 'camera_pose')}
        speed = np.linalg.norm(episode.current_velocity, axis=-1)
        observed = (episode.times[:, None] - episode.inputs['query_age']) > episode.metadata['scene_offline']['release_at_s'] + .08
        falling = (episode.material_labels == 2) & (episode.current_mask > .5) & (episode.inputs['point_valid'] > .5)
        falling &= (speed > .2) & observed
        metrics = {key: [] for key in ('old_velocity_mps', 'track_velocity_mps', 'all_old_velocity_mps', 'hybrid_velocity_mps',
                                       'raw_position_m', 'track_position_m')}
        for window in np.flatnonzero(falling.any(-1)):
            inputs = {key: value[window] for key, value in episode.inputs.items()}
            inputs = delivered_camera_history(inputs, sensors, episode.times[window])
            baseline = fast_state(inputs)[:, 3:6]
            velocity, acceleration, valid = track_motion(inputs)
            selected = falling[window]
            matched = selected & valid
            target = episode.current_velocity[window]
            old_error = np.linalg.norm(baseline - target, axis=-1)
            track_error = np.linalg.norm(velocity - target, axis=-1)
            age = inputs['query_age'][:, None]
            projected = inputs['queries'] + age * velocity - .5 * age**2 * acceleration
            truth = episode.current_points[window]
            metrics['old_velocity_mps'].extend(old_error[matched].tolist())
            metrics['track_velocity_mps'].extend(track_error[matched].tolist())
            metrics['all_old_velocity_mps'].extend(old_error[selected].tolist())
            metrics['hybrid_velocity_mps'].extend(np.where(valid, track_error, old_error)[selected].tolist())
            metrics['raw_position_m'].extend(np.linalg.norm(inputs['queries'][matched] - truth[matched], axis=-1).tolist())
            metrics['track_position_m'].extend(np.linalg.norm(projected[matched] - truth[matched], axis=-1).tolist())
        reports[str(seed)] = {key: statistics(values) for key, values in metrics.items()}
    write_json(output, reports)


if __name__ == '__main__':
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--families', type=int, nargs='+', required=True)
    args = parser.parse_args()
    evaluate_tracks(args.raw, args.families, args.output)
