"""Offline audit of dynamic supervision and query sources in a frozen cache."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .markov_expansion import precontact_targets
from .workbench_learning import write_json
from .workbench_training_audit import statistics


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def audit_record(cache, row):
    directory = cache / 'arrays' / row['recording']
    values = {}
    for key, digest in row['channels'].items():
        path = directory / f'{key}.npy'
        if checksum(path) != digest:
            raise ValueError(f'cache digest mismatch: {path}')
        values[key] = np.load(path, mmap_mode='r', allow_pickle=False)
        if not np.isfinite(values[key]).all():
            raise ValueError(f'nonfinite channel: {path}')
    source = Path(row['raw_source'])
    source_episode = source / 'episode.npz'
    if checksum(source_episode) != row['raw_episode_sha256']:
        raise ValueError(f'raw episode digest mismatch: {source_episode}')
    with np.load(source_episode, allow_pickle=False) as episode:
        metadata = json.loads(str(episode['metadata'].item()))
        times = episode['times']
        labels = episode['material_labels']
        velocity = episode['current_velocity']
        step_velocity = episode['endpoint_velocity']
        valid = episode['input_point_valid'] > .5
        age = episode['input_query_age']
        contacts = metadata['contact_times_s']
        step_dt = 1 / metadata['config']['frequency']
        masks = precontact_targets(times, labels, contacts, step_dt, step_velocity.shape[1],
                                   episode['horizon_valid'], episode['current_mask'], episode['supervision_mask'])
        expected = dict(masks, loss_material=labels, point_valid=valid, target_current_velocity=velocity,
                        target_current_points=episode['current_points'], target_endpoint_velocity=step_velocity,
                        target_points=episode['truth_points'], target_velocity=episode['truth_velocity'],
                        target_joint=episode['truth_joint'], target_horizon_valid=episode['horizon_valid'],
                        actions=episode['actions'], joint_state=episode['input_joint_state'],
                        past_actions=episode['input_past_actions'])
        release = metadata['scene_offline']['release_at_s']
        capture = times[:, None] - age
        expected['observed'] = capture > release + .08
        for key, array in expected.items():
            if not np.array_equal(values[key], array.astype(values[key].dtype, copy=False)):
                raise ValueError(f'raw-to-cache disagreement: {row["recording"]}/{key}')
        if not np.array_equal(values['observation'][..., :3], episode['input_queries']):
            raise ValueError(f'query geometry mismatch: {row["recording"]}')
        displacement = np.diff(np.concatenate((expected['target_current_points'][:, None],
                                               expected['target_points']), axis=1), axis=1) / step_dt
        supervised = (masks['supervision_mask'] > .5) & valid[:, None]
        interval_error = np.linalg.norm(displacement - expected['target_velocity'], axis=-1)[supervised]
        moving = (labels == 2) & valid & (np.linalg.norm(velocity, axis=-1) > .2)
        cohort = moving & expected['observed'] & (masks['target_current_mask'] > .5)
        eligible = cohort[:, None] & supervised
        early = moving & (capture > release) & ~expected['observed']
        early &= (masks['target_before_robot_contact'] > .5)[:, None]
        previous = np.concatenate((velocity[:, None], step_velocity[:, :-1]), axis=1)
        change = step_velocity - previous
        deviation = np.linalg.norm(change - np.array([0., 0., -9.81 * step_dt]), axis=-1)
        sudden = (deviation > .75) & eligible
        before_end = times + .4 < (contacts[0] if contacts else np.inf) - 1e-7
        possible = cohort.any(-1) & before_end
        possible &= times + .4 <= times[-1] + step_dt + 1e-7
        full = eligible[:, -1].any(-1)
        previous_audit = json.loads((source / 'supervision_audit.json').read_text())
        counts = previous_audit['counts']
        if previous_audit['episode_sha256'] != row['raw_episode_sha256']:
            raise ValueError(f'archived physical audit does not match: {source}')
        with np.load(source / 'offline_truth.npz', allow_pickle=False) as truth:
            references = truth['query_references']
        raw_point_error = np.linalg.norm(episode['input_queries'] - expected['target_current_points'], axis=-1)
    result = dict(recording=row['recording'], motion_windows=int(cohort.any(-1).sum()),
                  by_step_windows=eligible.any(-1).sum(0).tolist(), by_step_points=eligible.sum((0, 2)).tolist(),
                  early_motion_windows=int(early.any(-1).sum()), early_motion_only_windows=int((early.any(-1) & ~cohort.any(-1)).sum()),
                  full_windows_if_reissued=int(possible.sum()), full_windows=int(full.sum()),
                  sudden_windows=int(sudden.any((1, 2)).sum()),
                  static_or_moving_before_robot_contact=bool(contacts),
                  max_interval_velocity_error_mps=float(interval_error.max(initial=0)),
                  archived_off_surface_points={label: counts[f'{label}_off_surface_above_1cm'] for label in ('cube', 'fan')})
    sensor = {}
    for name, mask in (('fixed_depth', references[..., 0] == 0), ('wrist_depth', references[..., 0] == 1),
                       ('lidar', references[..., 0] < 0)):
        selected = cohort & mask
        sensor[name] = (age[selected], raw_point_error[selected])
    return result, sensor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cache = args.data
    spec = json.loads((cache / 'split.json').read_text())
    families = {name: set(group) for name, group in spec['families'].items()}
    if families['train'] & families['validation'] or families['test'] & (families['train'] | families['validation']):
        raise ValueError('family leakage')
    rows = json.loads((cache / 'complete.json').read_text())['recordings']
    report = dict(split_sha256=checksum(cache / 'split.json'), complete_sha256=checksum(cache / 'complete.json'),
                  sudden_definition='supervised falling point endpoint velocity change minus gravity impulse >0.75 m/s in 50 ms; a proxy, not verified contact',
                  full_windows_if_reissued_definition='observed moving and another 0.4 s before first robot contact and available recorded duration; hypothetical opportunities, not training examples',
                  test_predictions_used=False)
    with args.output.open('x'):
        pass
    for group in ('train', 'validation'):
        recordings, sources = [], {}
        for row in rows:
            family = int(row['recording'].split('_')[0])
            if family not in families[group]:
                continue
            result, sensor = audit_record(cache, row)
            recordings.append(result)
            for name, pair in sensor.items():
                sources.setdefault(name, []).append(pair)
        report[group] = dict(recordings=recordings, sensor={
            name: dict(age_s=statistics(np.concatenate([pair[0] for pair in pairs])),
                       raw_to_current_m=statistics(np.concatenate([pair[1] for pair in pairs])))
            for name, pairs in sources.items()})
        write_json(args.output, report)
        print(f'Audited {group}: {len(recordings)} recordings', flush=True)


if __name__ == '__main__':
    main()
