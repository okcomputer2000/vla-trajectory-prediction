"""Train controlled motion-sampling and temporal-residual comparisons."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .markov_experiment import CachedWindows, freeze, prepare_record
from .markov_expansion import checksum, write_arrays
from .markov_models import CoupledMarkovDynamics, MarkovConfig, initialize_compatible
from .workbench_data import CONTACT_DIVERSITY_PROTOCOL, FALL_AUDIT_PROTOCOL, MOTION_COVERAGE_PROTOCOL, MOVING_DEPTH_PROTOCOL, WorkbenchEpisode
from .workbench_learning import write_json
from .workbench_readiness import audit_recording
from .workbench_training_audit import audit_camera_pose, statistics


PERIOD = .05


def prepare_motion(raw, output, families):
    cache = output / 'cache'
    derived = output / 'derived'
    derived.mkdir()
    reports = []
    for seed in families:
        name = f'{seed}_push_drop'
        directory = raw / name
        manifest = json.loads((directory / 'manifest.json').read_text())['sha256']
        if any(checksum(directory / key) != value for key, value in manifest.items()):
            raise ValueError(f'raw recording changed after audit: {name}')
        episode = WorkbenchEpisode.load(directory / 'episode.npz')
        if episode.metadata['protocol'] not in (MOVING_DEPTH_PROTOCOL, MOTION_COVERAGE_PROTOCOL, CONTACT_DIVERSITY_PROTOCOL, FALL_AUDIT_PROTOCOL):
            raise ValueError('expected moving-arm depth-first source')
        report = audit_recording(directory)
        if episode.metadata['protocol'] in (MOTION_COVERAGE_PROTOCOL, CONTACT_DIVERSITY_PROTOCOL, FALL_AUDIT_PROTOCOL):
            report['camera_pose_provenance'] = audit_camera_pose(directory)
        measured_speed = np.linalg.norm(episode.inputs['joint_state'][:, -1, 9:16], axis=-1)
        report['measured_arm_moving_windows'] = int((measured_speed > .15).sum())
        write_json(output / (name + '_readiness.json'), report)
        prepare_record((directory, derived, True, True))
        reports.append(write_arrays(derived / (name + '.npz'), directory, cache))
    write_json(cache / 'complete.json', dict(recordings=reports))
    return cache


def moving_fall(sample):
    return ((sample['loss_material'] == 2) & (sample['point_valid'] > .5)
            & (sample['observed'] > .5) & (sample['target_current_mask'] > .5)
            & (sample['target_current_velocity'].norm(dim=-1) > .2))


def motion_pools(dataset):
    pools = {'fall': [], 'robot': [], 'background': []}
    for record_index, (path, values) in enumerate(dataset.records):
        valid = (values['point_valid'] > .5) & (values['target_current_mask'] > .5)
        velocity = np.linalg.norm(values['target_current_velocity'], axis=-1)
        falling = ((values['loss_material'] == 2) & valid & (values['observed'] > .5)
                   & (velocity > .2) & (values['supervision_mask'] > .5).any(axis=1)).any(-1)
        robot = np.linalg.norm(values['joint_state'][:, -1, 9:16], axis=-1) > .15
        name = path.name
        for window in range(len(falling)):
            item = (record_index, window, name)
            if falling[window]:
                pools['fall'].append(item)
            if robot[window]:
                pools['robot'].append(item)
            if not falling[window]:
                pools['background'].append(item)
    return pools


def group_batch(dataset, choices):
    return torch.utils.data.default_collate([
        {key: torch.tensor(value[window], dtype=torch.long if key == 'loss_material' else torch.float32)
         for key, value in dataset.records[record][1].items()}
        for record, window, _ in choices
    ])


def fit(model, dataset, pools, steps, motion_sampling, seed):
    model.requires_grad_(False)
    robot_head = model.system.transition[-1].requires_grad_(True)
    environment_head = model.environment.transition[-1].requires_grad_(True)
    parameters = [dict(params=robot_head.parameters(), lr=1e-4),
                  dict(params=environment_head.parameters(), lr=8e-5)]
    if model.config.delay_residual:
        parameters.append(dict(params=model.environment.delay_residual.requires_grad_(True).parameters(), lr=8e-4))
    optimizer = torch.optim.AdamW(parameters, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    all_rows = [(record, window, dataset.records[record][0].name) for record, window in dataset.indices]
    counts, losses = {}, []
    seen_fall = seen_robot = 0
    moving_families = {row[2] for row in pools['fall']}
    family_counts = {name: sum(row[2] == name for row in pools['fall']) for name in moving_families}
    weights = np.array([1 / family_counts[row[2]] for row in pools['fall']])
    weights /= weights.sum()
    for step in range(steps):
        if motion_sampling:
            selections = (('fall', 2, weights), ('robot', 1, None), ('background', 1, None))
            choices = [pools[category][index] for category, size, probability in selections
                       for index in rng.choice(len(pools[category]), size, p=probability)]
        else:
            choices = [all_rows[index] for index in rng.choice(len(all_rows), 4)]
        for row in choices:
            counts[row] = counts.get(row, 0) + 1
        batch = group_batch(dataset, choices)
        falling = moving_fall(batch)
        seen_fall += int(falling.any(-1).sum())
        seen_robot += int((batch['joint_state'][:, -1, 9:16].norm(dim=-1) > .15).sum())
        state = model.posterior(batch)
        prediction = model.rollout(batch, **state)
        valid = (batch['supervision_mask'] > .5) & (batch['point_valid'][:, None] > .5)
        motion = falling[:, None] | ((batch['loss_material'] == 1)[:, None] & (batch['target_velocity'].norm(dim=-1) > .05))
        weight = valid * (1. + 8. * motion)
        point_error = (prediction['points'] - batch['target_points']).norm(dim=-1)
        losses_by_horizon = (point_error.square() * weight).sum((0, 2)) / weight.sum((0, 2)).clamp_min(1.)
        target_links, _ = model.kinematics(batch['target_joint'][..., :9])
        robot_error = (prediction['links'] - target_links).norm(dim=-1).amax(-1)
        valid_robot = batch['target_horizon_valid']
        speed_error = (state['velocity'] - batch['target_current_velocity']).square().sum(-1)
        position_error = (state['position'] - batch['target_current_points']).square().sum(-1)
        current = ((position_error + .015 * speed_error) * falling).sum() / falling.sum().clamp_min(1)
        endpoint = batch['target_endpoint_velocity'][:, 0]
        start_velocity = batch['target_current_velocity']
        interval = batch['target_velocity'][:, 0]
        smooth = ((endpoint + start_velocity) / 2 - interval).norm(dim=-1) * PERIOD < .006
        smooth &= falling & valid[:, 0]
        average_acceleration = (endpoint - start_velocity) / PERIOD
        acceleration = F.smooth_l1_loss(state['acceleration'] / 10, average_acceleration / 10, reduction='none').sum(-1)
        loss = losses_by_horizon.mean() + 6. * (robot_error.square() * valid_robot).sum() / valid_robot.sum().clamp_min(1.)
        loss = loss + .75 * current
        if model.config.delay_residual:
            loss = loss + .001 * (acceleration * smooth).sum() / smooth.sum().clamp_min(1)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite motion-forecast loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_((parameter for parameter in model.parameters() if parameter.requires_grad),
                                      2., error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 8 == 0:
            print(f'updates={step + 1} loss={losses[-1]:.6f}', flush=True)
    return dict(total_draws=steps * 4, unique_windows=len(counts), repeated_draws=steps * 4 - len(counts),
                fall_draws=seen_fall, moving_arm_draws=seen_robot, loss=losses)


@torch.inference_mode()
def evaluate_motion(model, data, new_families):
    result = {}
    for path, values in data.records:
        family = int(path.name.split('_')[0])
        if family in new_families:
            mask = np.linalg.norm(values['joint_state'][:, -1, 9:16], axis=-1) > .15
        else:
            mask = (((values['loss_material'] == 2) & (values['observed'] > .5)
                     & (values['target_current_mask'] > .5)
                     & (np.linalg.norm(values['target_current_velocity'], axis=-1) > .2)).any(-1)
                    | (np.arange(len(values['actions'])) % 8 == 0))
        for start in range(0, int(mask.sum()), 4):
            indices = np.flatnonzero(mask)[start:start + 4]
            batch = {key: torch.tensor(value[indices], dtype=torch.long if key == 'loss_material' else torch.float32)
                     for key, value in values.items()}
            state = model.posterior(batch)
            prediction = model.rollout(batch, **state)
            falling = moving_fall(batch)
            valid = batch['supervision_mask'] > .5
            links, _ = model.kinematics(batch['target_joint'][..., :9])
            errors = (prediction['points'] - batch['target_points']).norm(dim=-1)
            arm = (prediction['links'] - links).norm(dim=-1).amax(-1)
            current = (state['position'] - batch['target_current_points']).norm(dim=-1)
            speed = (state['velocity'] - batch['target_current_velocity']).norm(dim=-1)
            items = {'fall_current_m': current[falling], 'fall_speed_mps': speed[falling]}
            for step in range(model.config.horizon):
                ms = 50 * (step + 1)
                items[f'fan_{ms}ms_m'] = errors[:, step][falling & valid[:, step]]
                items[f'arm_{ms}ms_m'] = arm[:, step][batch['target_horizon_valid'][:, step] > .5]
                cube = (batch['loss_material'] == 1) & (batch['point_valid'] > .5)
                cube &= valid[:, step] & (batch['target_velocity'][:, step].norm(dim=-1) > .05)
                items[f'cube_{ms}ms_m'] = errors[:, step][cube]
            for name, values_tensor in items.items():
                result.setdefault(name, {}).setdefault(family, []).extend(values_tensor.tolist())
    return {key: dict(pooled=statistics([value for rows in families.values() for value in rows]),
                      by_family={str(family): statistics(rows) for family, rows in families.items() if rows})
            for key, families in result.items()}


def merge_records(first, second):
    offset = len(first.records)
    first.records.extend(second.records)
    first.indices.extend((offset + record, window) for record, window in second.indices)
    return first


def run(baseline, raw, output, steps):
    if steps < 1:
        raise ValueError('positive training budget required')
    fixed = baseline / 'cache'
    split = json.loads((fixed / 'split.json').read_text())['families']
    train_new, validation_new = [9910, 9911], [9912, 9913]
    if set(train_new + validation_new) & set(sum(split.values(), [])):
        raise ValueError('motion split overlaps archived families')
    output.mkdir(parents=True, exist_ok=False)
    freeze(output)
    checkpoint = baseline / 'train_message' / 'best.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = MarkovConfig(**saved['config'])
    if set(saved['training_families']) != set(split['train']):
        raise ValueError('base checkpoint training split mismatch')
    write_json(output / 'protocol.json', dict(checkpoint_sha256=checksum(checkpoint), archived=split,
        new_train=train_new, new_validation=validation_new, steps=steps, training_with_replacement=True,
        same_batches_for_motion_and_residual=True, reserved_test_used=False))
    new_cache = prepare_motion(raw, output, train_new + validation_new)
    torch.set_num_threads(2)
    training = merge_records(CachedWindows(fixed, split['train']), CachedWindows(new_cache, train_new))
    validation = {'archived': CachedWindows(fixed, split['validation']), 'moving_arm': CachedWindows(new_cache, validation_new)}
    pools = motion_pools(training)
    report = {}
    for name in ('frozen', 'ordinary', 'motion', 'motion_delay'):
        torch.manual_seed(23)
        candidate = replace(config, delay_residual=name == 'motion_delay')
        model = CoupledMarkovDynamics(candidate)
        initialize_compatible(model, saved['state_dict'])
        print(name, flush=True)
        fit_report = fit(model, training, pools, steps, name != 'ordinary', seed=23) if name != 'frozen' else None
        report[name] = dict(training=fit_report, metrics={key: evaluate_motion(model.eval(), data, validation_new)
                                                        for key, data in validation.items()})
        if fit_report is not None:
            torch.save(dict(config=asdict(candidate), state_dict=model.state_dict(),
                            training_families=split['train'] + train_new), output / (name + '.pt'))
        write_json(output / 'comparison.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=32)
    args = parser.parse_args()
    run(args.baseline, args.raw, args.output, args.steps)
