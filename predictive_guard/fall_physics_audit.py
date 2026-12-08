"""Offline checks for unsupported stops and finite observed support."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .markov_experiment import CachedWindows, freeze
from .markov_models import CoupledMarkovDynamics, MarkovConfig, patch_mean
from .markov_motion_coverage import evaluate
from .markov_motion_delay import moving_fall, prepare_motion
from .markov_support import depth_support
from .recurrent_contact import ContactConfig, RecurrentContactDynamics, prepare_geometry
from .recurrent_contact_study import prepare_features, verify_supervision
from .workbench_data import WorkbenchEpisode
from .workbench_learning import write_json


NEW_FAMILIES = (10200, 10201, 10202, 10203, 10204, 10205)
CONFIRMATION_FAMILIES = (10210, 10211, 10212, 10213)


def observed_plane_samples(batch):
    """Use only measured points agreeing with the fitted support plane."""
    xyz = batch['observation'][..., 15:18]
    plane = batch['support_plane']
    separation = (xyz * plane[:, None, :3]).sum(-1) + plane[:, None, 3]
    valid = (batch['point_valid'] > .5) & (separation.abs() < .018) & (plane[:, None, 4] > .25)
    return xyz, valid


def dense_support(inputs, indices):
    planes, points = [], []
    for window in indices:
        depth, poses, intrinsics = (inputs[key][window, -1] for key in ('depth', 'camera_pose', 'camera_intrinsic'))
        plane, candidate = depth_support(depth, poses, intrinsics, inputs['camera_valid'][window, -1])
        planes.append(plane)
        points.append(candidate)
    count = max(map(len, points), default=0)
    padded = np.zeros((len(indices), count, 3), dtype=np.float32)
    mask = np.zeros((len(indices), count), dtype=bool)
    for row, xyz in enumerate(points):
        padded[row, :len(xyz)] = xyz
        mask[row, :len(xyz)] = True
    return torch.tensor(np.array(planes)), torch.tensor(padded), torch.tensor(mask)


def supported_footprint(points, crossing, geometry):
    """Check local depth coverage under the crossing patch, without extrapolating a plane."""
    normal = geometry['normal']
    support, valid = geometry['support_xyz'], geometry['support_valid']
    # Search only the nearest estimated crossing sample per query. The signed
    # distance and side of the plane are handled by the integration itself.
    impact = (crossing <= 0.).int().argmax(1)
    at_impact = points.gather(1, impact[:, None, :, None].expand(-1, 1, -1, 3)).squeeze(1)
    offset = at_impact[:, :, None] - support[:, None]
    tangent = offset - (offset * normal[:, :, None]).sum(-1, keepdim=True) * normal[:, :, None]
    nearby = (tangent.square().sum(-1) < .08 ** 2) & valid[:, None]
    return (crossing <= 0.).any(1) & (nearby.sum(-1) >= 2)


def estimated_plane_filter(points, gap, geometry):
    return geometry['plane_known']


def evidence_of_fall(geometry):
    history = geometry['sequence'][..., :5]
    stamp, present = history[..., 3], history[..., 4] > .5
    dt = stamp[..., 1:] - stamp[..., :-1]
    dz = history[..., 1:, 2] - history[..., :-1, 2]
    available = (dt > .005) & present[..., 1:] & present[..., :-1]
    descending = available & (dz < -.25 * dt)
    consistent = descending.sum(-1) >= 2
    consistent = patch_mean(consistent[..., None].to(dt.dtype), geometry['labels'], geometry['valid'])[..., 0] >= .5
    return consistent & (geometry['linear'][..., 2] < -.45) & (geometry['valid'] > .5)


@torch.no_grad()
def trace_stopped_window(backbone, data):
    for index, (record, window) in enumerate(data.indices):
        if window != 54 or data.records[record][0].name != '9912_push_drop':
            continue
        batch = {key: value.unsqueeze(0) for key, value in data[index].items()}
        state = backbone.posterior(batch)
        result = backbone.rollout(batch, **state)
        falling = moving_fall(batch)[0] & (batch['supervision_mask'][0, 3] > .5)
        if not falling.any():
            raise ValueError('archived failure points missing')
        modes = result['modes'][0, :4, falling].softmax(-1)
        actual_velocity = batch['target_endpoint_velocity'][0, :4, falling, 2]
        predicted_velocity = result['endpoint_velocity'][0, :4, falling, 2]
        return dict(recording='9912_push_drop', window=54, points=int(falling.sum()),
                    learned_gravity_mps2=backbone.environment.gravity.tolist(),
                    initial_vertical_speed_mps=float(state['velocity'][0, falling, 2].median()),
                    initial_target_vertical_speed_mps=float(batch['target_current_velocity'][0, falling, 2].median()),
                    steps=[dict(learned_modes=['rest', 'free', 'contact'], probability_mean=modes[i].mean(0).tolist(),
                                vertical_predicted_mps=float(predicted_velocity[i].median()),
                                vertical_target_mps=float(actual_velocity[i].median())) for i in range(4)])
    raise ValueError('archived failure window missing')


@torch.no_grad()
def compare(backbone, contact, dataset, source):
    records = prepare_features(backbone, dataset, source)
    check = {}
    for path, values in dataset.records:
        record = records[path.name]
        episode = WorkbenchEpisode.load(source / path.name / 'episode.npz')
        falling = ((values['loss_material'] == 2) & (values['observed'] > .5)
                   & (values['target_current_mask'] > .5) & (values['point_valid'] > .5)
                   & (np.linalg.norm(values['target_current_velocity'], axis=-1) > .2)).any(-1)
        selected = np.flatnonzero(falling | (np.arange(len(falling)) % 12 == 0))
        outputs = {name: [] for name in ('recurrent', 'fall_without_plane', 'finite_support', 'dense_support')}
        counts = dict(falling_points=int(record['fall'].sum()), previously_active=int((record['active'][:, None] & record['fall']).sum()),
                      newly_active=0, other_points_newly_active=0, dense_active=0, dense_plane_confidence=[])
        for offset in range(0, len(selected), 4):
            indices = selected[offset:offset + 4]
            region = slice(offset, offset + len(indices))
            geometry = {key: value[region] for key, value in record.items()}
            observation = torch.tensor(values['observation'][indices])
            plane = torch.tensor(values['support_plane'][indices])
            xyz, support_valid = observed_plane_samples(dict(observation=observation, support_plane=plane,
                                                            point_valid=geometry['valid']))
            geometry.update(support_xyz=xyz, support_valid=support_valid,
                            plane_known=(plane[:, None, 4] > .25).expand_as(geometry['valid']))
            horizon = geometry['target'].shape[1]
            old_active = geometry['active'][:, None]
            airborne = evidence_of_fall(geometry)
            new_active = (airborne & ~geometry['active'] & ~geometry['plane_known'])[:, None]
            counts['newly_active'] += int((geometry['fall'] & new_active).sum())
            counts['other_points_newly_active'] += int((geometry['valid_mask'] & new_active & ~geometry['fall']).sum())
            baseline = geometry['baseline']
            old, _, _ = contact(geometry, horizon)
            gravity, _, _ = contact(geometry, horizon, support_filter=estimated_plane_filter)
            finite, _, _ = contact(geometry, horizon, support_filter=supported_footprint)
            outputs['recurrent'].append(torch.where(old_active[..., None], old, baseline))
            outputs['fall_without_plane'].append(torch.where(new_active[..., None], gravity, outputs['recurrent'][-1]))
            outputs['finite_support'].append(torch.where((old_active | new_active)[..., None], finite, baseline))
            dense_plane, dense_xyz, dense_valid = dense_support(episode.inputs, indices)
            valid_plane = dense_plane[:, 4] > .25
            sensor_batch = dict(observation=observation, point_valid=geometry['valid'], patch_labels=geometry['labels'],
                                joint_state=torch.tensor(values['joint_state'][indices]),
                                past_actions=torch.tensor(values['past_actions'][indices]),
                                actions=torch.tensor(values['actions'][indices]), support_plane=dense_plane)
            dense_geometry, _ = prepare_geometry(backbone, sensor_batch)
            dense_geometry.update(support_xyz=dense_xyz, support_valid=dense_valid)
            predicted, _, _ = contact(dense_geometry, horizon, support_filter=supported_footprint)
            dense_active = dense_geometry['active'][:, None] & valid_plane[:, None, None]
            counts['dense_active'] += int((dense_active & geometry['fall']).sum())
            counts['dense_plane_confidence'].extend(dense_plane[:, 4].tolist())
            outputs['dense_support'].append(torch.where(dense_active[..., None], predicted, outputs['recurrent'][-1]))
        record.update({key: torch.cat(value) for key, value in outputs.items()})
        check[path.name] = counts
    variants = ('baseline', 'physical', 'recurrent', 'fall_without_plane', 'finite_support', 'dense_support')
    metrics = evaluate(records, variants=variants)
    free_flight = {}
    for variant in variants:
        free_flight[variant] = {}
        for name, record in records.items():
            velocity = torch.diff(record[variant][..., 2], dim=1) / backbone.config.period_s
            actual = record['target_velocity'][:, 1:, :, 2]
            supported = record['fall'][:, 1:] & record['fall'][:, :-1] & (record['phase'][:, 1:, None] == 0)
            still_falling = supported & (actual < -.6)
            stopped = still_falling & (velocity > -.15)
            free_flight[variant][name] = dict(observed_freefall_intervals=int(still_falling.sum()),
                                              predicted_stop_or_upward_intervals=int(stopped.sum()))
    return dict(metrics=metrics, activation=check, free_flight_stop_audit=free_flight,
                policy='fixed audit variants; candidate selection requires independent evaluation')


def run(checkpoint, previous, latest, raw, output, trace_only=False, prepared=None, families=NEW_FAMILIES):
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=False)
    freeze(output)
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    backbone = CoupledMarkovDynamics(MarkovConfig(**saved['config'])).eval()
    backbone.load_state_dict(saved['state_dict'])
    original_window = trace_stopped_window(backbone, CachedWindows(previous / 'round1' / 'cache', [9912]))
    write_json(output / 'legacy_stop.json', original_window)
    if trace_only:
        return
    protocol = json.loads((latest / 'protocol.json').read_text())
    selection = json.loads((latest / 'selection.json').read_text())
    developed = set(saved['training_families']) | set(protocol['training'] + protocol['validation'] + protocol['held_out'])
    if set(families) & developed:
        raise ValueError('audit families overlap archived model development')
    write_json(output / 'label_checks.json', verify_supervision(raw, families))
    cache = prepare_motion(raw, output, families) if prepared is None else prepared / 'cache'
    dataset = CachedWindows(cache, families)
    contact = RecurrentContactDynamics(ContactConfig(**protocol['contact_config'])).eval()
    contact.load_state_dict(torch.load(latest / (selection['best_learned'] + '.pt'), weights_only=True, map_location='cpu'))
    report = compare(backbone, contact, dataset, raw)
    report['families'] = list(families)
    write_json(output / 'comparison.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--latest', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trace-only', action='store_true')
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--confirmation', action='store_true')
    args = parser.parse_args()
    families = CONFIRMATION_FAMILIES if args.confirmation else NEW_FAMILIES
    run(args.checkpoint, args.previous, args.latest, args.raw, args.output, args.trace_only, args.prepared, families)
