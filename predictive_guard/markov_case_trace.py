"""Trace a single recorded case through the baseline and support predictors."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .fall_physics_audit import dense_support, supported_footprint
from .markov_experiment import CachedWindows
from .markov_five_cm import reanchor
from .markov_models import CoupledMarkovDynamics, MarkovConfig
from .markov_motion_delay import moving_fall
from .recurrent_contact import ContactConfig, RecurrentContactDynamics, prepare_geometry
from .rgbd_rigid_motion import extend_geometry, registered_geometry
from .workbench_data import WorkbenchEpisode
from .workbench_learning import write_json


def load_models(checkpoint, latest):
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    protocol = json.loads((latest / 'protocol.json').read_text())
    selection = json.loads((latest / 'selection.json').read_text())
    model = CoupledMarkovDynamics(MarkovConfig(**saved['config'])).eval()
    model.load_state_dict(saved['state_dict'])
    contact = RecurrentContactDynamics(ContactConfig(**protocol['contact_config'])).eval()
    contact.load_state_dict(torch.load(latest / (selection['best_learned'] + '.pt'), weights_only=True, map_location='cpu'))
    return model, contact


def vector_average(values, mask):
    return values[mask].mean(0).tolist()


@torch.inference_mode()
def trace(model, contact, data, source, friction=0.):
    episode = WorkbenchEpisode.load(source / 'episode.npz')
    with np.load(source / 'offline_truth.npz', allow_pickle=False) as truth:
        fan = truth['body_names'].tolist().index('falling_body')
        positions = truth['body_positions'][:, fan]
        twists = truth['body_velocity'][:, fan]
        steps = truth['times']
        refs = truth['query_references']
    results = []
    for row, (record, window) in enumerate(data.indices):
        _, values = data.records[record]
        if not ((values['loss_material'][window] == 2) & (values['observed'][window] > .5)
                & (np.linalg.norm(values['target_current_velocity'][window], axis=-1) > .2)).any():
            continue
        batch = {key: value.unsqueeze(0) for key, value in data[row].items()}
        fall = moving_fall(batch)[0]
        if not fall.any():
            continue
        horizon, period = model.config.horizon, model.config.period_s
        time = float(episode.times[window])
        initial_step = int(np.argmin(abs(steps - time)))
        observed, posterior = prepare_geometry(model, batch)
        baseline = model.rollout(batch, **posterior)
        previous, _, _ = contact(observed, horizon)
        previous = torch.where(observed['active'][:, None, :, None], previous, baseline['points'])
        plane, xyz, mask = dense_support(episode.inputs, [window])
        geometry, state = prepare_geometry(model, dict(batch, support_plane=plane))
        geometry.update(support_xyz=xyz, support_valid=mask)
        selected = fall[None, :, None]
        position = torch.where(selected, batch['target_current_points'], state['position'])
        velocity = torch.where(selected, batch['target_current_velocity'], state['velocity'])
        sample = dict(window=window, decision_s=time, points=int(fall.sum()), active=int((fall & geometry['active'][0]).sum()),
                      depth_points=int((refs[window, fall, 0] >= 0).sum()),
                      initial=dict(measured=vector_average(batch['observation'][0, :, 15:18], fall),
                                   estimated=vector_average(state['position'][0], fall),
                                   true=vector_average(position[0], fall),
                                   estimated_velocity=vector_average(state['velocity'][0], fall),
                                   true_velocity=vector_average(velocity[0], fall)),
                      plane=plane[0].tolist(), trajectory=[])
        options = dict(baseline=baseline['points'], recurrent=previous)
        continuation, _, _ = contact(geometry, horizon, support_filter=supported_footprint, continue_after_impact=True)
        options['contact_continuation'] = torch.where(geometry['active'][:, None, :, None], continuation, previous)
        sample['initial']['estimated_patch_spin_radps'] = vector_average(geometry['spin'][0].norm(dim=-1), fall)
        sample['initial']['true_body_spin_radps'] = float(np.linalg.norm(twists[initial_step, :3]))
        inputs = {name: values[window] for name, values in episode.inputs.items()}
        started = perf_counter()
        registered, common, anchor, accepted, landmarks = registered_geometry(geometry, batch['observation'], inputs, period)
        sample['registration_ms'] = (perf_counter() - started) * 1000.
        sample['registration_points'] = int((accepted[0] & fall).sum())
        active_accepted = accepted[0] & fall & geometry['active'][0]
        if active_accepted.any():
            sample['initial']['registered_spin_radps'] = vector_average(registered['spin'][0], active_accepted)
            sample['initial']['registered_velocity_mps'] = vector_average(registered['linear'][0], active_accepted)
        sample['initial']['true_body_spin_xyz_radps'] = twists[initial_step, :3].tolist()
        variants = [('dense', geometry), ('oracle_position', reanchor(geometry, position, state['velocity'])),
                            ('oracle_velocity', reanchor(geometry, state['position'], velocity)),
                            ('oracle_both', reanchor(geometry, position, velocity)), ('registered', registered),
                            ('registered_spin', dict(geometry, spin=registered['spin'])), ('registered_shared', common),
                            ('registered_shared_continuation', common), ('registered_anchor', dict(registered, position=anchor)),
                            ('registered_shared_anchor', dict(common, position=anchor)), ('registered_physics', common),
                            ('registered_physics_continuation', common)]
        if friction:
            variants.extend([('registered_physics_friction_continuation', common),
                             ('registered_physics_dense_friction_continuation', extend_geometry(common, landmarks))])
        for name, entry in variants:
            pure_physics = name.startswith('registered_physics')
            points, _, _ = contact(entry, horizon, learned=not pure_physics, support_filter=supported_footprint,
                                   continue_after_impact=name.endswith('_continuation'),
                                   kinetic_friction=friction if 'friction' in name else 0.)
            points = points[:, :, :fall.shape[0]]
            if pure_physics:
                points = torch.where(accepted[:, None, :, None], points, options['dense'])
            options[name] = torch.where(geometry['active'][:, None, :, None], points, previous)
        for step in range(horizon):
            eligible = fall & (batch['supervision_mask'][0, step] > .5)
            if not eligible.any():
                continue
            target = batch['target_points'][0, step]
            errors = {}
            for name, points in options.items():
                error = (points[0, step] - target)[eligible]
                center = error.mean(0)
                errors[name] = dict(mean_error_xyz_m=center.tolist(), mean_point_xyz_m=vector_average(points[0, step], eligible),
                                    position_p95_m=float(torch.quantile(error.norm(dim=-1), .95)),
                                    horizontal_p95_m=float(torch.quantile(error[:, :2].norm(dim=-1), .95)),
                                    vertical_p95_m=float(torch.quantile(error[:, 2].abs(), .95)),
                                    centered_p95_m=float(torch.quantile((error - center).norm(dim=-1), .95)),
                                    point_error_m=error.norm(dim=-1).tolist())
            delta = positions[initial_step + step + 1] - positions[initial_step]
            sample['trajectory'].append(dict(horizon_ms=round(1000 * (step + 1) * period), points=int(eligible.sum()),
                center_displacement_offline_m=delta.tolist(), target_xyz_m=vector_average(target, eligible), variants=errors))
        results.append(sample)
    return dict(recording=source.name, release_s=episode.metadata['scene_offline']['release_at_s'],
                environment_contact_s=min(episode.metadata['environment_contact_times_offline_s'], default=None),
                first_robot_contact_s=min(episode.metadata['contact_times_s'], default=None), windows=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--latest', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--friction', type=float, default=0.)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    model, contact = load_models(args.checkpoint, args.latest)
    family = int(args.source.name.split('_')[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.friction < 0. or not np.isfinite(args.friction):
        parser.error('--friction must be finite and nonnegative')
    report = trace(model, contact, CachedWindows(args.cache, [family]), args.source, args.friction)
    write_json(args.output, dict(report, friction=args.friction))
