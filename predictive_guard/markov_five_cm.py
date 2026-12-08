"""Matched forecasts and offline interventions for the 5 cm geometry target."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .fall_physics_audit import CONFIRMATION_FAMILIES, dense_support, supported_footprint
from .markov_experiment import CachedWindows, freeze
from .markov_models import CoupledMarkovDynamics, MarkovConfig, patch_mean, patch_twist, rotate_vectors
from .markov_motion_coverage import evaluate
from .markov_motion_delay import prepare_motion
from .recurrent_contact import ContactConfig, RecurrentContactDynamics, prepare_geometry
from .recurrent_contact_study import prepare_features, verify_supervision
from .workbench_data import WorkbenchEpisode
from .workbench_learning import write_json
from .workbench_training_audit import statistics

HOLDOUT = (10230, 10231, 10232, 10233)
TARGET_M = .05
GRAVITY_MPS2 = (0., 0., -9.81)


def camera_velocity(observation):
    """Fit one velocity per view with an independent intercept and fixed gravity."""
    history = observation[..., 23:43].unflatten(-1, (4, 5))
    views = observation[..., 43:155].unflatten(-1, (4, 2, 14))
    seconds = history[..., 3, None]
    xyz = views[..., :3] * .3
    has_points = views[..., 12] > .5
    count = has_points.sum(dim=-2, keepdim=True).clamp_min(1)
    mean_time = (seconds * has_points).sum(dim=-2, keepdim=True) / count
    centered = (seconds - mean_time) * has_points
    inertia = centered.square().sum(dim=-2)
    gravity = xyz.new_tensor(GRAVITY_MPS2)
    linearized = xyz - .5 * seconds.square()[..., None] * gravity
    velocity = (linearized * centered[..., None]).sum(dim=-3) / inertia.clamp_min(1e-8)[..., None]
    intercept = ((linearized - seconds[..., None] * velocity[..., None, :, :]) * has_points[..., None]).sum(dim=-3)
    intercept = intercept / count.squeeze(-2)[..., None]
    estimate = intercept[..., None, :, :] + seconds[..., None] * velocity[..., None, :, :]
    mismatch = ((linearized - estimate).norm(dim=-1) * has_points).sum(dim=-2) / count.squeeze(-2)
    useful = (count.squeeze(-2) >= 3) & (inertia > .0002) & (mismatch < .012) & (velocity.norm(dim=-1) < 5.)
    cost = mismatch.masked_fill(~useful, torch.inf)
    best = cost.argmin(-1, keepdim=True)
    speed = velocity.gather(-2, best[..., None].expand(-1, -1, -1, 3)).squeeze(-2)
    return speed, useful.any(-1)


def reanchor(geometry, position, velocity):
    center, linear, spin = patch_twist(position, velocity, geometry['labels'], geometry['valid'])
    return dict(geometry, position=position, center=center, linear=linear, spin=spin)


def measured_state(geometry, observation, fraction):
    velocity, valid = camera_velocity(observation)
    labels, weights = geometry['labels'], geometry['valid']
    eligible = valid & (geometry['linear'][..., 2] < -.45) & (velocity[..., 2] < -.45)
    consistent = patch_mean(eligible[..., None].to(velocity.dtype), labels, weights)[..., 0] >= .5
    usable = consistent & eligible
    corrected = patch_mean(velocity, labels, weights * usable)
    original_spin = torch.cross(geometry['spin'], geometry['position'] - geometry['center'], dim=-1)
    raw = observation[..., 15:18]
    age = observation[..., 13:14].clamp(0., .1)
    gravity = raw.new_tensor(GRAVITY_MPS2)
    projected = raw + age * (corrected + original_spin) - .5 * age.square() * gravity
    # Keep the rigid local offsets. Individual depth returns do not scale a patch.
    shift = patch_mean(projected - geometry['position'], labels, weights * usable)
    blend = (consistent & geometry['active'])[..., None] * fraction
    updated = dict(geometry, center=geometry['center'] + blend * shift.clamp(-.075, .075),
                   position=geometry['position'] + blend * shift.clamp(-.075, .075),
                   linear=geometry['linear'].lerp(corrected, blend))
    return updated, blend[..., 0] > 0.


def support_settle(geometry, observation, hand, dt, horizon, decay_s):
    """Continue a near-support patch with dissipative tangential motion."""
    points, normal = geometry['position'], geometry['normal']
    labels, valid = geometry['labels'], geometry['valid']
    gap = (points * normal).sum(-1) + geometry['plane_offset']
    same = (labels[:, :, None] == labels[:, None, :]) & (labels[:, :, None] >= 0) & (valid[:, None] > .5)
    minimum = gap[:, None].masked_fill(~same, 10.).amin(-1)
    offset = points[:, :, None] - geometry['support_xyz'][:, None]
    tangential = offset - (offset * normal[:, :, None]).sum(-1, keepdim=True) * normal[:, :, None]
    nearby = ((tangential.square().sum(-1) < .08 ** 2) & geometry['support_valid'][:, None]).sum(-1) >= 2
    local = (gap <= minimum + .035) & nearby
    contact = patch_mean(local[..., None].to(points.dtype), labels, valid)[..., 0] > 0.
    clearance = torch.cdist(points, hand).amin(-1)
    arm_clear = (clearance[:, None].masked_fill(~same, 10.).amin(-1) > .06)
    normal_speed = (geometry['linear'] * normal).sum(-1)
    older = observation[..., 23:43].unflatten(-1, (4, 5))
    displacement = older[..., -1, 2] - older[..., 0, 2]
    recent_descent = (older[..., -1, 4] > .5) & (older[..., 0, 4] > .5) & (displacement < -.012)
    recent_descent = patch_mean(recent_descent[..., None].to(points.dtype), labels, valid)[..., 0] >= .5
    enabled = (minimum > -.035) & (minimum < .055) & (same.sum(-1) >= 4) & (valid > .5)
    enabled &= (normal_speed > -1.3) & (normal_speed < .25) & contact & arm_clear & recent_descent
    time = torch.arange(1, horizon + 1, device=points.device, dtype=points.dtype) * dt
    effective = decay_s * (-torch.expm1(-time / decay_s)) if decay_s > 0. else torch.zeros_like(time)
    effective = effective[None, :, None, None]
    tangent_velocity = geometry['linear'] - normal_speed[..., None] * normal
    center = geometry['center']
    rotated = rotate_vectors((points - center)[:, None], geometry['spin'].clamp(-5., 5.)[:, None] * effective)
    forecast = center[:, None] + tangent_velocity[:, None] * effective + rotated
    gap = (forecast * normal[:, None]).sum(-1) + geometry['plane_offset'][:, None]
    lowest = gap[:, :, None].masked_fill(~same[:, None], 10.).amin(-1)
    settling = -lowest.clamp(-.035, .055) * (-torch.expm1(-time[None, :, None] / .04))
    return forecast + settling[..., None] * normal[:, None], enabled


@torch.no_grad()
def compare(backbone, model, dataset, raw, oracles):
    stored = prepare_features(backbone, dataset, raw)
    coverage = {}
    diagnostic = {}
    variants = ['baseline', 'recurrent', 'dense', 'aligned_50', 'aligned_100', 'settle_0', 'settle_60', 'settle_120']
    if oracles:
        variants += ['oracle_position', 'oracle_velocity', 'oracle_state']
    for path, values in dataset.records:
        record = stored[path.name]
        episode = WorkbenchEpisode.load(raw / path.name / 'episode.npz')
        current_mask = ((values['loss_material'] == 2) & (values['point_valid'] > .5)
                        & (values['target_current_mask'] > .5) & (values['observed'] > .5)
                        & (np.linalg.norm(values['target_current_velocity'], axis=-1) > .2))
        windows = np.flatnonzero(current_mask.any(-1) | (np.arange(len(current_mask)) % 12 == 0))
        forecasts = {name: [] for name in variants[1:]}
        aligned = 0
        supported = 0
        settling = 0
        other_settling = 0
        for offset in range(0, len(windows), 4):
            indices = windows[offset:offset + 4]
            region = slice(offset, offset + len(indices))
            batch = {name: torch.as_tensor(values[name][indices]) for name in ('observation', 'patch_labels',
                'point_valid', 'joint_state', 'past_actions', 'actions', 'support_plane')}
            geometry, _ = prepare_geometry(backbone, batch)
            horizon = record['target'].shape[1]
            baseline = record['baseline'][region]
            legacy, _, _ = model(geometry, horizon)
            legacy = torch.where(geometry['active'][:, None, :, None], legacy, baseline)
            forecasts['recurrent'].append(legacy)
            plane, xyz, valid = dense_support(episode.inputs, indices)
            geometry, state = prepare_geometry(backbone, dict(batch, support_plane=plane))
            geometry.update(support_xyz=xyz, support_valid=valid)
            active = geometry['active'][:, None]
            supported += int((active & record['fall'][region]).sum())
            options = {'dense': geometry}
            for name, fraction in (('aligned_50', .5), ('aligned_100', 1.)):
                options[name], enabled = measured_state(geometry, batch['observation'], fraction)
            aligned += int((enabled[:, None] & record['fall'][region]).sum())
            if oracles:
                selected = torch.as_tensor(current_mask[indices])[..., None]
                position = torch.where(selected, torch.as_tensor(values['target_current_points'][indices]), state['position'])
                velocity = torch.where(selected, torch.as_tensor(values['target_current_velocity'][indices]), state['velocity'])
                options.update(oracle_position=reanchor(geometry, position, state['velocity']),
                               oracle_velocity=reanchor(geometry, state['position'], velocity),
                               oracle_state=reanchor(geometry, position, velocity))
            for name, option in options.items():
                points, _, _ = model(option, horizon, support_filter=supported_footprint)
                forecasts[name].append(torch.where(active[..., None], points, legacy))
            links, rotations = backbone.kinematics(batch['joint_state'][:, -1, :9])
            hand = backbone.kinematics.surface(links, rotations)
            for milliseconds in (0, 60, 120):
                points, enabled = support_settle(geometry, batch['observation'], hand, backbone.config.period_s, horizon,
                                                  milliseconds / 1000.)
                enabled = enabled[:, None] & ~active & (plane[:, None, 4:5] > .25)
                forecasts[f'settle_{milliseconds}'].append(torch.where(enabled[..., None], points, forecasts['dense'][-1]))
            settling += int((enabled & record['fall'][region]).sum())
            other_settling += int((enabled & record['valid_mask'][region] & ~record['fall'][region]).sum())
        record.update({name: torch.cat(values) for name, values in forecasts.items()})
        coverage[path.name] = dict(falling_point_steps=int(record['fall'].sum()), dense_point_steps=supported,
                                   time_aligned_point_steps=aligned, settling_fall=settling, settling_other=other_settling)
        diagnostics = {}
        for name in variants:
            difference = record[name] - record['target']
            per_horizon = {}
            for step in range(difference.shape[1]):
                target = record['fall'][:, step]
                if not target.any():
                    continue
                error = difference[:, step]
                center = (error * target[..., None]).sum(1) / target.sum(1, keepdim=True).clamp_min(1)
                norm = error.norm(dim=-1)[target]
                per_horizon[str((step + 1) * 50)] = dict(
                    horizontal_m=statistics(error[..., :2].norm(dim=-1)[target].tolist()),
                    vertical_m=statistics(error[..., 2].abs()[target].tolist()),
                    mean_point_offset_m=statistics(center.norm(dim=-1)[target.any(1)].tolist()),
                    centered_shape_m=statistics((error - center[:, None]).norm(dim=-1)[target].tolist()),
                    fraction_within_target=float((norm <= TARGET_M).float().mean()),
                    windows=int(target.any(1).sum()))
            diagnostics[name] = per_horizon
        diagnostic[path.name] = diagnostics
    return evaluate(stored, variants=variants), coverage, diagnostic


def target_summary(metrics):
    return {str(horizon): dict(metric['pooled'], families=len(metric['families']),
                               within_target=metric['pooled']['p95'] <= TARGET_M)
            if metric['pooled'] else None
            for horizon in range(50, 401, 50) for metric in (metrics[f'fall_{horizon}ms'],)}


def run(checkpoint, latest, development_raw, development_cache, raw, output, selection_only):
    torch.set_num_threads(2)
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    protocol = json.loads((latest / 'protocol.json').read_text())
    selection = json.loads((latest / 'selection.json').read_text())
    known = set(saved['training_families']) | set(protocol['training'] + protocol['validation'] + protocol['held_out'])
    if set(HOLDOUT) & (known | set(CONFIRMATION_FAMILIES)):
        raise ValueError('new confirmation families overlap development')
    backbone = CoupledMarkovDynamics(MarkovConfig(**saved['config'])).eval()
    backbone.load_state_dict(saved['state_dict'])
    model = RecurrentContactDynamics(ContactConfig(**protocol['contact_config'])).eval()
    model.load_state_dict(torch.load(latest / (selection['best_learned'] + '.pt'), weights_only=True, map_location='cpu'))
    selection_file = output / 'selection.json'
    if not selection_file.exists():
        output.mkdir(parents=True, exist_ok=False)
        freeze(output)
        metrics, coverage, diagnostic = compare(backbone, model, CachedWindows(development_cache, CONFIRMATION_FAMILIES),
                                                development_raw, oracles=True)
        summary = {name: target_summary(value) for name, value in metrics.items()}
        choices = ('dense', 'aligned_50', 'aligned_100', 'settle_0', 'settle_60', 'settle_120')
        score = {name: max(item['p95'] for item in summary[name].values() if item and item['families'] >= 2)
                 for name in choices}
        write_json(output / 'development.json', dict(metrics=metrics, coverage=coverage, target_m=TARGET_M,
                    summary=summary, error_components=diagnostic))
        write_json(selection_file, dict(preferred=min(choices, key=score.get), score_m=score, target_m=TARGET_M))
    if selection_only:
        return
    confirmation = output / 'holdout'
    confirmation.mkdir()
    write_json(confirmation / 'label_checks.json', verify_supervision(raw, HOLDOUT))
    cache = prepare_motion(raw, confirmation, HOLDOUT)
    metrics, coverage, diagnostic = compare(backbone, model, CachedWindows(cache, HOLDOUT), raw, oracles=False)
    write_json(output / 'comparison.json', dict(selection=json.loads(selection_file.read_text()), metrics=metrics,
               coverage=coverage, summary={name: target_summary(value) for name, value in metrics.items()},
               heldout_families=HOLDOUT, target_m=TARGET_M, error_components=diagnostic))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--latest', type=Path, required=True)
    parser.add_argument('--development-raw', type=Path, required=True)
    parser.add_argument('--development-cache', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--selection-only', action='store_true')
    args = parser.parse_args()
    run(args.checkpoint, args.latest, args.development_raw, args.development_cache, args.raw, args.output, args.selection_only)
