"""Compare observed support and gravity against learned geometry rollout."""

import argparse
from pathlib import Path

import torch

from .markov_experiment import CachedWindows
from .markov_models import CoupledMarkovDynamics, MarkovConfig, patch_twist, rotate_vectors
from .markov_motion_delay import evaluate_motion, moving_fall, prepare_motion
from .workbench_learning import write_json


def support_ballistic(batch, position, velocity, horizon, dt, minimum_confidence=.45, tangent_decay_s=0.):
    valid = batch['point_valid'] > .5
    labels = batch['patch_labels'].long()
    center, linear, angular = patch_twist(position, velocity, labels, valid.to(position.dtype))
    same = (labels[:, :, None] == labels[:, None, :]) & valid[:, None, :] & (labels[:, :, None] >= 0)
    plane = batch['support_plane'][:, None]
    normal = plane[..., :3]
    signed = (position * normal).sum(-1) + plane[..., 3]
    clearance = signed[:, None].masked_fill(~same, 100.).amin(-1)
    downward = (linear * normal).sum(-1)
    falling = (plane[..., 4] > minimum_confidence) & (same.sum(-1) >= 4) & valid
    falling &= (clearance > .045) & (clearance < 1.2) & (downward < -.45)
    gravity = position.new_tensor([0., 0., -9.81])
    normal_gravity = -(normal * gravity).sum(-1).clamp(max=-.1) if tangent_decay_s > 0. else 9.81
    travel_time = (downward + (downward.square() + 2 * normal_gravity * clearance.clamp_min(0.)).sqrt()) / normal_gravity
    time = torch.arange(1, horizon + 1, device=position.device, dtype=position.dtype)[None, :, None] * dt
    seconds = torch.minimum(time, travel_time[:, None])[..., None]
    spin = angular.clamp(-8., 8.)
    offset = rotate_vectors((position - center)[:, None], spin[:, None] * seconds)
    trajectory = center[:, None] + linear[:, None] * seconds + .5 * gravity * seconds.square() + offset
    if tangent_decay_s > 0.:
        impact_velocity = linear + travel_time[..., None] * gravity
        tangent_velocity = impact_velocity - (impact_velocity * normal).sum(-1, keepdim=True) * normal
        since_contact = (time - travel_time[:, None]).clamp_min(0.)[..., None]
        sliding_time = -tangent_decay_s * torch.expm1(-since_contact / tangent_decay_s)
        trajectory = trajectory + sliding_time * tangent_velocity[:, None]
    distance = (trajectory * normal[:, None]).sum(-1) + plane[:, None, :, 3]
    minimum = distance[:, :, None].masked_fill(~same[:, None], 100.).amin(-1)
    trajectory = trajectory + (-minimum).clamp_min(0.)[..., None] * normal[:, None]
    return trajectory, falling


class BallisticProbe(CoupledMarkovDynamics):
    recover_early_stop = False

    def rollout(self, batch, **state):
        learned = super().rollout(batch, **state)
        trajectory, falling = support_ballistic(batch, state['position'], state['velocity'],
                                                 learned['points'].shape[1], self.config.period_s)
        learned['points'] = torch.where(falling[:, None, :, None], trajectory, learned['points'])
        if self.recover_early_stop and learned['points'].shape[1] >= 2:
            trajectory, supported = support_ballistic(batch, state['position'], state['velocity'],
                                                       learned['points'].shape[1], self.config.period_s,
                                                       minimum_confidence=.25)
            predicted_speed = (learned['points'][:, 1, :, 2] - learned['points'][:, 0, :, 2]) / self.config.period_s
            physical_speed = (trajectory[:, 1, :, 2] - trajectory[:, 0, :, 2]) / self.config.period_s
            measured_speed = batch['observation'][..., 5]
            recovery = supported & ~falling & (measured_speed < -.7) & (state['velocity'][..., 2] < -.7)
            recovery &= (predicted_speed > -.35) & (physical_speed < -.8)
            learned['points'] = torch.where(recovery[:, None, :, None], trajectory, learned['points'])
        return learned


class EarlyStopProbe(BallisticProbe):
    recover_early_stop = True


@torch.inference_mode()
def trace(model, dataset):
    rows = []
    for index, (record, window) in enumerate(dataset.indices):
        path, values = dataset.records[record]
        if not ((values['loss_material'][window] == 2) & (values['observed'][window] > .5)
                & (values['target_current_mask'][window] > .5)).any():
            continue
        batch = {key: value.unsqueeze(0) for key, value in dataset[index].items()}
        falling = moving_fall(batch)[0]
        if not falling.any():
            continue
        state = model.posterior(batch)
        prediction = model.rollout(batch, **state)
        proposal, active = support_ballistic(batch, state['position'], state['velocity'],
                                             model.config.horizon, model.config.period_s)
        forecast = []
        for step in range(model.config.horizon):
            use = falling & (batch['supervision_mask'][0, step] > .5)
            if not use.any():
                break
            expected = batch['target_points'][0, step, use]
            predicted = prediction['points'][0, step, use]
            corrected = torch.where(active[0, use, None], proposal[0, step, use], predicted)
            forecast.append(dict(step=step + 1, points=int(use.sum()), support_branch_points=int(active[0, use].sum()),
                vertical_target_m=float(expected[:, 2].median()), vertical_learned_m=float(predicted[:, 2].median()),
                vertical_corrected_m=float(corrected[:, 2].median()),
                learned_p95_m=float(torch.quantile((predicted - expected).norm(dim=-1), .95)),
                corrected_p95_m=float(torch.quantile((corrected - expected).norm(dim=-1), .95))))
        if forecast:
            rows.append(dict(recording=path.name, window=window,
                measured_arm_moving=bool(batch['joint_state'][0, -1, 9:16].norm() > .15),
                estimated_current_vertical_speed_mps=float(state['velocity'][0, falling, 2].median()),
                target_current_vertical_speed_mps=float(batch['target_current_velocity'][0, falling, 2].median()),
                forecast=forecast))
    return rows


def run(cache, checkpoint, raw, output, families, new_cache=False):
    output.mkdir(parents=True, exist_ok=False)
    if new_cache:
        cache = prepare_motion(raw, output, families)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    torch.set_num_threads(2)
    config = MarkovConfig(**saved['config'])
    if set(families) & set(saved['training_families']):
        raise ValueError('evaluation family overlaps checkpoint training')
    dataset = CachedWindows(cache, families)
    report = {}
    for name, predictor in (('learned', CoupledMarkovDynamics), ('support_ballistic', BallisticProbe),
                            ('recover_early_stop', EarlyStopProbe)):
        print(name, flush=True)
        model = predictor(config).eval()
        model.load_state_dict(saved['state_dict'])
        report[name] = evaluate_motion(model, dataset, families)
        write_json(output / 'comparison.json', report)
        if name == 'learned':
            write_json(output / 'trajectory_trace.json', trace(model, dataset))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--families', type=int, nargs='+', required=True)
    args = parser.parse_args()
    if (args.cache is None) == (args.raw is None):
        parser.error('provide either --cache or --raw')
    run(args.cache, args.checkpoint, args.raw, args.output, args.families, new_cache=args.raw is not None)
