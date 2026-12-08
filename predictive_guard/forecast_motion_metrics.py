"""Offline directional displacement and velocity agreement for issued chunks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .markov_experiment import CachedWindows
from .markov_models import CoupledMarkovDynamics, MarkovConfig
from .markov_motion_delay import moving_fall
from .recurrent_contact import ContactConfig, RecurrentContactDynamics, baseline_forecast
from .workbench_learning import write_json


def vector_overlap(predicted, actual, valid):
    prediction_norm = predicted.norm(dim=-1)
    actual_norm = actual.norm(dim=-1)
    cosine = (predicted * actual).sum(-1) / (prediction_norm * actual_norm).clamp_min(1e-9)
    matched = cosine.clamp(0., 1.) * torch.minimum(prediction_norm, actual_norm)
    reference = torch.maximum(prediction_norm, actual_norm)
    return (matched * valid).sum(1) / (reference * valid).sum(1).clamp_min(1e-9)


@torch.no_grad()
def run(checkpoint, study, output):
    if output.exists():
        raise FileExistsError(output)
    protocol = json.loads((study / 'protocol.json').read_text())
    selection = json.loads((study / 'selection.json').read_text())
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    torch.set_num_threads(2)
    backbone = CoupledMarkovDynamics(MarkovConfig(**saved['config'])).eval()
    backbone.load_state_dict(saved['state_dict'])
    candidate = RecurrentContactDynamics(ContactConfig(**protocol['contact_config'])).eval()
    learned_name = selection['best_learned']
    candidate.load_state_dict(torch.load(study / (learned_name + '.pt'), weights_only=True, map_location='cpu'))
    dataset = CachedWindows(study / 'holdout' / 'cache', protocol['held_out'])
    report = {}
    for index, (record, window) in enumerate(dataset.indices):
        path, values = dataset.records[record]
        if not ((values['loss_material'][window] == 2) & (values['observed'][window] > .5)
                & (values['target_current_mask'][window] > .5)
                & (np.linalg.norm(values['target_current_velocity'][window], axis=-1) > .2)).any():
            continue
        batch = {key: value.unsqueeze(0) for key, value in dataset[index].items()}
        valid = (batch['supervision_mask'] > .5) & moving_fall(batch)[:, None]
        target = batch['target_points'] - batch['target_current_points'][:, None]
        moving = ((target.norm(dim=-1) * valid).amax(1) >= .02)
        if moving.sum() < 5:
            continue
        dt = backbone.config.period_s
        actual_speed = torch.diff(target, dim=1, prepend=torch.zeros_like(target[:, :1])) / dt
        geometry, baseline, physical = baseline_forecast(backbone, batch)
        initial = baseline['initial_points']
        options = dict(baseline=(baseline['points'], initial), physical=(physical, initial))
        for name, learned in (('substep_physics', False), (learned_name, True)):
            points, _, contact_initial = candidate(geometry, target.shape[1], learned)
            active = geometry['active'][..., None]
            options[name] = (torch.where(active[:, None], points, baseline['points']),
                             torch.where(active, contact_initial, initial))
        summary = {}
        for name, (points, anchor) in options.items():
            displacement = points - anchor[:, None]
            speed = torch.diff(displacement, dim=1, prepend=torch.zeros_like(displacement[:, :1])) / dt
            numerator = (displacement.norm(dim=-1) * valid * moving[:, None]).sum()
            denominator = (target.norm(dim=-1) * valid * moving[:, None]).sum()
            summary[name] = dict(displacement_overlap=float(vector_overlap(displacement, target, valid)[moving].mean()),
                velocity_overlap=float(vector_overlap(speed, actual_speed, valid)[moving].mean()),
                motion_ratio=float(numerator / denominator.clamp_min(1e-9)))
        report.setdefault(path.name, []).append(dict(window=window, moving_points=int(moving.sum()), metrics=summary))
    variants = ('baseline', 'physical', 'substep_physics', learned_name)
    if not report:
        raise ValueError('no held-out windows with five observed moving points')
    averages = {}
    for name in variants:
        averages[name] = {}
        for key in ('displacement_overlap', 'velocity_overlap', 'motion_ratio'):
            per_family = [sum(row['metrics'][name][key] for row in rows) / len(rows) for rows in report.values()]
            averages[name][key] = sum(per_family) / len(per_family)
    write_json(output, dict(summary=averages, windows=report, smoothing=False,
        scope='adapted from MotionForesight TVO/VVO; independent anchors, metric simulation labels and issued steps only',
        source='https://arxiv.org/html/2607.16192v1#A2'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.checkpoint, args.study, args.output)
