"""Train and compare sensor-conditioned position proposals on family-disjoint motion."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .markov_ballistic import support_ballistic
from .markov_experiment import CachedWindows, freeze
from .markov_expansion import checksum
from .markov_models import CoupledMarkovDynamics, MarkovConfig, patch_twist, rotate_vectors
from .markov_motion_delay import moving_fall, prepare_motion
from .workbench_learning import write_json
from .workbench_training_audit import statistics


TRAIN = tuple(range(10020, 10028))
VALIDATION = tuple(range(9912, 9918))
TEST = tuple(range(10030, 10034))
RESIDUAL_TEST = (10040, 10041, 10043, 10044)


def proposals(model, batch, tangent_decay_s=0.):
    state = model.posterior(batch)
    baseline = model.rollout(batch, **state)
    dt = model.config.period_s
    position, velocity = state['position'], state['velocity']
    labels, valid = batch['patch_labels'], batch['point_valid']
    center, linear, spin = patch_twist(position, velocity, labels, valid)
    time = torch.arange(1, baseline['points'].shape[1] + 1, device=position.device)[None, :, None, None] * dt
    gravity = position.new_tensor([0., 0., -9.81])
    offset = rotate_vectors((position - center)[:, None], spin.clamp(-8., 8.)[:, None] * time)
    free = center[:, None] + linear[:, None] * time + .5 * gravity * time.square() + offset
    supported, enabled = support_ballistic(batch, position, velocity, baseline['points'].shape[1], dt,
                                           minimum_confidence=.25, tangent_decay_s=tangent_decay_s)
    normal = batch['support_plane'][:, None, :3]
    gap = (position * normal).sum(-1, keepdim=True) + batch['support_plane'][:, None, 3:4]
    clearance = (free * normal[:, None]).sum(-1, keepdim=True) + batch['support_plane'][:, None, None, 3:4]
    confidence = batch['support_plane'][:, None, 4:5].expand_as(gap)
    observation = batch['observation']
    original = baseline['points']
    base_shift = original - position[:, None]
    free_shift = free - original
    support_shift = supported - original
    initial = torch.cat((position, velocity / 4., linear / 4., spin / 5., state['acceleration'] / 15.,
                         observation[..., 3:6] / 4., observation[..., 6:9] / 15.,
                         observation[..., 12:14] * position.new_tensor([1., 20.]), gap, confidence), dim=-1)
    initial = initial[:, None].expand(-1, original.shape[1], -1, -1)
    features = torch.cat((initial, base_shift, free_shift, support_shift, clearance,
                          baseline['endpoint_velocity'] / 4., time.expand_as(clearance)), dim=-1)
    measured_descent = (linear[..., 2] < -.35) & (velocity[..., 2] < -.35)
    eligible = measured_descent & (valid > .5) & (gap[..., 0] > -.04)
    alternatives = torch.stack((torch.zeros_like(free_shift), free_shift, support_shift), dim=-2)
    support_available = enabled[:, None].expand(-1, original.shape[1], -1)
    expert_valid = torch.stack((torch.ones_like(support_available), eligible[:, None].expand_as(support_available),
                                support_available), dim=-1)
    physical = torch.where(enabled[:, None, :, None], supported, original)
    return dict(features=features, alternatives=alternatives, expert_valid=expert_valid,
                baseline=original, physical=physical, links=baseline['links'], horizon=time.expand_as(clearance)[..., 0])


class PositionMixture(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(features, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 6))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, features, alternatives, expert_valid):
        values = self.head(features)
        logits = values[..., :3] + values.new_tensor([1.5, 0., 0.])
        weights = logits.masked_fill(~expert_valid, -torch.inf).softmax(dim=-1)
        displacement = (weights[..., None] * alternatives).sum(-2)
        active = expert_valid[..., 1:].any(-1, keepdim=True)
        return displacement + .035 * values[..., 3:].tanh() * active


class SupportResidual(nn.Module):
    def __init__(self, features, limit_m):
        super().__init__()
        self.limit_m = limit_m
        self.head = nn.Sequential(nn.Linear(features, 32), nn.SiLU(), nn.Linear(32, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, features, alternatives, expert_valid):
        offset = self.head(features)
        correction = self.limit_m * offset / (1. + offset.square().sum(-1, keepdim=True)).sqrt()
        return (alternatives[..., 2, :] + correction) * expert_valid[..., 2:3]


@torch.no_grad()
def extract(model, data, source=None, tangent_decay_s=0.):
    output = {}
    for path, values in data.records:
        valid = values['point_valid'] > .5
        fall = (values['loss_material'] == 2) & (values['observed'] > .5) & (values['target_current_mask'] > .5)
        fall &= valid & (np.linalg.norm(values['target_current_velocity'], axis=-1) > .2)
        moving_arm = np.linalg.norm(values['joint_state'][:, -1, 9:16], axis=-1) > .15
        selected = np.flatnonzero(fall.any(-1) | (np.arange(len(fall)) % 12 == 0))
        phase = np.full((len(fall), model.config.horizon), -1)
        if source is not None:
            with np.load(source / path.name / 'episode.npz', allow_pickle=False) as episode:
                metadata = json.loads(episode['metadata'].item())
                times = episode['times']
            if len(times) != len(fall):
                raise ValueError('diagnostic timestamps differ from training windows')
            first_contact = min(metadata['environment_contact_times_offline_s'], default=np.inf)
            horizon = np.arange(1, model.config.horizon + 1) * model.config.period_s
            phase = np.where(times[:, None] >= first_contact, 2,
                             np.where(times[:, None] + horizon < first_contact, 0, 1))
        chunks = []
        for offset in range(0, len(selected), 4):
            indices = selected[offset:offset + 4]
            batch = {key: torch.tensor(value[indices], dtype=torch.long if key == 'loss_material' else torch.float32)
                     for key, value in values.items()}
            forecast = proposals(model, batch, tangent_decay_s=tangent_decay_s)
            point_valid = batch['point_valid'][:, None] > .5
            supervised = point_valid & (batch['supervision_mask'] > .5)
            motion = moving_fall(batch)[:, None].expand_as(supervised)
            cube = supervised & ((batch['loss_material'] == 1)[:, None]) & (batch['target_velocity'].norm(dim=-1) > .05)
            target_links, _ = model.kinematics(batch['target_joint'][..., :9])
            link_error = (forecast.pop('links') - target_links).norm(dim=-1).amax(-1)
            chunks.append(dict(**forecast, target=batch['target_points'], valid=supervised,
                               fall=motion & supervised, cube=cube,
                               phase=torch.as_tensor(phase[indices]),
                               robot=link_error, robot_valid=(batch['target_horizon_valid'] > .5)
                               & torch.as_tensor(moving_arm[indices, None])))
        output[path.name] = {key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]}
        print(f'prepared proposals {path.name} {len(selected)} windows', flush=True)
    return output


@torch.no_grad()
def evaluate(records, head=None, variants=None):
    if variants is None:
        variants = ('baseline', 'physical') if head is None else ('learned_mixture',)
    report = {}
    for variant in variants:
        groups = {}
        for name, record in records.items():
            points = record.get(variant)
            if points is None:
                points = record['baseline'] + head(record['features'], record['alternatives'], record['expert_valid'])
            error = (points - record['target']).norm(dim=-1)
            for step in range(error.shape[1]):
                for kind in ('fall', 'cube', 'robot'):
                    mask = record['robot_valid'] if kind == 'robot' else record[kind]
                    distance = record['robot'] if kind == 'robot' else error
                    groups.setdefault(f'{kind}_{(step + 1) * 50}ms', {})[name] = distance[:, step][mask[:, step]].tolist()
                for phase_id, name_suffix in enumerate(('free_fall', 'cross_support_contact', 'after_support_contact')):
                    if (record['phase'] >= 0).any():
                        mask = record['fall'][:, step] & (record['phase'][:, step, None] == phase_id)
                        groups.setdefault(f'{name_suffix}_{(step + 1) * 50}ms', {})[name] = error[:, step][mask].tolist()
        report[variant] = {key: dict(pooled=statistics([item for rows in samples.values() for item in rows]),
                                     families={name: statistics(rows) for name, rows in samples.items() if rows})
                           for key, samples in groups.items()}
    return report


def fit(train, weight, epochs, residual_limit_m=None):
    torch.manual_seed(41)
    channels = ('features', 'alternatives', 'expert_valid', 'baseline', 'target', 'fall', 'cube', 'horizon')
    selections = {name: record['valid'] & (record['expert_valid'][..., 2] if residual_limit_m is not None
                                           else record['expert_valid'][..., 1:].any(-1))
                  for name, record in train.items()}
    rows = {key: torch.cat([record[key][selections[name]] for name, record in train.items()]) for key in channels}
    features = rows['features'].shape[-1]
    model = PositionMixture(features) if residual_limit_m is None else SupportResidual(features, residual_limit_m)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    losses = []
    for epoch in range(epochs):
        totals = []
        for indices in torch.randperm(len(rows['target'])).split(1024):
            batch = {key: value[indices] for key, value in rows.items()}
            corrected = batch['baseline'] + model(batch['features'], batch['alternatives'], batch['expert_valid'])
            distance = (corrected - batch['target']).norm(dim=-1)
            priority = batch['fall'] * (.25 + .75 * batch['horizon'] / .4) + .25 * batch['cube']
            weights = 1. + (weight - 1.) * priority
            loss = (weights * (distance.square() + .1 * (distance - .08).clamp_min(0))).sum() / weights.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            totals.append(float(loss.detach()))
        losses.append(float(np.mean(totals)))
    report = dict(expert_points=len(rows['target']), moving_points=int((rows['fall'] | rows['cube']).sum()),
                  motion_loss_weight=weight, epochs=epochs, loss=losses)
    return model.eval(), report


def select_score(metrics):
    return max(value['pooled']['p95'] for name, value in metrics.items()
               if name.startswith('fall_') and value['pooled'] and len(value['families']) >= 2)


def run(baseline, raw, previous, output):
    output.mkdir(parents=True, exist_ok=False)
    freeze(output)
    torch.set_num_threads(2)
    saved = torch.load(baseline, map_location='cpu', weights_only=True)
    if set(saved['training_families']) & set(TRAIN + VALIDATION + TEST):
        raise ValueError('new family overlaps frozen checkpoint')
    if (set(TRAIN) & set(TEST)) or (set(VALIDATION) & set(TEST + TRAIN)):
        raise ValueError('overlapping motion-study splits')
    write_json(output / 'protocol.json', dict(checkpoint_sha256=checksum(baseline), training=TRAIN,
        validation=VALIDATION, held_out=TEST, weights=[1, 8, 16], epochs=18,
        selection='minimum worst covered validation P95 over fall horizons with at least two source families'))
    cache = prepare_motion(raw, output, TRAIN)
    model = CoupledMarkovDynamics(MarkovConfig(**saved['config'])).eval()
    model.load_state_dict(saved['state_dict'])
    training = extract(model, CachedWindows(cache, TRAIN))
    validation = extract(model, CachedWindows(previous / 'round1' / 'cache', VALIDATION[:2]))
    validation.update(extract(model, CachedWindows(previous / 'ballistic_confirmation' / 'cache', VALIDATION[2:])))
    report = dict(validation=evaluate(validation), training={})
    candidates = {}
    for weight in (1, 8, 16):
        name = f'motion_weight_{weight}'
        candidate, details = fit(training, weight, epochs=18)
        report['training'][name] = details
        report['validation'][name] = evaluate(validation, candidate)['learned_mixture']
        candidates[name] = candidate
        torch.save(candidate.state_dict(), output / (name + '.pt'))
        print(f'{name} validation score={select_score(report["validation"][name]):.4f} m', flush=True)
    selected = min(candidates, key=lambda name: select_score(report['validation'][name]))
    report['selected'] = selected
    write_json(output / 'selection.json', dict(selected=selected, validation_score_m=select_score(report['validation'][selected])))
    write_json(output / 'validation.json', report)
    holdout_root = output / 'holdout'
    holdout_root.mkdir()
    holdout_cache = prepare_motion(raw, holdout_root, TEST)
    holdout = extract(model, CachedWindows(holdout_cache, TEST), source=raw)
    report['held_out'] = evaluate(holdout)
    report['held_out'][selected] = evaluate(holdout, candidates[selected])['learned_mixture']
    write_json(output / 'comparison.json', report)


def run_residual(baseline, raw, previous, original_study, output, validation_only=False):
    torch.set_num_threads(2)
    saved = torch.load(baseline, map_location='cpu', weights_only=True)
    if set(saved['training_families'] + list(TRAIN + VALIDATION + TEST)) & set(RESIDUAL_TEST):
        raise ValueError('residual confirmation families overlap an earlier split')
    model = CoupledMarkovDynamics(MarkovConfig(**saved['config'])).eval()
    model.load_state_dict(saved['state_dict'])
    expected = dict(checkpoint_sha256=checksum(baseline), training=TRAIN, validation=VALIDATION,
                    held_out=RESIDUAL_TEST, residual_limits_m=(.02, .04), weights=(1, 4), epochs=18)
    selection_path = output / 'selection.json'
    if not selection_path.exists():
        output.mkdir(parents=True, exist_ok=False)
        freeze(output)
        write_json(output / 'protocol.json', expected)
        training = extract(model, CachedWindows(original_study / 'cache', TRAIN))
        validation = extract(model, CachedWindows(previous / 'round1' / 'cache', VALIDATION[:2]))
        validation.update(extract(model, CachedWindows(previous / 'ballistic_confirmation' / 'cache', VALIDATION[2:])))
        report = dict(validation=evaluate(validation), training={})
        options = {}
        for limit in expected['residual_limits_m']:
            for weight in expected['weights']:
                name = f'residual_{int(limit * 100)}cm_weight_{weight}'
                candidate, details = fit(training, weight, expected['epochs'], residual_limit_m=limit)
                report['training'][name] = details
                report['validation'][name] = evaluate(validation, candidate)['learned_mixture']
                options[name] = dict(limit_m=limit, weight=weight, features=candidate.head[0].in_features)
                torch.save(candidate.state_dict(), output / (name + '.pt'))
                print(f'{name} validation score={select_score(report["validation"][name]):.4f} m', flush=True)
        selected = min(options, key=lambda name: select_score(report['validation'][name]))
        best = min(('physical', selected), key=lambda name: select_score(report['validation'][name]))
        write_json(output / 'validation.json', report)
        write_json(selection_path, dict(candidate=selected, preferred=best, **options[selected]))
    if validation_only:
        return
    if json.loads((output / 'protocol.json').read_text()) != json.loads(json.dumps(expected)):
        raise ValueError('residual confirmation protocol changed')
    confirmation = output / 'confirmation'
    confirmation.mkdir()
    selected = json.loads(selection_path.read_text())
    head = SupportResidual(selected['features'], selected['limit_m']).eval()
    head.load_state_dict(torch.load(output / (selected['candidate'] + '.pt'), map_location='cpu', weights_only=True))
    cache = prepare_motion(raw, confirmation, RESIDUAL_TEST)
    records = extract(model, CachedWindows(cache, RESIDUAL_TEST), source=raw)
    report = evaluate(records)
    report[selected['candidate']] = evaluate(records, head)['learned_mixture']
    write_json(output / 'comparison.json', dict(selection=selected, held_out=report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--residual-study', type=Path, help='use the audited training cache from this study')
    parser.add_argument('--validation-only', action='store_true')
    args = parser.parse_args()
    if args.residual_study is None:
        if args.validation_only:
            parser.error('--validation-only requires --residual-study')
        run(args.baseline, args.raw, args.previous, args.output)
    else:
        run_residual(args.baseline, args.raw, args.previous, args.residual_study, args.output, args.validation_only)
