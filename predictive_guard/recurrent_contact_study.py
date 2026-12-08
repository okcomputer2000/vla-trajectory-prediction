"""Train a temporal contact model and score on independently collected families."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .markov_experiment import CachedWindows, freeze
from .markov_expansion import checksum
from .markov_models import CoupledMarkovDynamics, MarkovConfig
from .markov_motion_coverage import TRAIN as ARCHIVED_TRAIN
from .markov_motion_coverage import evaluate
from .markov_motion_delay import moving_fall, prepare_motion
from .recurrent_contact import ContactConfig, RecurrentContactDynamics, baseline_forecast
from .workbench_learning import write_json
from .workbench_training_audit import statistics


TRAIN = tuple(range(10100, 10108))
VALIDATE = (10110, 10111)
HOLDOUT = (10120, 10121, 10122, 10123)
WEIGHTS = (1., 6.)
EPOCHS = 18


def verify_supervision(raw, families):
    report = {}
    for seed in families:
        name = f'{seed}_push_drop'
        audit = json.loads((raw / name / 'supervision_audit.json').read_text())
        if audit['episode_sha256'] != checksum(raw / name / 'episode.npz'):
            raise ValueError(f'{name}: labels differ from the independent audit')
        metrics = audit['metrics']
        render = audit['independent_render']
        interval = metrics['stored_interval_velocity_vs_displacement_mps']['maximum']
        closure = render['metrics']['all_rendered_future_label_error_m']['maximum']
        velocity = metrics['fan_velocity_from_saved_generalized_state_error_mps']['maximum']
        if (render['counts']['material_disagreements'] or interval > 1e-5 or closure > 1e-5 or velocity > 1e-4
                or any(audit['counts'][f'{kind}_off_surface_above_1cm'] for kind in ('fan', 'cube'))):
            raise ValueError(f'{name}: incorrect audited motion supervision')
        report[name] = dict(camera_queries=render['counts']['points'], interval_closure_mps=interval,
                            future_render_error_m=closure, endpoint_velocity_error_mps=velocity)
    return report


@torch.no_grad()
def prepare_features(model, dataset, raw=None):
    records = {}
    for path, values in dataset.records:
        falling = ((values['loss_material'] == 2) & (values['observed'] > .5)
                   & (values['target_current_mask'] > .5) & (values['point_valid'] > .5)
                   & (np.linalg.norm(values['target_current_velocity'], axis=-1) > .2)).any(-1)
        selected = np.flatnonzero(falling | (np.arange(len(falling)) % 12 == 0))
        phase = np.full((len(falling), model.config.horizon), -1)
        if raw is not None:
            with np.load(raw / path.name / 'episode.npz', allow_pickle=False) as episode:
                metadata = json.loads(episode['metadata'].item())
                times = episode['times']
            if len(times) != len(falling):
                raise ValueError('phase timestamps differ from cache')
            contact = min(metadata['environment_contact_times_offline_s'], default=np.inf)
            horizon = np.arange(1, model.config.horizon + 1) * model.config.period_s
            phase = np.where(times[:, None] >= contact, 2, np.where(times[:, None] + horizon < contact, 0, 1))
        chunks = []
        for indices in np.array_split(selected, (len(selected) + 3) // 4):
            batch = {key: torch.tensor(value[indices], dtype=torch.long if key in ('loss_material', 'patch_labels')
                                       else torch.float32) for key, value in values.items()}
            geometry, baseline, physical = baseline_forecast(model, batch)
            # The network is fitted against the original masked supervision.
            # Labels and contact metadata never enter prepare_geometry.
            valid = (batch['point_valid'][:, None] > .5) & (batch['supervision_mask'] > .5)
            fall = valid & moving_fall(batch)[:, None]
            cube = valid & (batch['loss_material'][:, None] == 1) & (batch['target_velocity'].norm(dim=-1) > .05)
            links, _ = model.kinematics(batch['target_joint'][..., :9])
            robot_error = (baseline['links'] - links).norm(dim=-1).amax(-1)
            arm = batch['joint_state'][:, -1, 9:16].norm(dim=-1) > .15
            chunks.append(dict(**geometry, baseline=baseline['points'], physical=physical, target=batch['target_points'],
                target_velocity=batch['target_velocity'], valid_mask=valid, fall=fall, cube=cube, robot=robot_error,
                robot_valid=(batch['target_horizon_valid'] > .5) & arm[:, None], phase=torch.as_tensor(phase[indices])))
        records[path.name] = {key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]}
        print(f'{path.name}: {len(selected)} windows, {int(falling.sum())} with observable falling motion', flush=True)
    return records


def fit(records, config, weight, magnitude_weight=False):
    torch.manual_seed(67)
    model = RecurrentContactDynamics(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    channels = ('position', 'center', 'linear', 'spin', 'normal', 'plane_offset', 'valid', 'labels', 'active',
                'sequence', 'features', 'target', 'target_velocity', 'valid_mask', 'fall', 'cube')
    data = {key: torch.cat([value[key][(value['active'][:, None] & value['valid_mask']).any(dim=(1, 2))]
                            for value in records.values()]) for key in channels}
    count = len(data['features'])
    if count == 0:
        raise ValueError('no training windows with observed airborne patches')
    history = []
    for epoch in range(EPOCHS):
        losses = []
        for indices in torch.randperm(count).split(4):
            batch = {key: value[indices] for key, value in data.items()}
            predicted, velocity, _ = model(batch, batch['target'].shape[1])
            valid = batch['valid_mask'] & batch['active'][:, None]
            error = (predicted - batch['target']).norm(dim=-1)
            speed = (velocity - batch['target_velocity']).norm(dim=-1)
            motion = batch['fall'] | batch['cube']
            if magnitude_weight:
                magnitude = batch['target_velocity'].norm(dim=-1).div(3.).clamp_max(1.)
                priority = motion * (.1 + .9 * magnitude)
            else:
                priority = motion
            weights = valid * (1. + (weight - 1.) * priority)
            per_point = error.square() + .1 * (error - .08).clamp_min(0.) + .001 * (speed.clamp_max(5.).square())
            denominator = weights.sum(dim=(0, 2))
            by_horizon = (per_point * weights).sum(dim=(0, 2)) / denominator.clamp_min(1.)
            loss = by_horizon.sum() / (denominator > 0).sum().clamp_min(1.)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
        if (epoch + 1) % 6 == 0:
            print(f'weight={weight:g} epoch={epoch + 1} loss={history[-1]:.6f}', flush=True)
    return model.eval(), dict(weight=weight, magnitude_weight=magnitude_weight, windows=count, losses=history)


@torch.no_grad()
def evaluate_candidate(records, model, learned):
    data = {}
    elapsed = []
    for name, record in records.items():
        points = []
        for offset in range(len(record['features'])):
            batch = {key: value[offset:offset + 1] for key, value in record.items()}
            started = perf_counter()
            candidate, _, _ = model(batch, batch['target'].shape[1], learned=learned)
            points.append(torch.where(batch['active'][:, None, :, None], candidate, batch['baseline']))
            elapsed.append(1000. * (perf_counter() - started))
        data[name] = dict(record, contact=torch.cat(points))
    return evaluate(data, variants=('contact',))['contact'], statistics(elapsed)


def activation_report(records):
    return {name: [{'points': int(mask.sum()), 'active': int((mask & record['active']).sum())}
                   for mask in record['fall'].unbind(1)] for name, record in records.items()}


def score(metrics):
    horizons = [value['pooled']['p95'] for name, value in metrics.items()
                if name.startswith('fall_') and len(value['families']) >= 2]
    if not horizons:
        raise ValueError('insufficient independent validation coverage')
    return max(horizons)


def run(checkpoint, raw, earlier, output, selection_only=False, prepared=None):
    torch.set_num_threads(2)
    saved = torch.load(checkpoint, weights_only=True, map_location='cpu')
    groups = (set(TRAIN + ARCHIVED_TRAIN), set(VALIDATE), set(HOLDOUT))
    if sum(map(len, groups)) != len(set.union(*groups)) or set(saved['training_families']) & (groups[1] | groups[2]):
        raise ValueError('family splits overlap')
    backbone = CoupledMarkovDynamics(MarkovConfig(**saved['config'])).eval()
    backbone.load_state_dict(saved['state_dict'])
    config = ContactConfig(period_s=backbone.config.period_s)
    selection = output / 'selection.json'
    protocol = dict(checkpoint_sha256=checksum(checkpoint), training=list(TRAIN + ARCHIVED_TRAIN),
                    validation=list(VALIDATE), held_out=list(HOLDOUT), weights=list(WEIGHTS), epochs=EPOCHS,
                    contact_config=asdict(config), magnitude_weight=prepared is not None)
    if not selection.exists():
        output.mkdir(parents=True, exist_ok=False)
        freeze(output)
        write_json(output / 'protocol.json', protocol)
        write_json(output / 'label_checks.json', verify_supervision(raw, TRAIN + VALIDATE))
        if prepared is None:
            cache = prepare_motion(raw, output, TRAIN + VALIDATE)
        else:
            cache = prepared / 'cache'
            reference = json.loads((prepared / 'protocol.json').read_text())
            if any(reference[key] != protocol[key] for key in ('checkpoint_sha256', 'training', 'validation')):
                raise ValueError('prepared cache is from a different experiment split')
            protocol['prepared_cache_sha256'] = checksum(cache / 'complete.json')
            write_json(output / 'protocol.json', protocol)
        training = prepare_features(backbone, CachedWindows(cache, TRAIN))
        training.update(prepare_features(backbone, CachedWindows(earlier / 'cache', ARCHIVED_TRAIN)))
        validation = prepare_features(backbone, CachedWindows(cache, VALIDATE), raw)
        results = evaluate(validation)
        physics = RecurrentContactDynamics(config).eval()
        results['substep_physics'], _ = evaluate_candidate(validation, physics, learned=False)
        reports = {}
        candidates = ['physical', 'substep_physics']
        for weight in WEIGHTS:
            name = f'contact_weight_{int(weight)}'
            model, reports[name] = fit(training, config, weight, magnitude_weight=prepared is not None)
            results[name], _ = evaluate_candidate(validation, model, learned=True)
            torch.save(model.state_dict(), output / (name + '.pt'))
            print(f'{name}: worst validation P95 = {100 * score(results[name]):.2f} cm', flush=True)
            candidates.append(name)
        winner = min(['baseline', *candidates], key=lambda name: score(results[name]))
        best_learned = min(candidates[2:], key=lambda name: score(results[name]))
        scores = {name: score(values) for name, values in results.items()}
        write_json(output / 'validation.json', dict(metrics=results, training=reports, branch_coverage=activation_report(validation)))
        write_json(selection, dict(selected=winner, best_learned=best_learned, validation_score_m=scores))
    if selection_only:
        return
    if prepared is not None:
        protocol['prepared_cache_sha256'] = checksum(prepared / 'cache' / 'complete.json')
    if json.loads((output / 'protocol.json').read_text()) != protocol:
        raise ValueError('saved experiment protocol differs')
    summary = json.loads(selection.read_text())
    confirmation = output / 'holdout'
    confirmation.mkdir()
    write_json(confirmation / 'label_checks.json', verify_supervision(raw, HOLDOUT))
    test = prepare_features(backbone, CachedWindows(prepare_motion(raw, confirmation, HOLDOUT), HOLDOUT), raw)
    report = evaluate(test)
    candidate = RecurrentContactDynamics(config).eval()
    report['substep_physics'], physical_time = evaluate_candidate(test, candidate, learned=False)
    best = summary['best_learned']
    candidate.load_state_dict(torch.load(output / (best + '.pt'), weights_only=True, map_location='cpu'))
    report[best], learned_time = evaluate_candidate(test, candidate, learned=True)
    write_json(output / 'comparison.json', dict(selection=summary, held_out=report, branch_coverage=activation_report(test),
        added_cpu_ms=dict(substep_physics=physical_time, learned=learned_time),
        latency_scope='additional contact forecast using cached sensor features; excludes base rollout, perception, and control'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--earlier', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--selection-only', action='store_true')
    parser.add_argument('--prepared', type=Path, help='reuse an audited first pass and weight by motion magnitude')
    arguments = parser.parse_args()
    run(arguments.checkpoint, arguments.raw, arguments.earlier, arguments.output, arguments.selection_only, arguments.prepared)
