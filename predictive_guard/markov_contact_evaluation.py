"""Fit contact parameters on recorded development families and replay fixed cases."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .markov_contact_model import (
    CONTACT_PROTOCOL, apply_contact, forecast_contact, prepare_contact_observation, rollout_observed_groups,
)
from .markov_experiment import CachedWindows, freeze
from .markov_expansion import checksum
from .markov_models import CoupledMarkovDynamics, MarkovConfig
from .markov_motion_delay import moving_fall
from .recurrent_contact_study import verify_supervision
from .rigid_contact import ContactProfile
from .workbench_data import WorkbenchEpisode
from .workbench_learning import write_json


def metrics(records):
    result = {}
    for horizon in range(50, 401, 50):
        steps = [row for row in records if row['horizon_ms'] == horizon]
        phases = {'all': steps}
        for phase in ('free', 'crossing', 'post_contact'):
            phases[phase] = [row for row in steps if row['phase'] == phase]
        detail = {}
        for name, subset in phases.items():
            if not subset:
                continue
            pairs = {key: np.concatenate([row[key] for row in subset]) for key in ('baseline', 'candidate')}
            detail[name] = dict(points=len(pairs['baseline']), families=len({row['family'] for row in subset}),
                                updated=sum(row['updated'] for row in subset),
                                p95_m={key: float(np.quantile(value, .95)) for key, value in pairs.items()},
                                within_5cm={key: float((value <= .05).mean()) for key, value in pairs.items()})
        if detail:
            result[str(horizon)] = detail
    return result


@torch.inference_mode()
def evaluate_family(model, cache, source, family, profiles, training=False, anchor_weight=0., recover_points=False,
                    fixed_collision_geometry=False, recent_history=False, bridge_impact=False, trace_events=False,
                    stage_observed_rollouts=False, appearance=None, recover_appearance=False, short_pair=False):
    dataset = CachedWindows(cache, [family])
    if not len(dataset):
        raise ValueError(f'no sensor windows for family {family}')
    episode = WorkbenchEpisode.load(source / 'episode.npz')
    if recent_history:
        with np.load(source / 'sensors.npz', allow_pickle=False) as archive:
            camera_archive = {key: archive[key] for key in ('rgb', 'depth', 'camera_pose', 'camera_times')}
            depth = camera_archive['depth']
            camera_archive['camera_valid'] = archive['camera_valid'] if 'camera_valid' in archive else (depth > 0).any(axis=(-1, -2))
    contact = min(episode.metadata['environment_contact_times_offline_s'], default=np.inf)
    records = {name: [] for name in profiles}
    timings = []
    input_keys = ('observation', 'patch_labels', 'point_valid', 'joint_state', 'past_actions', 'actions', 'support_plane')
    for index, (_, window) in enumerate(dataset.indices):
        sample = dataset[index]
        eligible = moving_fall(sample)[None] & (sample['supervision_mask'] > .5)
        if not eligible.any():
            continue
        timestamp = float(episode.times[window])
        phases = ['post_contact' if timestamp >= contact else 'crossing' if timestamp + (step + 1) * model.config.period_s >= contact
                  else 'free' for step in range(len(eligible))]
        if training and 'crossing' not in phases:
            continue
        batch = {key: sample[key][None] for key in input_keys}
        history = {name: episode.inputs[name][window] for name in
                   ('depth', 'rgb', 'camera_valid', 'camera_pose', 'camera_intrinsic', 'camera_age')}
        recent_frames = None
        if recent_history:
            times = camera_archive['camera_times']
            delivered = np.flatnonzero(times[:, 1] <= timestamp + 1e-8)[-3:]
            if len(delivered) == 3:
                recent_frames = {name: camera_archive[name][delivered] for name in ('depth', 'rgb', 'camera_valid', 'camera_pose')}
                recent_frames['camera_age'] = np.broadcast_to(timestamp - times[delivered, :1],
                                                               recent_frames['camera_valid'].shape)
                recent_frames['camera_history_offsets'] = np.zeros(3)
                recent_frames['camera_intrinsic'] = np.broadcast_to(history['camera_intrinsic'][-1],
                                                                    (3, *history['camera_intrinsic'].shape[1:]))
        started = perf_counter()
        observation = prepare_contact_observation(model, batch, history, recover_points=recover_points,
                                                  recent_history=recent_frames, bridge_impact=bridge_impact,
                                                  appearance=appearance, recover_appearance=recover_appearance, short_pair=short_pair)
        observation_ms = (perf_counter() - started) * 1000
        staged = {}
        if stage_observed_rollouts:
            for name, profile in profiles.items():
                started = perf_counter()
                rollouts = rollout_observed_groups(*observation[1:], profile, model.config.period_s,
                                                    batch['actions'].shape[1], anchor_weight, fixed_collision_geometry)
                staged[name] = (rollouts, (perf_counter() - started) * 1000)
        started = perf_counter()
        prepared = forecast_contact(model, batch, observation)
        forecast_ms = (perf_counter() - started) * 1000
        base = (prepared[0]['points'][0] - sample['target_points']).norm(dim=-1)
        for name, profile in profiles.items():
            diagnostics = [] if trace_events else None
            rollouts, passive_ms = staged.get(name, (None, 0.))
            started = perf_counter()
            prediction = apply_contact(prepared, model.config, profile, anchor_weight, fixed_collision_geometry,
                                       diagnostics, observed_rollouts=rollouts)
            if not training:
                timings.append(dict(window=window, profile=name, preparation_ms=observation_ms + passive_ms + forecast_ms,
                                    observation_ms=observation_ms + passive_ms, contact_ms=(perf_counter() - started) * 1000,
                                    groups=len(prepared[-1]),
                                    refreshed_points=sum(len(group['indices']) for group in prepared[-1] if group['near_support'])))
                if trace_events:
                    observed_points = eligible.any(dim=0).numpy()
                    relevant = [group for group in diagnostics if observed_points[group['indices']].any()]
                    first = min((event for group in relevant for event in group['support_events_s']), default=None)
                    timings[-1].update(decision_s=timestamp, predicted_support_event_s=first,
                                       offline_support_event_s=contact - timestamp if np.isfinite(contact) else None,
                                       scored_groups=len(relevant),
                                       handoff_steps=[group['cutoff'] + group['fraction'] for group in relevant])
            error = (prediction['points'][0] - sample['target_points']).norm(dim=-1)
            for step, mask in enumerate(eligible):
                if not mask.any() or (training and phases[step] != 'crossing'):
                    continue
                records[name].append(dict(family=family, window=window, phase=phases[step],
                    horizon_ms=round((step + 1) * model.config.period_s * 1000), baseline=base[step, mask].tolist(),
                    candidate=error[step, mask].tolist(), updated=int(prediction['rigid_update'][0, step, mask].sum())))
    return records, timings


def run(args):
    torch.set_num_threads(2)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    freeze(root)
    saved = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    model = CoupledMarkovDynamics(MarkovConfig(**saved['config'])).eval()
    model.load_state_dict(saved['state_dict'])
    fit = tuple(args.fit or ())
    if set(fit) & set(args.families) or set(saved['training_families']) & set(args.families):
        raise ValueError('evaluation families overlap a fitting split')
    write_json(root / 'protocol.json', dict(protocol=CONTACT_PROTOCOL, checkpoint_sha256=checksum(args.checkpoint),
                                          development_families=fit, evaluation_families=args.families,
                                          anchor_weight=args.anchor_weight, recover_points=args.recover_points,
                                          fixed_collision_geometry=args.fixed_collision_geometry,
                                          recent_history=args.recent_history, bridge_impact=args.bridge_impact))
    if fit:
        verify_supervision(args.fit_raw, fit)
        profiles = {f'friction_{mu:g}_inertia_{radius:g}': ContactProfile(friction=mu, inertia_radius_m=radius)
                    for mu in (.20, .40, .60) for radius in (.025, .05)}
        records = {name: [] for name in profiles}
        for family in fit:
            values, _ = evaluate_family(model, args.fit_cache, args.fit_raw / f'{family}_push_drop', family, profiles, True,
                                        args.anchor_weight, args.recover_points, args.fixed_collision_geometry,
                                        args.recent_history, args.bridge_impact)
            for name, rows in values.items():
                records[name].extend(rows)
            print(f'fit case {family} complete', flush=True)
        scores = {}
        for name, rows in records.items():
            by_family = [[error for row in rows if row['family'] == family for error in row['candidate']] for family in fit]
            scores[name] = float(np.mean([np.quantile(values, .95) for values in by_family if values]))
        if not np.isfinite(list(scores.values())).all():
            raise ValueError('contact fitting requires scored crossing windows')
        selected = min(scores, key=scores.get)
        profile = profiles[selected]
        write_json(root / 'fit.json', dict(selected=selected, mean_family_p95_m=scores))
    elif args.profile is not None:
        saved_profile = json.loads(args.profile.read_text())
        if saved_profile['protocol'] != CONTACT_PROTOCOL:
            raise ValueError('unexpected contact profile protocol')
        profile = ContactProfile(**saved_profile['parameters'])
    else:
        profile = ContactProfile()
    write_json(root / 'contact_profile.json', dict(protocol=CONTACT_PROTOCOL, parameters=asdict(profile)))
    write_json(root / 'supervision.json', verify_supervision(args.raw, args.families))
    combined, timing = [], []
    for family in args.families:
        cache = args.cache
        if args.per_family_cache:
            local = args.cache / f'prepared_{family}' / 'cache'
            cache = local if local.exists() else args.cache / 'cache'
        rows, times = evaluate_family(model, cache, args.raw / f'{family}_push_drop', family, {'candidate': profile},
                                      anchor_weight=args.anchor_weight, recover_points=args.recover_points,
                                      fixed_collision_geometry=args.fixed_collision_geometry, recent_history=args.recent_history,
                                      bridge_impact=args.bridge_impact)
        combined.extend(rows['candidate'])
        timing.extend(item['preparation_ms'] + item['contact_ms'] for item in times)
        write_json(root / f'{family}.json', dict(summary=metrics(rows['candidate']), timing=times, windows=rows['candidate']))
        print(f'evaluation case {family} complete', flush=True)
    write_json(root / 'summary.json', dict(metrics=metrics(combined),
               paired_cpu_p95_ms=float(np.quantile(timing, .95)) if timing else None))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--families', type=int, nargs='+', required=True)
    parser.add_argument('--fit', type=int, nargs='+')
    parser.add_argument('--fit-raw', type=Path)
    parser.add_argument('--fit-cache', type=Path)
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--per-family-cache', action='store_true')
    parser.add_argument('--anchor-weight', type=float, default=0.)
    parser.add_argument('--recover-points', action='store_true')
    parser.add_argument('--fixed-collision-geometry', action='store_true')
    parser.add_argument('--recent-history', action='store_true')
    parser.add_argument('--bridge-impact', action='store_true')
    args = parser.parse_args()
    if args.fit and not (args.fit_raw and args.fit_cache):
        parser.error('--fit requires --fit-raw and --fit-cache')
    if not 0. <= args.anchor_weight <= 1.:
        parser.error('--anchor-weight must be between 0 and 1')
    if args.bridge_impact and not args.recent_history:
        parser.error('--bridge-impact requires --recent-history')
    run(args)
