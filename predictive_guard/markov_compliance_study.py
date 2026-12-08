"""Fit normal-impulse compliance on development families and score a frozen holdout."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch

from predictive_guard.markov_contact_evaluation import evaluate_family, metrics
from predictive_guard.markov_experiment import freeze
from predictive_guard.markov_expansion import checksum
from predictive_guard.markov_models import CoupledMarkovDynamics, MarkovConfig
from predictive_guard.markov_motion_audit import audit_record
from predictive_guard.markov_motion_delay import prepare_motion
from predictive_guard.recurrent_contact_study import verify_supervision
from predictive_guard.rigid_contact import ContactProfile
from predictive_guard.workbench_learning import write_json


def summarize_cases(reference, candidate):
    cases = []
    for old, new in zip(reference, candidate, strict=True):
        keys = ('family', 'window', 'horizon_ms', 'phase')
        if any(old[key] != new[key] for key in keys) or old['baseline'] != new['baseline']:
            raise ValueError('profiles must be compared on the same supervision')
        old_error, new_error = (float(np.quantile(row['candidate'], .95)) for row in (old, new))
        if max(old_error, new_error) > .05:
            cases.append(dict({key: old[key] for key in keys}, reference_m=old_error, candidate_m=new_error,
                              scored_points=len(old['baseline']), updated_before=old['updated'], updated_after=new['updated']))
    return cases


def evaluate_split(root, raw, families, model, profiles):
    root.mkdir()
    write_json(root / 'supervision.json', verify_supervision(raw, families))
    combined = {name: [] for name in profiles}
    all_timing = {name: [] for name in profiles}
    audited = []
    for family in families:
        directory = root / str(family)
        directory.mkdir()
        cache = prepare_motion(raw, directory, [family])
        manifest = json.loads((cache / 'complete.json').read_text())
        audit, _ = audit_record(cache, manifest['recordings'][0])
        if audit['max_interval_velocity_error_mps'] > 1e-5:
            raise ValueError(f'cached displacement does not close: {family}')
        audited.append(audit)
        write_json(root / 'cache_audit.json', audited)
        records, timings = evaluate_family(model, cache, raw / f'{family}_push_drop', family, profiles,
                                           anchor_weight=1., recover_points=True, fixed_collision_geometry=True,
                                           recent_history=True, bridge_impact=True, trace_events=True)
        for name, rows in records.items():
            combined[name].extend(rows)
        for row in timings:
            all_timing[row['profile']].append(row['preparation_ms'] + row['contact_ms'])
        write_json(directory / 'evaluation.json', dict(metrics={name: metrics(rows) for name, rows in records.items()},
                                                       timings=timings, windows=records))
        print(f'evaluated {family}', flush=True)
    summary = {name: dict(metrics=metrics(rows), p95_cpu_ms=float(np.quantile(all_timing[name], .95)))
               for name, rows in combined.items()}
    write_json(root / 'summary.json', summary)
    return combined


def criterion(rows, families):
    errors = [[error for row in rows if row['family'] == family and row['phase'] == 'crossing'
               and row['horizon_ms'] <= 200 for error in row['candidate']] for family in families]
    values = [float(np.quantile(values, .95)) for values in errors if values]
    if not values:
        raise ValueError('development split has no crossing supervision')
    return dict(score_m=float(np.mean(values)), families_with_coverage=sum(bool(group) for group in errors))


def run(args):
    torch.set_num_threads(2)
    saved = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    split = json.loads(args.split.read_text(encoding='utf-8-sig'))
    development, holdout = split['development'], split['holdout']
    if set(development) & set(holdout) or set(saved['training_families']) & set(development + holdout):
        raise ValueError('family splits must be disjoint')
    if not all((args.raw / f'{family}_push_drop' / 'manifest.json').is_file() for family in development + holdout):
        raise ValueError('all recordings must finish collection and audit before replay')
    model = CoupledMarkovDynamics(MarkovConfig(**saved['config'])).eval()
    model.load_state_dict(saved['state_dict'])
    args.output.mkdir(parents=True, exist_ok=False)
    freeze(args.output)
    reference = ContactProfile(friction=.2, inertia_radius_m=.025, contact_patch_m=.008)
    if args.geometry:
        reference = replace(reference, normal_compliance=.3, compiled_impulses=True)
        reference_name = 'v36'
        options = {reference_name: reference, **{name: replace(reference, collision_geometry=name)
                                                for name in ('measured', 'measured_fixed_inertia', 'measured_first_impact')}}
    else:
        reference_name = 'v29'
        options = {reference_name: reference, **{f'compliance_{weight:g}': replace(reference, normal_compliance=weight)
                                                for weight in (.03, .1, .3)}}
    write_json(args.output / 'protocol.json', dict(split=split, split_sha256=checksum(args.split),
                                                   checkpoint_sha256=checksum(args.checkpoint),
                                                   profiles={name: asdict(value) for name, value in options.items()}))
    fitted = evaluate_split(args.output / 'development', args.raw, development, model, options)
    scores = {name: criterion(rows, development) for name, rows in fitted.items()}
    best = min((name for name in options if name != reference_name), key=lambda name: scores[name]['score_m'])
    beats_reference = scores[best]['score_m'] < scores[reference_name]['score_m']
    selection = dict(selected_candidate=best, scores=scores, reference=reference_name, beats_reference=beats_reference)
    if not args.geometry:
        selection['beats_v29'] = beats_reference
    write_json(args.output / 'selection.json', selection)
    compared = {reference_name: reference, best: options[best]}
    if not args.geometry:
        compared['v27'] = replace(reference, contact_patch_m=0.)
    tested = evaluate_split(args.output / 'holdout', args.raw, holdout, model, compared)
    write_json(args.output / 'holdout_failures.json', summarize_cases(tested[reference_name], tested[best]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--geometry', action='store_true', help='compare measured contact geometry against v36')
    run(parser.parse_args())
