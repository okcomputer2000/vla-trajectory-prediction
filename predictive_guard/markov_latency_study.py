"""Paired CPU timings for the v34 contact forecast and its optimized implementation."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import torch

from .markov_contact_evaluation import evaluate_family, metrics
from .markov_experiment import freeze
from .markov_expansion import checksum
from .markov_models import CoupledMarkovDynamics, MarkovConfig
from .rigid_contact import ContactProfile, contact_impulses
from .workbench_learning import write_json


def timing_summary(timings):
    preparation = np.array([row['preparation_ms'] for row in timings])
    contact = np.array([row['contact_ms'] for row in timings])
    stages = dict(cached_input_total=preparation + contact, contact=contact)
    if 'observation_ms' in timings[0]:
        observation = np.array([row['observation_ms'] for row in timings])
        stages.update(observation=observation, after_observation=preparation + contact - observation)
    return {name: dict(zip(('p50_ms', 'p95_ms'), np.quantile(values, [.5, .95]).tolist()))
            for name, values in stages.items()}


def compare(reference, candidate):
    maximum = 0.
    for before, after in zip(reference, candidate, strict=True):
        keys = ('family', 'window', 'phase', 'horizon_ms', 'updated')
        if any(before[key] != after[key] for key in keys):
            raise ValueError(f'different replay coverage: {before["family"]}/{before["window"]}')
        difference = np.abs(np.asarray(before['candidate']) - after['candidate'])
        maximum = max(maximum, float(difference.max()))
    return maximum


def run(args):
    previous = args.previous.resolve()
    archived = previous / 'study_pinned'
    sys.path.insert(0, str(archived))
    from implementation.markov_contact_evaluation import evaluate_family as evaluate_v34
    from implementation.markov_models import CoupledMarkovDynamics as V34Model, MarkovConfig as V34Config

    torch.set_num_threads(args.threads)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    baseline = V34Model(V34Config(**saved['config'])).eval()
    optimized = CoupledMarkovDynamics(MarkovConfig(**saved['config'])).eval()
    for model in (baseline, optimized):
        model.load_state_dict(saved['state_dict'])
    base_profile = ContactProfile(friction=.2, inertia_radius_m=.025, contact_patch_m=.008, normal_compliance=.3)
    compiled_profile = replace(base_profile, compiled_impulses=True)
    started = perf_counter()
    contact_impulses(np.array([0., 0., -1.]), np.zeros(3), np.zeros((2, 3)), np.array([0., 0., 1.]),
                     np.eye(3), .05, .2, normal_compliance=.3, compiled=True)
    warmup_ms = (perf_counter() - started) * 1000
    variants = {'v34': (baseline, evaluate_v34, base_profile),
                'optimized': (optimized, evaluate_family, compiled_profile)}
    families = json.loads((previous / 'split.json').read_text(encoding='utf-8-sig'))['holdout']
    args.output.mkdir(parents=True, exist_ok=False)
    freeze(args.output)
    write_json(args.output / 'protocol.json', dict(threads=args.threads, repeats=args.repeats, families=families,
                                                  cpu=platform.processor(), jit_warmup_ms=warmup_ms,
                                                  checkpoint_sha256=checksum(args.checkpoint), reference=str(archived)))
    all_timings = {name: [] for name in variants}
    all_records = {name: [] for name in variants}
    max_difference = 0.
    for family in families:
        pairs = {name: [] for name in variants}
        for repeat in range(args.repeats):
            order = tuple(variants) if (family + repeat) % 2 == 0 else tuple(reversed(variants))
            for name in order:
                model, evaluate, profile = variants[name]
                options = {'stage_observed_rollouts': True} if name == 'optimized' else {}
                records, timing = evaluate(model, archived / 'holdout' / str(family) / 'cache',
                                           previous / 'recordings' / f'{family}_push_drop', family,
                                           {'candidate': profile}, anchor_weight=1., recover_points=True,
                                           fixed_collision_geometry=True, recent_history=True, bridge_impact=True,
                                           trace_events=True, **options)
                pairs[name].append(dict(timing=timing, records=records['candidate']))
                all_timings[name].extend(timing)
                if repeat == 0:
                    all_records[name].extend(records['candidate'])
            reference, candidate = (pairs[name][-1] for name in variants)
            max_difference = max(max_difference, compare(reference['records'], candidate['records']))
            if [row['predicted_support_event_s'] for row in reference['timing']] != [
                    row['predicted_support_event_s'] for row in candidate['timing']]:
                before = [row['predicted_support_event_s'] for row in reference['timing']]
                after = [row['predicted_support_event_s'] for row in candidate['timing']]
                if any(left != right and (left is None or right is None or abs(left - right) > 1e-7)
                       for left, right in zip(before, after, strict=True)):
                    raise ValueError(f'different contact events for {family}')
        write_json(args.output / f'{family}.json', pairs)
        print(f'paired {family}', flush=True)
    if max_difference > 1e-5:
        raise ValueError(f'paired point error changed by {max_difference:g} m')
    result = {name: dict(timing=timing_summary(all_timings[name]), score=metrics(all_records[name])) for name in variants}
    write_json(args.output / 'summary.json', dict(windows=len(all_timings['optimized']), max_point_error_delta_m=max_difference,
                                                 variants=result))
    print(json.dumps({name: row['timing'] for name, row in result.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1:
        parser.error('threads and repeats must be positive')
    run(args)
