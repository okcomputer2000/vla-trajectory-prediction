"""Fit separate impact coefficients and score untouched Panda families."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .markov_compliance_study import criterion, evaluate_split, summarize_cases
from .markov_contact_evaluation import evaluate_family, metrics
from .markov_experiment import freeze
from .markov_expansion import checksum
from .markov_models import CoupledMarkovDynamics, MarkovConfig
from .recurrent_contact_study import verify_supervision
from .rigid_contact import ContactProfile, contact_impulses
from .workbench_learning import write_json


def archived_replay(root, sources, model, profiles):
    root.mkdir()
    combined = {name: [] for name in profiles}
    for family, raw, cache in sources:
        audited = verify_supervision(raw, [family])
        records, timings = evaluate_family(model, cache, raw / f'{family}_push_drop', family, profiles,
                                           anchor_weight=1., recover_points=True, fixed_collision_geometry=True,
                                           recent_history=True, bridge_impact=True, trace_events=True)
        for name, rows in records.items():
            combined[name].extend(rows)
        write_json(root / f'{family}.json', dict(supervision=audited, windows=records, timings=timings))
        print(f'archived {family}', flush=True)
    write_json(root / 'summary.json', {name: metrics(rows) for name, rows in combined.items()})
    return combined


def run(args):
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    split = json.loads((args.data / 'split.json').read_text(encoding='utf-8-sig'))
    development, holdout, external = (split[key] for key in ('development', 'holdout', 'external'))
    all_families = development + holdout + external
    if len(set(all_families)) != len(all_families) or set(checkpoint['training_families']) & set(all_families):
        raise ValueError('all family splits must be disjoint from each other and the backbone training families')
    model = CoupledMarkovDynamics(MarkovConfig(**checkpoint['config'])).eval()
    model.load_state_dict(checkpoint['state_dict'])
    args.output.mkdir(parents=True, exist_ok=False)
    freeze(args.output)
    base = ContactProfile(friction=.2, inertia_radius_m=.025, contact_patch_m=.008,
                          normal_compliance=.3, compiled_impulses=True)
    measured = replace(base, collision_geometry='measured')
    candidates = {f'{geometry}_impact_{compliance:g}_{friction:g}': replace(
        base, collision_geometry=geometry, impact_compliance=compliance, impact_friction=friction)
        for geometry in ('configured', 'measured_first_impact')
        for compliance, friction in ((0., .2), (.6, .2), (.3, .1), (.3, .35))}
    profiles = dict(v36=base, v37=measured, **candidates)
    write_json(args.output / 'protocol.json', dict(version='panda-contact-event-response-v39', split=split,
                                                  checkpoint_sha256=checksum(args.checkpoint),
                                                  configurations={name: asdict(profile) for name, profile in profiles.items()}))
    started = perf_counter()
    contact_impulses(np.array([0., 0., -1.]), np.zeros(3), np.zeros((2, 3)), np.array([0., 0., 1.]),
                     np.eye(3), .05, .2, normal_compliance=.3, compiled=True)
    write_json(args.output / 'warmup.json', dict(milliseconds=(perf_counter() - started) * 1000))

    cohorts = {}
    for archive, study in ((args.v34, 'study_pinned'), (args.v37, 'study_first_impact')):
        for name, families in (('development', development), ('holdout', external)):
            for family in families:
                cache = archive / study / name / str(family) / 'cache'
                if (cache / 'complete.json').is_file():
                    if family in cohorts:
                        raise ValueError(f'duplicate archived family {family}')
                    cohorts[family] = (family, archive / 'recordings', cache)
    fitted = archived_replay(args.output / 'development', [cohorts[family] for family in development], model, profiles)
    scores = {name: criterion(rows, development) for name, rows in fitted.items()}
    selected = min(candidates, key=lambda name: scores[name]['score_m'])
    write_json(args.output / 'selection.json', dict(selected=selected, scores=scores))
    compared = dict(v36=base, v37=measured, event=candidates[selected])
    tested = evaluate_split(args.output / 'holdout', args.data / 'recordings', holdout, model, compared)
    replayed = archived_replay(args.output / 'external', [cohorts[family] for family in external], model, compared)
    for name, rows in (('holdout', tested), ('external', replayed)):
        write_json(args.output / f'{name}_failures.json', summarize_cases(rows['v36'], rows['event']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--v34', type=Path, required=True)
    parser.add_argument('--v37', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
