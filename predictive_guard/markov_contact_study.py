"""Validate the effect of tangential motion after observed support contact."""

import argparse
from pathlib import Path

import torch

from .markov_experiment import CachedWindows, freeze
from .markov_models import CoupledMarkovDynamics, MarkovConfig
from .markov_motion_coverage import TEST, VALIDATION, evaluate, extract, select_score
from .workbench_learning import write_json


def run(checkpoint, previous, study, raw, output):
    output.mkdir(parents=True, exist_ok=False)
    freeze(output)
    torch.set_num_threads(2)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = MarkovConfig(**saved['config'])
    if set(saved['training_families']) & set(VALIDATION + TEST):
        raise ValueError('validation and holdout must be independent of checkpoint training')
    validation_parts = (
        CachedWindows(previous / 'round1' / 'cache', VALIDATION[:2]),
        CachedWindows(previous / 'ballistic_confirmation' / 'cache', VALIDATION[2:]),
    )
    model = CoupledMarkovDynamics(config).eval()
    model.load_state_dict(saved['state_dict'])
    variants = (0., .06, .12)
    reports = {}
    scores = {}
    for scale in variants:
        records = {}
        for data in validation_parts:
            records.update(extract(model, data, tangent_decay_s=scale))
        metrics = evaluate(records)['physical']
        reports[str(scale)] = metrics
        scores[scale] = select_score(metrics)
        print(f'tangent decay={scale:.2f} s validation score={scores[scale]:.4f} m', flush=True)
    best = min(variants, key=scores.get)
    write_json(output / 'selection.json', dict(tangent_decay_s=best, validation_score_m=scores))
    test = CachedWindows(study / 'holdout' / 'cache', TEST)
    write_json(output / 'comparison.json', dict(selected_tangent_decay_s=best, validation=reports,
        held_out=evaluate(extract(model, test, source=raw, tangent_decay_s=best))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.checkpoint, args.previous, args.study, args.raw, args.output)
