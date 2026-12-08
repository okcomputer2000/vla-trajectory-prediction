"""Paired validation of depth-first acquisition with a frozen v11 predictor."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .markov_experiment import CachedWindows, prepare_record
from .markov_expansion import checksum, write_arrays
from .markov_models import CoupledMarkovDynamics, MarkovConfig
from .markov_residual_experiment import falling_windows
from .workbench_data import DEPTH_FIRST_PROTOCOL, WorkbenchEpisode
from .workbench_learning import write_json
from .workbench_training_audit import statistics


def recording(root, name):
    path = root / 'recordings' / name
    episode = WorkbenchEpisode.load(path / 'episode.npz')
    with np.load(path / 'offline_truth.npz', allow_pickle=False) as archive:
        truth = {key: archive[key] for key in ('query_references', 'joints', 'controls', 'body_positions', 'body_rotations')}
    return episode, truth


@torch.inference_mode()
def predict(model, dataset, episodes, truth):
    results = {}
    for row in falling_windows(dataset):
        record, window = dataset.indices[row]
        name = dataset.records[record][0].name
        episode = episodes[name]
        references = truth[name]['query_references'][window]
        batch = {key: value.unsqueeze(0) for key, value in dataset[row].items()}
        falling = (batch['loss_material'] == 2) & (batch['point_valid'] > .5)
        falling &= (batch['target_current_mask'] > .5) & (batch['observed'] > .5)
        falling &= batch['target_current_velocity'].norm(dim=-1) > .2
        state = model.posterior(batch)
        position = batch['target_current_points']
        velocity = batch['target_current_velocity']
        exact_position = torch.where(falling[..., None], position, state['position'])
        exact_velocity = torch.where(falling[..., None], velocity, state['velocity'])
        variants = dict(measured=state, exact_position=dict(state, position=exact_position),
                        exact_velocity=dict(state, velocity=exact_velocity),
                        exact_position_velocity=dict(state, position=exact_position, velocity=exact_velocity))
        target = batch['target_points'][0]
        gravity = torch.tensor([0., 0., -9.81])
        seconds = torch.arange(1, target.shape[0] + 1)[:, None, None] * model.config.period_s
        ballistic = position[0] + seconds * velocity[0] + .5 * seconds.square() * gravity
        future = {key: model.rollout(batch, **initial)['points'][0] for key, initial in variants.items()}
        future['gravity_from_exact_state'] = ballistic
        error = {key: (points - target).norm(dim=-1).numpy() for key, points in future.items()}
        current_position_error = (state['position'] - position).norm(dim=-1)[0]
        current_velocity_error = (state['velocity'] - velocity).norm(dim=-1)[0]
        for point in torch.where(falling[0])[0].tolist():
            key = (name, window, *references[point].tolist())
            results[key] = dict(age_s=float(episode.inputs['query_age'][window, point]),
                raw_to_decision_m=float(np.linalg.norm(episode.inputs['queries'][window, point] - position[0, point].numpy())),
                current_position_m=float(current_position_error[point]), current_velocity_mps=float(current_velocity_error[point]),
                valid=batch['supervision_mask'][0, :, point].numpy() > .5,
                future={key: values[:, point] for key, values in error.items()})
    return results


def summarize(rows):
    rows = list(rows)
    result = {key: statistics([row[key] for row in rows]) for key in
              ('age_s', 'raw_to_decision_m', 'current_position_m', 'current_velocity_mps')}
    result['future_m'] = {}
    for step in (0, 3, 7):
        samples = [row for row in rows if row['valid'][step]]
        result['future_m'][str(50 * (step + 1))] = {
            key: statistics([row['future'][key][step] for row in samples]) for key in samples[0]['future']
        } if samples else {}
    return result


def run(baseline, pilot, families):
    summary = pilot / 'comparison.json'
    if summary.exists():
        raise ValueError('retain prior comparison')
    specification = json.loads((baseline / 'cache' / 'split.json').read_text())
    if not set(families) <= set(specification['families']['validation']):
        raise ValueError('paired study requires archived validation families')
    derived = pilot / 'derived'
    derived.mkdir(exist_ok=True)
    episodes, sources = {'baseline': {}, 'depth_first': {}}, {'baseline': {}, 'depth_first': {}}
    reports = []
    coverage = {}
    for seed in families:
        name = f'{seed}_push_drop'
        old, old_truth = recording(baseline, name)
        new, new_truth = recording(pilot, name)
        if new.metadata['protocol'] != DEPTH_FIRST_PROTOCOL:
            raise ValueError('expected the depth-first acquisition protocol')
        for old_value, new_value in ((old.times, new.times), (old.actions, new.actions),
                                     *((values, new_truth[key]) for key, values in old_truth.items() if key != 'query_references')):
            if not np.array_equal(old_value, new_value):
                raise ValueError(f'paired windows, actions or physical state differ for {name}')
        for tag, episode, truth in (('baseline', old, old_truth), ('depth_first', new, new_truth)):
            episodes[tag][name], sources[tag][name] = episode, truth
            valid = episode.inputs['point_valid'] > .5
            lidar = (truth['query_references'][..., 0] < 0) & valid
            if tag == 'depth_first' and ((lidar.sum(-1) > valid.shape[1] // 8).any()
                                         or (episode.inputs['query_age'][lidar] > .100001).any()):
                raise ValueError('LiDAR exceeds its depth-gap quota or maximum age')
            coverage.setdefault(name, {})[tag] = dict(valid=int(valid.sum()), lidar=int(lidar.sum()))
        path = pilot / 'recordings' / name
        prepare_record((path, derived, True, True))
        reports.append(write_arrays(derived / (name + '.npz'), path, pilot / 'cache'))
    write_json(pilot / 'cache' / 'complete.json', dict(recordings=reports))

    torch.set_num_threads(2)
    checkpoint = baseline / 'train_message' / 'best.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = MarkovConfig(**saved['config'])
    if config.history_half_life_s or config.residual_state or set(families) & set(saved['training_families']):
        raise ValueError('expected frozen checkpoint without age weighting or residual adaptation')
    model = CoupledMarkovDynamics(config).eval()
    model.load_state_dict(saved['state_dict'])
    prediction = {tag: predict(model, CachedWindows(root / 'cache', families), episodes[tag], sources[tag])
                  for tag, root in (('baseline', baseline), ('depth_first', pilot))}
    matched = sorted(prediction['baseline'].keys() & prediction['depth_first'].keys())
    for key in matched:
        if not np.array_equal(prediction['baseline'][key]['valid'], prediction['depth_first'][key]['valid']):
            raise ValueError('matched sensor points have different supervision')
    if not matched:
        raise ValueError('no common falling surface measurements')
    write_json(summary, dict(families=families, checkpoint_sha256=checksum(checkpoint), validation_only=True,
        same_physics_and_issued_actions=True, coverage=coverage,
        matched_by='episode, decision window, source, frame or scan, and pixel or return index',
        matched_windows={str(50 * (step + 1)): len({key[:2] for key in matched if prediction['baseline'][key]['valid'][step]})
                         for step in (0, 3, 7)},
        matched={tag: summarize(rows[key] for key in matched) for tag, rows in prediction.items()},
        selected={tag: summarize(rows.values()) for tag, rows in prediction.items()},
        interventions='offline state substitutions with fixed model, memory, acceleration and scene features; effects are not additive',
        gravity_reference='offline exact initial position/velocity and fixed gravity, ignores local rotation acceleration and contacts'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--families', type=int, nargs='+', required=True)
    args = parser.parse_args()
    run(args.baseline, args.pilot, args.families)
