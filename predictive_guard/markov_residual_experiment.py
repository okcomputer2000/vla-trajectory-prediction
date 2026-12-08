"""Compare residual adaptation and age weighting on the frozen v11 split."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .markov_experiment import CachedWindows, freeze, loss
from .markov_models import CoupledMarkovDynamics, MarkovConfig, initialize_compatible
from .workbench_learning import write_json


PROTOCOL = 'panda-rgbd-lidar/markov-residual-history-v12'


def falling_windows(dataset):
    selected = []
    for row, (record_index, window) in enumerate(dataset.indices):
        _, values = dataset.records[record_index]
        valid = (values['loss_material'][window] == 2) & (values['point_valid'][window] > .5)
        valid &= (values['target_current_mask'][window] > .5) & (values['observed'][window] > .5)
        valid &= np.linalg.norm(values['target_current_velocity'][window], axis=-1) > .2
        if valid.any():
            selected.append(row)
    return selected


def vector_summary(vectors):
    vectors = torch.cat(vectors).numpy()
    return dict(points=len(vectors), signed_mean=vectors.mean(0).tolist(),
                p95=float(np.percentile(np.linalg.norm(vectors, axis=-1), 95)))


@torch.inference_mode()
def analyze(model, dataset, selected, device, oracle=False):
    model.eval()
    horizons = range(50, 401, 50)
    residuals = {name: [] for name in ('position_m', 'velocity_mps')}
    residuals.update({f'future_{time_ms}ms_m': [] for time_ms in horizons})
    if oracle:
        residuals.update({f'exact_pos_vel_{time_ms}ms_m': [] for time_ms in horizons})
    for batch in DataLoader(Subset(dataset, selected), batch_size=4):
        batch = {name: value.to(device) for name, value in batch.items()}
        falling = (batch['loss_material'] == 2) & (batch['point_valid'] > .5)
        falling &= (batch['target_current_mask'] > .5) & (batch['observed'] > .5)
        falling &= batch['target_current_velocity'].norm(dim=-1) > .2
        state = model.posterior(batch)
        prediction = model.rollout(batch, **state)
        residuals['position_m'].append((batch['target_current_points'] - state['position'])[falling].cpu())
        residuals['velocity_mps'].append((batch['target_current_velocity'] - state['velocity'])[falling].cpu())
        if oracle:
            mask = falling[..., None]
            exact_state = dict(state, position=torch.where(mask, batch['target_current_points'], state['position']),
                               velocity=torch.where(mask, batch['target_current_velocity'], state['velocity']))
            exact = model.rollout(batch, **exact_state)
        for step, time_ms in enumerate(horizons):
            valid = falling & (batch['supervision_mask'][:, step] > .5)
            target = batch['target_points'][:, step]
            residuals[f'future_{time_ms}ms_m'].append((target - prediction['points'][:, step])[valid].cpu())
            if oracle:
                residuals[f'exact_pos_vel_{time_ms}ms_m'].append((target - exact['points'][:, step])[valid].cpu())
    return {name: vector_summary(rows) if any(len(row) for row in rows) else None
            for name, rows in residuals.items()}


def fit(model, training, falling, device, steps, seed, balance_horizons=False):
    model.requires_grad_(False)
    state_head = model.environment.state_residual.requires_grad_(True)
    transition_head = model.environment.transition[-1].requires_grad_(True)
    optimizer = torch.optim.AdamW([
        dict(params=state_head.parameters(), lr=.0004 if balance_horizons else .001),
        dict(params=transition_head.parameters(), lr=.00004 if balance_horizons else .00012),
    ], weight_decay=.0001)
    rng = np.random.default_rng(seed)
    background = np.setdiff1d(np.arange(len(training)), falling)
    long_windows = []
    if balance_horizons:
        for row in falling:
            record, index = training.indices[row]
            values = training.records[record][1]
            moving = (values['loss_material'][index] == 2) & (values['target_current_mask'][index] > .5)
            moving &= (values['point_valid'][index] > .5) & (values['observed'][index] > .5)
            moving &= np.linalg.norm(values['target_current_velocity'][index], axis=-1) > .2
            if (moving & (values['supervision_mask'][index, -1] > .5)).any():
                long_windows.append(row)
        if not long_windows:
            raise ValueError('balanced adaptation needs valid 400 ms training windows')
    update_losses = []
    model.train()
    for _ in range(steps):
        moving_indices = (np.concatenate((rng.choice(falling, 2), rng.choice(long_windows, 2)))
                          if balance_horizons else rng.choice(falling, 4))
        indices = np.concatenate((moving_indices, rng.choice(background, 4)))
        batch = torch.utils.data.default_collate([training[index] for index in indices])
        batch = {name: value.to(device) for name, value in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch)
        valid = (batch['loss_material'] == 2) & (batch['point_valid'] > .5)
        valid &= (batch['target_current_mask'] > .5) & (batch['observed'] > .5)
        valid &= batch['target_current_velocity'].norm(dim=-1) > .2
        position_error = (prediction['initial_points'] - batch['target_current_points']).norm(dim=-1)
        velocity_error = (prediction['initial_velocity'] - batch['target_current_velocity']).norm(dim=-1)
        current = position_error.square() + .05 * velocity_error.square()
        future_error = (prediction['points'] - batch['target_points']).norm(dim=-1)
        future_valid = valid[:, None] & (batch['supervision_mask'] > .5)
        tail = (future_error - .08).clamp_min(0).square()
        value = loss(prediction, batch, model.kinematics)
        value += 4. * (current * valid).sum() / valid.sum().clamp_min(1)
        if balance_horizons:
            counts = future_valid.sum((0, 2))
            tail_by_horizon = (tail * future_valid).sum((0, 2)) / counts.clamp_min(1)
            value += 16. * tail_by_horizon.sum() / (counts > 0).sum().clamp_min(1)
        else:
            value += 8. * (tail * future_valid).sum() / future_valid.sum().clamp_min(1)
        if not torch.isfinite(value):
            raise ValueError('non-finite residual adaptation loss')
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        update_losses.append(float(value.detach()))
    return update_losses


def run(root, checkpoint, output, steps, device, balance_horizons=False):
    if steps < 1:
        raise ValueError('train for at least one update')
    spec = json.loads((root / 'split.json').read_text())
    if spec.get('experiment_version') != 'panda-precontact-expansion-v11':
        raise ValueError('use the frozen v11 precontact data')
    train_families = spec['families']['train']
    validation_families = spec['families']['validation']
    torch.set_num_threads(2)
    seed = 23
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if set(saved['training_families']) != set(train_families):
        raise ValueError('checkpoint and adaptation training families differ')
    if set(train_families) & (set(validation_families) | set(spec['families']['test'])):
        raise ValueError('experiment splits overlap')
    output.mkdir(parents=True, exist_ok=False)
    freeze(output)
    training = CachedWindows(root, train_families)
    validation = CachedWindows(root, validation_families)
    train_selected = falling_windows(training)
    validation_selected = falling_windows(validation)
    if not train_selected or not validation_selected or len(train_selected) == len(training):
        raise ValueError('expected observed falling and background windows')
    write_json(output / 'protocol.json', dict(
        protocol=PROTOCOL, data=str(root), checkpoint=str(checkpoint),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        split_sha256=hashlib.sha256((root / 'split.json').read_bytes()).hexdigest(),
        training_families=train_families, validation_families=validation_families,
        steps_per_adaptation=steps, seed=seed, device=device, balance_horizons=balance_horizons,
        training_windows=len(training), training_falling_windows=len(train_selected),
        validation_windows=len(validation), validation_falling_windows=len(validation_selected),
        test_predictions_used=False))
    original = MarkovConfig(**saved['config'])
    report = {}
    half_life = .096 if balance_horizons else .048
    variants = (
        ('baseline', original),
        ('history_only', replace(original, protocol=PROTOCOL, history_half_life_s=half_life)),
        ('residual_only', replace(original, protocol=PROTOCOL, residual_state=True)),
        ('both', replace(original, protocol=PROTOCOL, history_half_life_s=half_life, residual_state=True)),
    )
    for name, config in variants:
        print(f'Evaluating {name}', flush=True)
        torch.manual_seed(seed)
        model = CoupledMarkovDynamics(config).to(device)
        initialize_compatible(model, saved['state_dict'])
        if config.residual_state:
            training_loss = fit(model, training, train_selected, device, steps, seed, balance_horizons)
            write_json(output / f'{name}_training_loss.json', training_loss)
        if name != 'baseline':
            torch.save(dict(config=asdict(config), state_dict=model.state_dict(), seed=seed,
                            epoch=saved['epoch'], residual_updates=steps if config.residual_state else 0,
                            training_families=train_families, validation_families=validation_families),
                       output / f'{name}.pt')
        diagnostics = analyze(model, validation, validation_selected, device, oracle=name == 'baseline')
        report[name] = dict(diagnostics=diagnostics, evaluated_windows=len(validation_selected))
        write_json(output / 'comparison.json', report)
        print(json.dumps(dict(variant=name, diagnostics=diagnostics)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--steps', default=48, type=int)
    parser.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    parser.add_argument('--balance-horizons', action='store_true')
    args = parser.parse_args()
    run(args.data, args.checkpoint, args.output, args.steps, args.device, args.balance_horizons)


if __name__ == '__main__':
    main()
