"""Offline RGB and RGB-D temporal state estimation on recorded Panda falls."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .markov_experiment import freeze
from .markov_expansion import checksum
from .recurrent_contact_study import verify_supervision
from .workbench_data import WorkbenchEpisode
from .workbench_learning import write_json
from .workbench_simulation import BASE_POSITION


HISTORY = 4
HORIZONS_MS = (50, 100, 150, 200)
GROUPS = ('position', 'linear_velocity', 'angular_velocity', 'p50ms', 'p100ms', 'p150ms', 'p200ms')
ARCHIVES = {
    'panda_recurrent_contact_20261204_v17': range(10100, 10108),
    'panda_fall_audit_20261204_v18': range(10200, 10206),
    'panda_contact_manifold_20261206_v34': (*range(10260, 10264), *range(10270, 10274)),
    'panda_contact_geometry_20261206_v37': range(10300, 10304),
    'panda_event_response_20261206_v39': range(10320, 10324),
}
VALIDATION = tuple(range(10270, 10274))
TEST = tuple(range(10320, 10324))


class TemporalCameraModel(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(HISTORY * channels, 24, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((8, 8)), nn.Flatten(),
        )
        self.regressor = nn.Sequential(nn.Linear(48 * 64 + HISTORY, 128), nn.SiLU(),
                                       nn.Linear(128, len(GROUPS) * 3))

    def forward(self, frames, age_s):
        encoded = self.encoder(frames.flatten(1, 2))
        return self.regressor(torch.cat((encoded, age_s / .05), dim=-1)).unflatten(-1, (len(GROUPS), 3))


def delivered_clips(camera_times, decision_times):
    if (camera_times.ndim != 2 or camera_times.shape[1] != 2 or not np.isfinite(camera_times).all()
            or np.any(camera_times[:, 0] > camera_times[:, 1] + 1e-8)
            or np.any(np.diff(camera_times, axis=0) <= 0.)):
        raise ValueError('invalid camera capture/delivery timeline')
    end = np.searchsorted(camera_times[:, 1], decision_times + 1e-8, side='right')
    return end[:, None] - np.arange(HISTORY, 0, -1)


def load_recording(root, family):
    import json

    name = f'{family}_push_drop'
    source = root / name
    audit = verify_supervision(root, [family])[name]
    manifest = json.loads((source / 'manifest.json').read_text())['sha256']
    for channel in ('sensors.npz', 'offline_truth.npz'):
        if checksum(source / channel) != manifest[channel]:
            raise ValueError(f'{name}: {channel} changed since collection')
    episode = WorkbenchEpisode.load(source / 'episode.npz')
    release = episode.metadata['scene_offline']['release_at_s']
    contact = min(episode.metadata['environment_contact_times_offline_s'], default=np.inf)
    robot_contact = min(episode.metadata['contact_times_s'], default=np.inf)
    times = episode.times
    with np.load(source / 'sensors.npz', allow_pickle=False) as sensors:
        camera_times = sensors['camera_times']
        clips = delivered_clips(camera_times, times)
        fixed_rgb = sensors['rgb'][:, 0]
        fixed_depth = sensors['depth'][:, 0]
    if (fixed_rgb.dtype != np.uint8 or fixed_rgb.shape != (*fixed_depth.shape, 3)
            or len(fixed_rgb) != len(camera_times)):
        raise ValueError(f'{name}: invalid fixed camera channels')
    with np.load(source / 'offline_truth.npz', allow_pickle=False) as truth:
        index = truth['body_names'].tolist().index('falling_body')
        label_times = truth['times']
        positions = truth['body_positions'][:, index] - BASE_POSITION
        velocities = truth['body_velocity'][:, index]

    available = clips[:, 0] >= 0
    selection = available & (times >= release + .06) & (times <= min(release + .9, contact + .45))
    selection &= times < robot_contact
    windows = np.flatnonzero(selection)
    timestamps = times[windows]
    indices = clips[windows]
    age = timestamps[:, None] - camera_times[indices, 0]
    if np.any(camera_times[indices, 1] > timestamps[:, None] + 1e-8):
        raise ValueError(f'{name}: clip contains undelivered pixels')
    if not len(windows):
        raise ValueError(f'{name}: no tracked windows')

    label_indices = np.rint(timestamps * 20).astype(np.int64)
    future_indices = label_indices[:, None] + np.arange(1, len(HORIZONS_MS) + 1)
    future_times = timestamps[:, None] + np.asarray(HORIZONS_MS)[None] / 1000
    valid_future = (future_indices < len(label_times)) & (future_times < robot_contact - 1e-8)
    future_indices = future_indices.clip(max=len(label_times) - 1)
    if not (np.allclose(label_times[label_indices], timestamps, rtol=0., atol=1e-6)
            and np.allclose(label_times[future_indices][valid_future], future_times[valid_future], rtol=0., atol=1e-6)):
        raise ValueError(f'{name}: label and decision times differ')
    target = np.concatenate((positions[label_indices, None], velocities[label_indices, None, 3:],
                             velocities[label_indices, None, :3],
                             positions[future_indices] - positions[label_indices, None]), axis=1)
    if not np.isfinite(target).all():
        raise ValueError(f'{name}: nonfinite state labels')
    phase = np.where(timestamps < contact, 0, np.where((camera_times[indices, 0] >= contact).any(1), 2, 1))
    depth = fixed_depth[indices]
    depth = np.where(np.isfinite(depth) & (depth > 0.), (depth / 3.).clip(0., 1.), 0.)
    return dict(rgb=torch.from_numpy(fixed_rgb[indices].transpose(0, 1, 4, 2, 3).copy()),
                depth=torch.from_numpy(depth[:, :, None].astype(np.float16)),
                age=torch.from_numpy(age.astype(np.float32)), target=torch.from_numpy(target.astype(np.float32)),
                valid=torch.from_numpy(np.column_stack((np.ones((len(windows), 3), dtype=bool), valid_future))),
                family=torch.full((len(windows),), family), window=torch.from_numpy(windows.astype(np.int64)),
                phase=torch.from_numpy(phase.astype(np.int64))), dict(audit, samples=len(windows),
                    phase_counts=np.bincount(phase, minlength=3).tolist(), camera_age_ms=(1000 * np.quantile(age[:, -1], [.0, .95, 1.])).tolist())


def combine(records, families):
    return {key: torch.cat([records[family][key] for family in families]) for key in records[families[0]]}


def camera_input(data, indices, mode):
    rgb = data['rgb'][indices].float().div_(255.)
    if mode == 'rgb':
        return rgb
    return torch.cat((rgb, data['depth'][indices].float()), dim=2)


@torch.inference_mode()
def predict(model, data, mode, mean, scale, batch_size=16):
    predictions = []
    for indices in torch.arange(len(data['age'])).split(batch_size):
        predictions.append(model(camera_input(data, indices, mode), data['age'][indices]) * scale + mean)
    return torch.cat(predictions)


def errors(prediction, data):
    origins = (prediction[:, :1] - data['target'][:, :1]).expand(-1, len(HORIZONS_MS), -1)
    delta = prediction - data['target']
    return torch.cat((delta[:, :3], delta[:, 3:] + origins), dim=1).norm(dim=-1)


def report(prediction, data):
    deviation = errors(prediction, data)
    phases = {'all': torch.ones_like(data['phase'], dtype=torch.bool), 'before_touch': data['phase'] == 0,
              'touch_unobserved': data['phase'] == 1, 'touch_observed': data['phase'] == 2}
    result = {}
    for phase, subset in phases.items():
        result[phase] = {}
        for index, name in enumerate(GROUPS):
            selected = subset & data['valid'][:, index]
            values = deviation[selected, index]
            if len(values):
                result[phase][name] = dict(count=len(values), families=int(data['family'][selected].unique().numel()),
                                           median=float(values.median()), p95=float(torch.quantile(values, .95)))
    return result


def fit(training, validation, mode, epochs, output):
    torch.manual_seed(44)
    model = TemporalCameraModel(channels=3 if mode == 'rgb' else 4)
    mask = training['valid'][..., None]
    count = mask.sum(0).clamp_min(1)
    mean = (training['target'] * mask).sum(0) / count
    spread = (((training['target'] - mean).square() * mask).sum(0) / count).sqrt()
    scale = spread.maximum(torch.tensor([.03, .3, 1., .03, .03, .03, .03])[:, None])
    target = (training['target'] - mean) / scale
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    best = float('inf')
    history = []
    after_contact = validation['phase'] == 2
    if not after_contact.any():
        raise ValueError('validation requires clips with delivered post-contact images')
    for epoch in range(epochs):
        model.train()
        costs = []
        for indices in torch.randperm(len(target)).split(16):
            estimate = model(camera_input(training, indices, mode), training['age'][indices])
            losses = F.smooth_l1_loss(estimate, target[indices], reduction='none').mean(-1)
            valid = training['valid'][indices]
            weight = torch.where(training['phase'][indices, None] == 2, 2., 1.) * valid
            loss = (losses * weight).sum() / weight.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            costs.append(float(loss.detach()))
        model.eval()
        prediction = predict(model, validation, mode, mean, scale)
        selected = validation['valid'][:, (0, 3, 4, 5, 6)] & after_contact[:, None]
        validation_score = float(torch.quantile(errors(prediction, validation)[:, (0, 3, 4, 5, 6)][selected], .95))
        row = dict(epoch=epoch + 1, train_loss=float(np.mean(costs)), validation_observed_position_p95_m=validation_score)
        history.append(row)
        print(f'{mode} {row}', flush=True)
        if validation_score < best:
            best = validation_score
            torch.save(dict(state_dict=model.state_dict(), mode=mode, mean=mean, scale=scale,
                            history_frames=HISTORY, epoch=epoch + 1, horizons_ms=HORIZONS_MS,
                            groups=GROUPS, validation_score_m=best), output / f'{mode}.pt')
        write_json(output / f'{mode}_training.json', history)
    return model


def run(args):
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    freeze(args.output)
    families = tuple(family for group in ARCHIVES.values() for family in group)
    if len(set(families)) != len(families):
        raise ValueError('duplicate recording families')
    train_families = tuple(family for family in families if family not in VALIDATION + TEST)
    write_json(args.output / 'protocol.json', dict(protocol='panda-rgb-temporal-v44', train=train_families,
               validation=VALIDATION, test=TEST, history=HISTORY, horizons_ms=HORIZONS_MS,
               camera='fixed workbench view', input='delivered frames and capture ages only',
               label_scope='state at decision and displacement of body origin before first robot contact',
               window_scope='offline motion cohort from release+60ms to first support touch+450ms, at most release+900ms',
               phases=['before_touch', 'touch_unobserved', 'touch_observed'], units=['m', 'm/s', 'rad/s']))
    records, audit = {}, {}
    for archive, group in ARCHIVES.items():
        for family in group:
            records[family], audit[family] = load_recording(args.results / archive / 'recordings', family)
    write_json(args.output / 'audit.json', audit)
    training, validation, test = (combine(records, group) for group in (train_families, VALIDATION, TEST))
    print('audited windows', [len(part['age']) for part in (training, validation, test)], flush=True)
    modes = ('rgb', 'rgbd') if args.mode == 'both' else (args.mode,)
    results = {}
    for mode in modes:
        model = fit(training, validation, mode, args.epochs, args.output)
        saved = torch.load(args.output / f'{mode}.pt', weights_only=True, map_location='cpu')
        model.load_state_dict(saved['state_dict'])
        model.eval()
        estimate = predict(model, test, mode, saved['mean'], saved['scale'])
        persistence = estimate.clone()
        persistence[:, 3:] = estimate[:, 1:2] * torch.tensor(HORIZONS_MS)[None, :, None] / 1000
        records_by_family = {}
        for family in TEST:
            selected = test['family'] == family
            records_by_family[family] = report(estimate[selected], {key: value[selected] for key, value in test.items()})
        latencies = []
        with torch.inference_mode():
            for index in range(min(40, len(test['age']))):
                started = perf_counter()
                indices = slice(index, index + 1)
                model(camera_input(test, indices, mode), test['age'][indices])
                if index >= 5:
                    latencies.append(1000 * (perf_counter() - started))
        results[mode] = dict(selected_epoch=saved['epoch'], test=report(estimate, test),
                             constant_velocity=report(persistence, test), families=records_by_family,
                             input_and_model_cpu_p95_ms=float(np.quantile(latencies, .95)))
        torch.save(dict(family=test['family'], window=test['window'], phase=test['phase'],
                        valid=test['valid'], target=test['target'], prediction=estimate), args.output / f'{mode}_test.pt')
        write_json(args.output / 'summary.json', results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--mode', choices=('rgb', 'rgbd', 'both'), default='both')
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error('epochs and threads must be positive')
    run(args)
