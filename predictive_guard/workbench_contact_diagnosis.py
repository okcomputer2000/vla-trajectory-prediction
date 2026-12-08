"""Offline validation breakdown around observed fan/robot contacts; never inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .workbench_data import WorkbenchEpisode, WorkbenchWindows
from .workbench_models import CoupledWorkbenchDynamics, WorkbenchModelConfig


@torch.inference_mode()
def diagnose(root, checkpoint, output, device='cuda'):
    if output.exists():
        raise ValueError('retain prior diagnosis')
    torch.set_num_threads(2)
    specification = json.loads((root / 'split.json').read_text())
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    seeds = specification['families']['validation']
    if set(saved['training_families']) & set(seeds):
        raise ValueError('validation overlaps training')
    model = CoupledWorkbenchDynamics(WorkbenchModelConfig(**saved['config'])).to(device).eval()
    model.load_state_dict(saved['state_dict'])
    groups = {}
    for seed in seeds:
        for path in sorted(root.glob(f'{seed}_*/episode.npz')):
            episode = WorkbenchEpisode.load(path)
            contacts = np.asarray(episode.metadata['contact_times_s'])
            release = episode.metadata['scene_offline']['release_at_s']
            offset = 0
            loader = DataLoader(WorkbenchWindows([episode], motion_features=model.config.motion_features), batch_size=4)
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                prediction = model(batch)
                n = len(batch['actions'])
                times = episode.times[offset:offset+n]
                observed = times[:, None] - batch['query_age'].cpu().numpy() > release + .08
                eligible = ((batch['loss_material'].cpu().numpy() == 2)[:, None]
                            & observed[:, None] & (batch['point_valid'].cpu().numpy()[:, None] > .5)
                            & (batch['supervision_mask'].cpu().numpy() > .5)
                            & (batch['target_velocity'].norm(dim=-1).cpu().numpy() > .2)
                            & (batch['target_horizon_valid'].cpu().numpy()[..., None] > .5))
                error = (prediction['points'] - batch['target_points']).norm(dim=-1).cpu().numpy()
                velocity_error = (prediction['endpoint_velocity'] - batch['target_endpoint_velocity']).norm(dim=-1).cpu().numpy()
                for h in range(model.config.horizon):
                    for row, time in enumerate(times):
                        had_contact = bool(np.any(contacts <= time + 1e-8))
                        upcoming_contact = bool(np.any((contacts > time + 1e-8)
                                                       & (contacts <= time + (h+1)*model.config.period_s + 1e-8)))
                        phase = ('after_observed_contact' if had_contact else
                                 'first_contact_within_prediction' if upcoming_contact else 'no_contact_before_endpoint')
                        selected = eligible[row, h]
                        if not selected.any():
                            continue
                        key = f'{phase}/{h+1}'
                        group = groups.setdefault(key, dict(position=[], velocity=[], families=set(), windows=set()))
                        group['position'].extend(error[row, h, selected].tolist())
                        group['velocity'].extend(velocity_error[row, h, selected].tolist())
                        group['families'].add(seed)
                        group['windows'].add((path.parent.name, offset+row))
                offset += n
    def statistics(values, unit):
        return dict(n=len(values), mean=float(np.mean(values)), p95=float(np.percentile(values, 95)), unit=unit)
    report = dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), split='validation',
                  interpretation='offline simulator contact labels split scoring only; no contact oracle enters model; endpoint velocity differs from interval-average velocity',
                  groups={key: dict(position=statistics(g['position'], 'm'), endpoint_velocity=statistics(g['velocity'], 'm/s'),
                                    families=sorted(g['families']), windows=len(g['windows'])) for key, g in sorted(groups.items())})
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report['groups'].items() if k.endswith('/8')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    diagnose(args.data, args.checkpoint, args.output, args.device)
