"""Validation-only sensor and trajectory review; offline labels select the view."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .workbench_data import WorkbenchEpisode, WorkbenchWindows
from .workbench_models import CoupledWorkbenchDynamics, WorkbenchModelConfig


@torch.inference_mode()
def review(root: Path, checkpoint: Path, output: Path):
    if output.with_suffix('.png').exists():
        raise ValueError('retain previous prediction review')
    torch.set_num_threads(2)
    specification = json.loads((root / 'split.json').read_text())
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if set(saved['training_families']) & set(specification['families']['validation']):
        raise ValueError('validation source overlaps training')
    # First validation family with observed falling geometry. Window selection
    # uses coverage only, never the prediction error or the model's output.
    chosen = None
    for seed in specification['families']['validation']:
        path = root / f'{seed}_push_drop' / 'episode.npz'
        episode = WorkbenchEpisode.load(path)
        release = episode.metadata['scene_offline']['release_at_s']
        observed = episode.times[:, None] - episode.inputs['query_age'] > release + .08
        selected = ((episode.material_labels == 2) & observed & (episode.current_mask > .5)
                    & (episode.inputs['point_valid'] > .5)
                    & (np.linalg.norm(episode.current_velocity, axis=-1) > .2)
                    & (episode.supervision_mask[:, -1] > .5))
        counts = selected.sum(1) * (episode.horizon_valid[:, -1] > .5)
        index = int(counts.argmax())
        if counts[index] >= 3:
            chosen = path, episode, index, selected[index]
            break
    if chosen is None:
        raise ValueError('no full-horizon observed fall for trajectory review')
    path, episode, index, selected = chosen
    model = CoupledWorkbenchDynamics(WorkbenchModelConfig(**saved['config'])).eval()
    model.load_state_dict(saved['state_dict'])
    sample = WorkbenchWindows([episode], motion_features=model.config.motion_features)[index]
    prediction = model({k: v[None] for k, v in sample.items()})
    ids = np.flatnonzero(selected)
    ids = ids[np.linspace(0, len(ids)-1, min(len(ids), 8), dtype=int)]
    predicted = np.concatenate((prediction['initial_points'][0][ids][None].numpy(),
                                prediction['points'][0][:, ids].numpy()), axis=0)
    actual = np.concatenate((episode.current_points[index][ids][None],
                             episode.truth_points[index][:, ids]), axis=0)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13, 4.8))
    for camera, title in enumerate(('Delivered external RGB', 'Delivered wrist RGB')):
        axis = fig.add_subplot(1, 3, camera+1)
        axis.imshow(episode.inputs['rgb'][index, -1, camera])
        age = episode.inputs['camera_age'][index, -1, camera]
        axis.set_title(f'{title}\nimage age {age*1000:.0f} ms', fontsize=11)
        axis.axis('off')
    axis = fig.add_subplot(1, 3, 3, projection='3d')
    for point in range(len(ids)):
        axis.plot(*actual[:, point].T, color='black', alpha=.45, linewidth=1,
                  label='Offline actual' if point == 0 else None)
        axis.plot(*predicted[:, point].T, color='tab:orange', alpha=.75, linewidth=1.3,
                  label='Learned prediction' if point == 0 else None)
        axis.scatter(*actual[0, point], color='black', s=8)
    axis.set(xlabel='Base x (m)', ylabel='Base y (m)', zlabel='Base z (m)',
             title='Observed falling surface: current to +0.4 s')
    from matplotlib.ticker import MaxNLocator
    for coord in (axis.xaxis, axis.yaxis, axis.zaxis):
        coord.set_major_locator(MaxNLocator(nbins=3))
        coord.label.set_fontsize(9)
    axis.tick_params(labelsize=8)
    axis.title.set_fontsize(11)
    extent = np.ptp(np.concatenate((actual, predicted)).reshape(-1, 3), axis=0)
    axis.set_box_aspect(np.maximum(extent, .08))
    axis.legend(fontsize=7)
    fig.suptitle(f'Validation family {episode.metadata["family_id"]}, t={episode.times[index]:.2f} s', fontsize=13, y=.97)
    fig.subplots_adjust(left=.02, right=.97, bottom=.15, top=.78, wspace=.20)
    fig.savefig(output.with_suffix('.png'), dpi=170, bbox_inches='tight', pad_inches=.25)
    fig.savefig(output.with_suffix('.svg'), bbox_inches='tight', pad_inches=.25)
    output.with_suffix('.json').write_text(json.dumps(dict(
        recording=str(path), index=index, time_s=float(episode.times[index]), query_indices=ids.tolist(),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        selection='first validation push_drop family with >=3 full-horizon observed falling points; maximum coverage window; no error-based selection',
        actual=actual.tolist(), predicted=predicted.tolist(),
        interpretation='qualitative offline validation diagnostic, not an independent safety trial; object labels used only to select plotted points'), indent=2))
    print(json.dumps(dict(recording=str(path), index=index, points=len(ids))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    review(args.data, args.checkpoint, args.output)
