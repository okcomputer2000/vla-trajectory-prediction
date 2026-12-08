"""Immutable clean-data gate before optimizing coupled workbench predictors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .workbench_data import WorkbenchWindows, require_clean_training_protocol
from .workbench_learning import write_json, freeze_source
from .workbench_models import CoupledWorkbenchDynamics, WorkbenchModelConfig


def preflight(root, output, original):
    output.mkdir(parents=True, exist_ok=False)
    freeze_source(output)
    specification = json.loads((root/'split.json').read_text())
    require_clean_training_protocol(specification['protocol'])
    complete = json.loads((root/'collection_complete.json').read_text())
    groups = [set(group) for group in specification['families'].values()]
    if any(group & previous for index, group in enumerate(groups) for previous in groups[:index]):
        raise ValueError('source-family overlap')
    manifests, reports = {}, []
    validation_counts = {f'{name}_{horizon}': 0 for name in ('cube','fan') for horizon in (3,7)}
    expected = sum(len(group) for group in groups)*3
    if complete['episodes'] != expected:
        raise ValueError('incomplete clean collection')
    for split, families in specification['families'].items():
        for family in families:
            paths = sorted(root.glob(f'{family}_*/manifest.json'))
            if len(paths) != 3:
                raise ValueError('incomplete source family')
            for path in paths:
                entry = json.loads(path.read_text())
                manifest = entry['sha256']
                for name, checksum in manifest.items():
                    if hashlib.sha256((path.parent/name).read_bytes()).hexdigest() != checksum:
                        raise ValueError('recording changed after audit')
                audit = json.loads((path.parent/entry.get('accepted_supervision_audit','supervision_audit.json')).read_text())
                visual = audit['independent_render']['counts']
                if visual['audit_offsamples'] or visual['material_disagreements']:
                    raise ValueError('contaminated visual labels')
                for category in ('cube', 'fan'):
                    if audit['counts'][f'{category}_off_surface_above_1cm']:
                        raise ValueError('material labels lie off their actual surface')
                    velocity = audit['metrics'][f'{category}_velocity_from_saved_generalized_state_error_mps']
                    if velocity is not None and velocity['maximum'] > 1e-5:
                        raise ValueError('incorrect instantaneous velocity labels')
                old_directory = original/path.parent.name
                with np.load(path.parent/'offline_truth.npz', allow_pickle=False) as clean, np.load(old_directory/'offline_truth.npz', allow_pickle=False) as old:
                    for key in ('joints', 'times', 'body_positions', 'body_rotations', 'controls', 'issued_chunks'):
                        if not np.array_equal(clean[key], old[key]):
                            raise ValueError('cleaning changed the physical experiment')
                with np.load(path.parent/'episode.npz', allow_pickle=False) as episode, np.load(path.parent/'sensors.npz', allow_pickle=False) as sensors:
                    observations = episode['input_joint_state']
                    ages = episode['input_encoder_age']
                    times = episode['times'][:,None] - np.arange(observations.shape[1]-1,-1,-1)[None]*.05
                    records = sensors['encoders']
                    captures = times-ages
                    indices = np.abs(captures[...,None]-records[:,0]).argmin(-1)
                    measured = records[indices,2:].copy()
                    measured[...,:9] += measured[...,9:]*ages[...,None]
                    if not np.allclose(measured, observations, rtol=0, atol=3e-7):
                        raise ValueError('encoder extrapolation differs from delivered measured state')
                    if np.any(records[indices,1]>times+1e-7):
                        raise ValueError('undelivered encoder in model history')
                    if split == 'validation':
                        labels = episode['material_labels']
                        valid = episode['input_point_valid'] > .5
                        supervised = episode['supervision_mask'] > .5
                        speed = np.linalg.norm(episode['truth_velocity'],axis=-1)
                        for name, label, threshold in (('cube',1,.05),('fan',2,.2)):
                            for horizon in (3,7):
                                validation_counts[f'{name}_{horizon}'] += int(((labels==label)&valid&supervised[:,horizon]&(speed[:,horizon]>threshold)).sum())
                manifests[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
                reports.append(dict(recording=path.parent.name, split=split, checked_camera_queries=visual['points'],
                                    checked_future_points=audit['independent_render']['metrics']['all_rendered_future_label_error_m']['n']))
    from .workbench_data import WorkbenchEpisode
    if any(count == 0 for count in validation_counts.values()):
        raise ValueError('clean validation lacks a required moving-geometry endpoint')
    train_family = specification['families']['train'][0]
    episode = WorkbenchEpisode.load(root/f'{train_family}_push_drop'/'episode.npz')
    batch = next(iter(DataLoader(WorkbenchWindows([episode]), batch_size=2)))
    torch.set_num_threads(2)
    torch.manual_seed(19)
    config = WorkbenchModelConfig(protocol=specification['protocol'], interaction_graph=True,
        robot_surface=True, aligned_history=True, aligned_sequence=True, contact_integration=True, time_aware_motion=True)
    model = CoupledWorkbenchDynamics(config)
    prediction = model(batch)
    from .workbench_learning import learning_loss
    loss = learning_loss(prediction, batch)
    if not torch.isfinite(loss):
        raise ValueError('nonfinite initial loss')
    loss.backward()
    gradients = {}
    for name, module in (('system', model.system), ('environment', model.environment), ('vision', model.vision),
                         ('temporal', model.temporal), ('interaction', model.interaction)):
        gradients[name] = sum(float(parameter.grad.abs().sum()) for parameter in module.parameters() if parameter.grad is not None)
        if gradients[name] <= 0 or not all(torch.isfinite(parameter.grad).all() for parameter in module.parameters() if parameter.grad is not None):
            raise ValueError('missing or nonfinite learning gradient')
    changed = {name: torch.full_like(value, 999) if name.startswith('target_') or name in ('loss_material','supervision_mask') else value for name, value in batch.items()}
    with torch.inference_mode():
        altered = model(changed)
        if not all(torch.equal(value, altered[name]) for name, value in prediction.items()):
            raise ValueError('offline labels influence forward')
        altered = model(dict(batch, actions=torch.cat((batch['actions'][:,:4], torch.ones_like(batch['actions'][:,4:])), dim=1)))
        if not torch.equal(prediction['points'][:,:4], altered['points'][:,:4]):
            raise ValueError('future candidate suffix influences earlier predictions')
    result = dict(passed=True, protocol=specification['protocol'], recordings=len(reports),
                  families={name:len(families) for name,families in specification['families'].items()},
                  checked_camera_queries=sum(report['checked_camera_queries'] for report in reports),
                  checked_future_points=sum(report['checked_future_points'] for report in reports),
                  old_and_clean_physics_bitwise_equal=True, runtime_labels_independent=True, action_prefix_causal=True,
                  gradients_l1=gradients, initial_loss=float(loss.detach()), initial_parameters=sum(parameter.numel() for parameter in model.parameters()),
                  validation_endpoint_point_counts=validation_counts,
                  manifest_sha256=manifests, split_sha256=hashlib.sha256((root/'split.json').read_bytes()).hexdigest(),
                  test_scope='test files used only for deterministic data integrity and physical replay audit; no model prediction or selection',
                  integrity_limitations='finite controlled box scenes; no uncertainty or safety guarantee', records=reports)
    write_json(output/'summary.json', result)
    print(json.dumps({name:value for name,value in result.items() if name not in ('records','manifest_sha256')},indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    args = parser.parse_args()
    preflight(args.data, args.output, args.original)
