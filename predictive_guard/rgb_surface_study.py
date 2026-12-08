"""Train RGB appearance on audited projected pixels and replay RGB-D registration."""

import argparse
from itertools import chain
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .markov_contact_evaluation import evaluate_family, metrics
from .markov_compliance_study import summarize_cases
from .markov_experiment import freeze
from .markov_expansion import checksum
from .markov_models import CoupledMarkovDynamics, MarkovConfig
from .recurrent_contact_study import verify_supervision
from .rgb_surface import RGBSurfaceModel
from .rgb_temporal_study import ARCHIVES, TEST, VALIDATION
from .rigid_contact import ContactProfile, contact_impulses
from .workbench_learning import write_json


def labelled_patches(source, family):
    directory = source / f'{family}_push_drop'
    audit = verify_supervision(source, [family])[directory.name]
    manifest = json.loads((directory / 'manifest.json').read_text())['sha256']
    for name in ('sensors.npz', 'offline_truth.npz'):
        if checksum(directory / name) != manifest[name]:
            raise ValueError(f'{directory}: {name} differs from the audited source')
    with np.load(directory / 'offline_truth.npz', allow_pickle=False) as truth:
        references = truth['query_references']
    with np.load(directory / 'sensors.npz', allow_pickle=False) as sensors:
        images, times = sensors['rgb'], sensors['camera_times']
    with np.load(directory / 'episode.npz', allow_pickle=False) as episode:
        material = episode['material_labels']
        keep = (references[..., 0] >= 0) & (episode['input_point_valid'] > .5) & (material >= 0)
        decision = np.broadcast_to(episode['times'][:, None], keep.shape)[keep]
        age = episode['input_query_age'][keep]
    view, frame, row, col = references[keep].T
    if (np.any(view >= images.shape[1]) or np.any(frame < 0) or np.any(frame >= len(images))
            or np.any(row < 0) or np.any(row >= images.shape[2]) or np.any(col < 0) or np.any(col >= images.shape[3])):
        raise ValueError(f'{directory}: invalid camera reference')
    if np.any(times[frame, 1] > decision + 1e-7) or not np.allclose(decision - times[frame, 0], age, atol=1e-6):
        raise ValueError(f'{directory}: camera reference has inconsistent delivery or age')
    target = material[keep] == 2
    unique, first, inverse = np.unique(references[keep], axis=0, return_index=True, return_inverse=True)
    if np.any(target != target[first][inverse]):
        raise ValueError(f'{directory}: duplicate pixel has inconsistent supervision')
    view, frame, row, col = unique.T
    target = target[first]
    offsets = np.arange(-2, 3)
    rows = (row[:, None, None] + offsets[None, :, None]).clip(0, images.shape[2] - 1)
    cols = (col[:, None, None] + offsets[None, None, :]).clip(0, images.shape[3] - 1)
    patches = images[frame[:, None, None], view[:, None, None], rows, cols].transpose(0, 3, 1, 2).copy()
    return torch.from_numpy(patches), torch.from_numpy(target), dict(audit, pixels=len(target), positives=int(target.sum()))


@torch.inference_mode()
def probabilities(model, pixels):
    return torch.cat([model(batch)[:, 0, 0].sigmoid() for batch in pixels.split(8192)])


def classification(scores, labels, threshold):
    found = scores >= threshold
    matches = (found & labels).sum().item()
    precision = matches / max(1, found.sum().item())
    recall = matches / max(1, labels.sum().item())
    return dict(precision=precision, recall=recall, f1=2 * precision * recall / max(1e-8, precision + recall),
                pixels=len(labels), positives=int(labels.sum()))


def fit(data, families, output, epochs):
    train, validate, test = (tuple(torch.cat(parts) for parts in zip(*(data[family] for family in group), strict=True))
                             for group in families)
    torch.manual_seed(45)
    model = RGBSurfaceModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    pixels, labels = train
    positive = labels.nonzero(as_tuple=True)[0]
    negative = (~labels).nonzero(as_tuple=True)[0]
    if not len(positive) or not len(negative):
        raise ValueError('both appearance classes required')
    history = []
    best = -1.
    started = perf_counter()
    for epoch in range(epochs):
        model.train()
        indices = torch.cat((positive, negative[torch.randperm(len(negative))[:min(len(negative), 3 * len(positive))]]))
        for batch in indices[torch.randperm(len(indices))].split(1024):
            logits = model(pixels[batch])[:, 0, 0]
            loss = F.binary_cross_entropy_with_logits(logits, labels[batch].float())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        estimated = probabilities(model, validate[0])
        threshold, score = max(((threshold, classification(estimated, validate[1], threshold))
                                for threshold in (.5, .6, .7, .8, .9, .95)), key=lambda item: item[1]['f1'])
        row = dict(epoch=epoch + 1, validation=score, threshold=threshold, elapsed_s=perf_counter() - started)
        history.append(row)
        if score['f1'] > best:
            best = score['f1']
            torch.save(dict(state_dict=model.state_dict(), threshold=threshold, epoch=epoch + 1,
                            protocol='panda-rgb-surface-v45'), output / 'rgb_surface.pt')
        print(row, flush=True)
        write_json(output / 'training.json', history)
    checkpoint = torch.load(output / 'rgb_surface.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    report = classification(probabilities(model, test[0]), test[1], checkpoint['threshold'])
    write_json(output / 'pixel_test.json', dict(report, epoch=checkpoint['epoch'], threshold=checkpoint['threshold'],
                                               trained_pixels=len(labels), trained_positives=len(positive)))
    return model, checkpoint['threshold']


def replay(results, output, checkpoint, appearance, recover=False, short_pair=False):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = CoupledMarkovDynamics(MarkovConfig(**saved['config'])).eval()
    model.load_state_dict(saved['state_dict'])
    profile = ContactProfile(friction=.2, inertia_radius_m=.025, contact_patch_m=.008,
                             normal_compliance=.3, collision_geometry='measured')
    comparisons = {'v37': None, 'rgb': appearance}
    cohorts = ((results / 'panda_contact_manifold_20261206_v34', 'study_pinned/holdout', VALIDATION),
               (results / 'panda_event_response_20261206_v39', 'study/holdout', TEST))
    summary = {}
    for root, study, families in cohorts:
        combined = {name: [] for name in comparisons}
        for family in families:
            records, timings = {}, {}
            for name in comparisons if family % 2 else reversed(comparisons):
                values, timings[name] = evaluate_family(
                    model, root / study / str(family) / 'cache', root / 'recordings' / f'{family}_push_drop', family,
                    {name: profile}, anchor_weight=1., recover_points=True, fixed_collision_geometry=True,
                    recent_history=True, bridge_impact=True, trace_events=True, appearance=comparisons[name],
                    recover_appearance=recover, short_pair=short_pair)
                records[name] = values[name]
                combined[name].extend(records[name])
            failures = summarize_cases(records['v37'], records['rgb'])
            write_json(output / f'{family}.json', dict(records=records, timings=timings, failures=failures))
            print(f'paired replay {family}', flush=True)
        summary[root.name] = {name: metrics(records) for name, records in combined.items()}
        write_json(output / 'rollout_test.json', summary)


def run(args):
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    freeze(args.output)
    if args.appearance_checkpoint is not None:
        checkpoint = torch.load(args.appearance_checkpoint, weights_only=True, map_location='cpu')
        if checkpoint['protocol'] != 'panda-rgb-surface-v45':
            raise ValueError('unsupported appearance checkpoint')
        model = RGBSurfaceModel().eval()
        model.load_state_dict(checkpoint['state_dict'])
        write_json(args.output / 'protocol.json', dict(protocol='panda-rgb-registration-v46',
                   appearance_sha256=checksum(args.appearance_checkpoint), checkpoint_sha256=checksum(args.checkpoint),
                   threshold=checkpoint['threshold'], validation=VALIDATION, test=TEST,
                   recover=args.recover, short_pair=args.short_pair))
        replay(args.results, args.output, args.checkpoint, (model, checkpoint['threshold']),
               recover=args.recover, short_pair=args.short_pair)
        return
    names = list(chain.from_iterable(ARCHIVES.values()))
    if len(set(names)) != len(names):
        raise ValueError('recording families must be unique')
    train = [family for family in names if family not in VALIDATION + TEST]
    write_json(args.output / 'protocol.json', dict(protocol='panda-rgb-surface-v45', train=train,
               validation=VALIDATION, test=TEST, epochs=args.epochs, checkpoint_sha256=checksum(args.checkpoint)))
    data, audits = {}, {}
    for archive, families in ARCHIVES.items():
        for family in families:
            patches, labels, audits[family] = labelled_patches(args.results / archive / 'recordings', family)
            data[family] = (patches, labels)
    write_json(args.output / 'audit.json', audits)
    appearance = fit(data, (train, VALIDATION, TEST), args.output, args.epochs)
    replay(args.results, args.output, args.checkpoint, appearance, recover=args.recover, short_pair=args.short_pair)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--appearance-checkpoint', type=Path, help='replay with an already trained RGB surface model')
    parser.add_argument('--recover', action='store_true', help='use RGB only to recover unmatched queries')
    parser.add_argument('--short-pair', action='store_true', help='allow checked two-frame recovery')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error('epochs and threads must be positive')
    if args.short_pair and not args.recover:
        parser.error('--short-pair requires --recover')
    run(args)
