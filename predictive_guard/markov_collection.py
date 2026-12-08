"""Independent high-rate RGB-D recordings with offline-only supervision."""

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

from .markov_experiment import freeze
from .workbench_data import HIGH_RATE_PROTOCOL
from .workbench_learning import write_json


def collect_one(arguments):
    root,seed,variant = arguments[:3]
    minimum_depth = arguments[3] if len(arguments)>3 else .05
    depth_first = arguments[4] if len(arguments)>4 else False
    moving_arm = arguments[5] if len(arguments)>5 else False
    motion_coverage = arguments[6] if len(arguments)>6 else False
    contact_diversity = arguments[7] if len(arguments)>7 else False
    fall_audit = arguments[8] if len(arguments)>8 else False
    from .workbench_simulation import WorkbenchConfig,collect_workbench
    from .workbench_training_audit import audit_recording
    from .workbench_interaction_audit import audit_support
    directory = root/f'{seed}_{variant}'
    started = perf_counter()
    config = WorkbenchConfig(seed=seed,variant=variant,varied=True,interaction_data=True,clean_supervision=True,
        camera_latency_s=.008,camera_period_s=.016,image_size=128,window_stride=1,branch_at_s=2.8,
        camera_min_depth_m=minimum_depth,depth_first=depth_first,moving_arm=moving_arm,motion_coverage=motion_coverage,
        contact_diversity=contact_diversity,fall_audit=fall_audit)
    if depth_first and directory.exists():
        raise FileExistsError(directory)
    episode = collect_workbench(config,directory)
    audit,_ = audit_recording(directory,render=True)
    write_json(directory/'supervision_audit.json',audit)
    if audit['independent_render']['counts']['material_disagreements']:
        raise ValueError('visual supervision mismatch')
    if any(audit['counts'][f'{name}_off_surface_above_1cm'] for name in ('cube','fan')):
        raise ValueError('invalid material surface')
    write_json(directory/'support_audit.json',audit_support(directory))
    hashes = {path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in directory.iterdir() if path.is_file()}
    write_json(directory/'manifest.json',dict(sha256=hashes))
    report = dict(recording=directory.name,windows=len(episode.times),seconds=perf_counter()-started,
        camera_age_min=float(episode.inputs['camera_age'].min()),camera_age_max=float(episode.inputs['camera_age'].max()),
        checked_camera_queries=audit['independent_render']['counts']['points'])
    print(json.dumps(report),flush=True)
    return report


def collect(output,workers):
    output.mkdir(parents=True,exist_ok=False)
    freeze(output)
    families = dict(train=list(range(9500,9512)),validation=list(range(9512,9516)),test=list(range(9516,9520)))
    write_json(output/'split.json',dict(protocol=HIGH_RATE_PROTOCOL,families=families,
        promotion_gate=dict(robot_link_p95_m=.02,moving_cube_p95_m=.04,observed_fan_p95_m=.08),
        test_policy='test families reserved; no recordings or predictions before checkpoint selection',
        acquisition='independent 62.5 Hz camera capture, 8 ms delivery, noisy depth/encoders/LiDAR; 20 Hz issued action chunk'))
    reports = []
    tasks = [(output,seed,variant) for split in ('train','validation') for seed in families[split]
             for variant in ('push_drop','push_no_drop')]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(collect_one,task) for task in tasks]
        for future in as_completed(futures):
            reports.append(future.result())
            write_json(output/'progress.json',dict(recordings=reports))
    write_json(output/'collection_complete.json',dict(episodes=len(reports),windows=sum(row['windows'] for row in reports),recordings=reports))
    (output.parent/'preflight_highrate').mkdir()
    write_json(output.parent/'preflight_highrate'/'summary.json',dict(passed=True,recordings=len(reports),
        split_sha256=hashlib.sha256((output/'split.json').read_bytes()).hexdigest(),
        scope='all independent visual/velocity and sensor support audits passed; no equal-physics claim versus v5',
        test_predictions_used=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--depth-first-seed', type=int, help='record a single depth-first push/drop episode')
    parser.add_argument('--moving-arm', action='store_true', help='execute varying 3D commands during the fall')
    parser.add_argument('--motion-coverage', action='store_true', help='vary arm trajectories and cover full fall horizons')
    parser.add_argument('--contact-diversity', action='store_true', help='vary drop velocity, spin, friction and contact geometry')
    parser.add_argument('--fall-audit', action='store_true', help='record a new falling-motion audit family')
    args = parser.parse_args()
    if args.moving_arm and args.depth_first_seed is None:
        parser.error('--moving-arm requires --depth-first-seed')
    if args.motion_coverage and not args.moving_arm:
        parser.error('--motion-coverage requires --moving-arm')
    if args.contact_diversity and not args.motion_coverage:
        parser.error('--contact-diversity requires --motion-coverage')
    if args.fall_audit and not args.contact_diversity:
        parser.error('--fall-audit requires --contact-diversity')
    if args.depth_first_seed is None:
        collect(args.output,args.workers)
    else:
        collect_one((args.output, args.depth_first_seed, 'push_drop', .1, True, args.moving_arm, args.motion_coverage,
                     args.contact_diversity, args.fall_audit))
