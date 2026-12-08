"""Expand independent physical episodes and prepare bounded-memory training arrays."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from .markov_collection import collect_one
from .markov_experiment import freeze,prepare_record
from .markov_patches import observed_patches
from .markov_support import estimate_support
from .workbench_data import WorkbenchEpisode
from .workbench_learning import write_json


def checksum(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def precontact_targets(times,materials,contacts,period,horizon,horizon_valid,current_mask,supervision):
    finite=np.sort(np.asarray(contacts,dtype=float))
    first=float(finite[0]) if len(finite) else float('inf')
    future=np.asarray(times)[:,None]+np.arange(1,horizon+1)[None]*period
    before=future<first-1e-7
    falling=np.asarray(materials)==2
    mask=np.asarray(supervision).copy()
    mask*=~falling[:,None]|before[:,:,None]
    current=np.asarray(current_mask).copy()
    current*=~falling|(np.asarray(times)[:,None]<first-1e-7)
    remaining=np.asarray(horizon_valid).sum(-1)
    end=np.asarray(times)+remaining*period
    collision=(np.asarray(times)<first)&(first<=end+1e-7)
    return dict(supervision_mask=mask,target_current_mask=current,
        target_robot_collision=collision.astype(np.float32),
        target_before_robot_contact=(np.asarray(times)<first-1e-7).astype(np.float32))


def write_arrays(source_cache,raw_source,output):
    existing=output/'arrays'/source_cache.stem/'manifest.json'
    if existing.exists():
        report=json.loads(existing.read_text())
        if report['source_cache_sha256']!=checksum(source_cache) or report['raw_episode_sha256']!=checksum(raw_source/'episode.npz'):
            raise ValueError('resumed raw or derived source changed')
        for name,expected in report['channels'].items():
            if checksum(existing.parent/(name+'.npy'))!=expected:
                raise ValueError('resumed mapped array changed')
        return report
    with np.load(source_cache,allow_pickle=False) as archive:
        values={name:archive[name] for name in archive.files if name not in ('queries','query_age','neighborhoods')}
    episode=WorkbenchEpisode.load(raw_source/'episode.npz')
    if len(episode.times)!=len(values['actions']):
        raise ValueError('raw and cached recording lengths differ')
    contacts=episode.metadata['contact_times_s']
    objective=precontact_targets(episode.times,values['loss_material'],contacts,.05,values['actions'].shape[1],
        values['target_horizon_valid'],values['target_current_mask'],values['supervision_mask'])
    values.update(objective)
    values['support_plane']=np.stack([estimate_support(observation[:,:3],valid)
        for observation,valid in zip(values['observation'],values['point_valid'])])
    values['patch_labels']=np.stack([observed_patches(observation,valid)
        for observation,valid in zip(values['observation'],values['point_valid'])])
    destination=output/'arrays'/source_cache.stem
    destination.mkdir(parents=True,exist_ok=False)
    hashes={}
    for name,value in values.items():
        dtype=np.int64 if name in ('loss_material','patch_labels') else np.float32
        if not np.isfinite(value).all():
            raise ValueError(f'nonfinite prepared channel: {name}')
        path=destination/(name+'.npy')
        np.save(path,value.astype(dtype,copy=False),allow_pickle=False)
        hashes[name]=checksum(path)
    moving=(values['loss_material']==2)&(values['target_current_mask']>.5)&(values['observed']>.5)
    moving&=np.linalg.norm(values['target_current_velocity'],axis=-1)>.2
    report=dict(recording=source_cache.stem,channels=hashes,windows=len(episode.times),
        source_cache=str(source_cache.resolve()),source_cache_sha256=checksum(source_cache),
        raw_source=str(raw_source.resolve()),raw_episode_sha256=checksum(raw_source/'episode.npz'),
        robot_contact_recording=bool(contacts),precontact_moving_windows=int(moving.any(-1).sum()),
        collision_positive_windows=int(((objective['target_robot_collision']>.5)&moving.any(-1)).sum()),
        precontact_full_horizon_windows=int((moving&(values['supervision_mask'][:,-1]>.5)).any(-1).sum()))
    write_json(destination/'manifest.json',report)
    return report


def expand(output,old_root,train_count=32,validation_count=8):
    output.mkdir(parents=True,exist_ok=True)
    if not (output/'implementation').exists():
        freeze(output)
    old_cache=old_root/'expanded_cache'
    original=json.loads((old_cache/'split.json').read_text())
    families={name:list(value) for name,value in original['families'].items()}
    families['train']+=list(range(9700,9700+train_count))
    families['validation']+=list(range(9800,9800+validation_count))
    if any(set(families[name])&set(families[other]) for name,other in (('train','validation'),('train','test'),('validation','test'))):
        raise ValueError('expanded family split overlaps')
    specification=dict(original,families=families,storage='mapped-arrays-v1',
        objective='geometry until first falling-object robot contact; prior environment contacts retained',
        source_protocols=['panda-rgbd-lidar/async-camera-v6','panda-rgbd-lidar/async-camera-range-v7'],
        experiment_version='panda-precontact-expansion-v11',test_policy='reserved old test families remain unopened',
        expansion=dict(new_training_families=train_count,new_validation_families=validation_count,
            sensor_noise_and_latency_retained=True,minimum_camera_depth_m=.1))
    cache=output/'cache'
    cache.mkdir(exist_ok=True)
    if (cache/'split.json').exists() and json.loads((cache/'split.json').read_text())!=specification:
        raise ValueError('resume specification differs')
    write_json(cache/'split.json',specification)
    write_json(output/'plan.json',specification)
    raw=output/'recordings'
    raw.mkdir(exist_ok=True)
    derived=output/'derived'
    derived.mkdir(exist_ok=True)
    reports=[]
    previous=json.loads((old_cache/'complete.json').read_text())['recordings']
    for row in previous:
        name=row['recording']
        source=old_cache/(name+'.npz')
        if checksum(source)!=row['cache_sha256']:
            raise ValueError('previous audited cache changed')
        family=int(name.split('_')[0])
        raw_source=old_root/('highrate_dataset_v2' if family<9600 else 'extra_repaired' if family==9603 else 'extra_training')/name
        reports.append(write_arrays(source,raw_source,cache))
        write_json(output/'status.json',dict(stage='prepare_existing',prepared=len(reports),new_recordings=0))
    write_json(cache/'progress.json',dict(recordings=reports))
    tasks=[(split,seed) for split in ('train','validation')
           for seed in (range(9700,9700+train_count) if split=='train' else range(9800,9800+validation_count))]
    for index,(split,seed) in enumerate(tasks):
        if shutil.disk_usage(output).free<8*1024**3:
            raise RuntimeError('disk reserve reached; preserve data and stop before training')
        write_json(output/'status.json',dict(stage='collect',recording=seed,completed_new=index,total_new=len(tasks)))
        source=raw/f'{seed}_push_drop'
        if not (source/'manifest.json').exists():
            with (output/f'collect_{seed}.log').open('w') as log:
                subprocess.run([sys.executable,'-m','predictive_guard.markov_expansion','record',
                    '--output',str(raw),'--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT,check=True)
        provenance=json.loads((source/'manifest.json').read_text())['sha256']
        if any(checksum(source/name)!=expected for name,expected in provenance.items()):
            raise ValueError('new recording changed after audit')
        from .workbench_readiness import audit_recording
        readiness=audit_recording(source)
        write_json(source/'readiness.json',readiness)
        prepare_record((source,derived,True,True))
        reports.append(write_arrays(derived/(source.name+'.npz'),source,cache))
        write_json(cache/'progress.json',dict(recordings=reports))
        print(json.dumps(dict(stage='new_recording_prepared',seed=seed,split=split,completed_new=index+1,total_new=len(tasks))),flush=True)
    write_json(cache/'complete.json',dict(recordings=reports,test_predictions_used=False,
        source_families={name:len(value) for name,value in families.items()},objective=specification['objective']))
    write_json(output/'data_summary.json',dict(recordings=len(reports),windows=sum(row['windows'] for row in reports),
        new_recordings=len(tasks),precontact_moving_windows=sum(row['precontact_moving_windows'] for row in reports),
        precontact_full_horizon_windows=sum(row['precontact_full_horizon_windows'] for row in reports),
        collision_positive_windows=sum(row['collision_positive_windows'] for row in reports),
        robot_contact_recordings=sum(row['robot_contact_recording'] for row in reports),
        test_predictions_used=False))
    write_json(output/'status.json',dict(stage='data_ready',prepared=len(reports)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('record','expand'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--old-root',type=Path)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--train-count',type=int,default=32)
    parser.add_argument('--validation-count',type=int,default=8)
    args=parser.parse_args()
    if args.command=='record':
        collect_one((args.output,args.seed,'push_drop',.1))
    else:
        try:
            expand(args.output,args.old_root,args.train_count,args.validation_count)
        except BaseException as error:
            write_json(args.output/'failure.json',dict(type=type(error).__name__,message=str(error)))
            write_json(args.output/'status.json',dict(stage='failed',reason=str(error)))
            raise


if __name__=='__main__':
    main()
