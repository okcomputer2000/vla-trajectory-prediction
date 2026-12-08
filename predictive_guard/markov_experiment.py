"""Prepare sensor posteriors, train two Markov models and validate by family."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .markov_models import CoupledMarkovDynamics, MarkovConfig,initialize_compatible,patch_mean
from .markov_observation import ObservationConfig, estimate_state
from .workbench_data import WorkbenchEpisode, require_clean_training_protocol
from .workbench_learning import learning_loss, validation_loss, write_json


def prepare_record(arguments):
    source, output, rich_observation, fast_observation = arguments
    episode = WorkbenchEpisode.load(source/'episode.npz')
    manifest = json.loads((source/'manifest.json').read_text())['sha256']
    if manifest['episode.npz']!=hashlib.sha256((source/'episode.npz').read_bytes()).hexdigest():
        raise ValueError('source recording changed after audit')
    require_clean_training_protocol(episode.metadata['protocol'])
    target = output/(source.name+'.npz')
    if target.exists():
        with np.load(target,allow_pickle=False) as archive:
            expected_dimension = 155 if rich_observation else 43
            if archive['observation'].shape!=(len(episode.times),len(episode.inputs['queries'][0]),expected_dimension):
                raise ValueError('resumed sensor schema differs')
            for name,value in dict(actions=episode.actions,target_points=episode.truth_points,joint_state=episode.inputs['joint_state']).items():
                if not np.array_equal(archive[name],value):
                    raise ValueError('resumed source channels differ')
        return dict(recording=source.name,source_sha256=hashlib.sha256((source/'episode.npz').read_bytes()).hexdigest(),
                    cache_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),windows=len(episode.times),
                    resumed=True,source_channels_rechecked=True)
    observations = []
    raw = None
    if episode.metadata['config'].get('camera_period_s') is not None and fast_observation:
        with np.load(source/'sensors.npz',allow_pickle=False) as archive:
            raw = {name:archive[name] for name in ('rgb','depth','camera_times','camera_pose') if name in archive.files}
    started = perf_counter()
    for index in range(len(episode.times)):
        config = ObservationConfig(spatial_radius_m=.8,balanced_views=True,patch_features=True) if rich_observation else ObservationConfig()
        inputs = {name:value[index] for name,value in episode.inputs.items()}
        if fast_observation:
            from .markov_fast_observation import fast_state,delivered_camera_history
            if raw is not None:
                inputs = delivered_camera_history(inputs,raw,episode.times[index])
            observations.append(fast_state(inputs))
        else:
            observations.append(estimate_state(inputs,config))
    observed = episode.times[:, None]-episode.inputs['query_age'] > episode.metadata['scene_offline']['release_at_s']+.08
    values = dict(observation=np.array(observations), actions=episode.actions,
        past_actions=episode.inputs['past_actions'],
        joint_state=episode.inputs['joint_state'], point_valid=episode.inputs['point_valid'],
        queries=episode.inputs['queries'],query_age=episode.inputs['query_age'],neighborhoods=episode.inputs['neighborhoods'],
        target_joint=episode.truth_joint,target_points=episode.truth_points,target_velocity=episode.truth_velocity,
        target_current_points=episode.current_points,target_current_velocity=episode.current_velocity,
        target_current_mask=episode.current_mask,target_endpoint_velocity=episode.endpoint_velocity,
        target_horizon_valid=episode.horizon_valid,supervision_mask=episode.supervision_mask,
        loss_material=episode.material_labels, observed=observed.astype(float))
    if target.exists():
        raise ValueError('retain prior derived sensor state')
    np.savez_compressed(target, **values)
    report = dict(recording=source.name, source_sha256=hashlib.sha256((source/'episode.npz').read_bytes()).hexdigest(),
                  cache_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),windows=len(episode.times),seconds=perf_counter()-started)
    print(json.dumps(report),flush=True)
    return report


def freeze(output):
    destination = output/'implementation'
    destination.mkdir()
    hashes = {}
    for path in Path(__file__).parent.glob('*.py'):
        shutil.copyfile(path, destination/path.name)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (Path(__file__).parent/'assets').glob('*.json'):
        target = destination/'assets'/path.name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(path,target)
        hashes['assets/'+path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(destination/'manifest.json',hashes)
    from importlib.metadata import PackageNotFoundError, version
    versions = {}
    for name in ('torch', 'numpy', 'scipy', 'mujoco', 'robosuite', 'Pillow'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    write_json(destination/'versions.json', versions)


def prepare(source, output, workers, rich_observation=False, resume=False,fast_observation=False):
    if not resume:
        output.mkdir(parents=True,exist_ok=False)
        freeze(output)
    elif not (output/'progress.json').exists():
        raise ValueError('resume requires an audited partial preparation')
    original = json.loads((source/'split.json').read_text())
    highrate = original['protocol'].endswith('async-camera-v6')
    inspection_path = source.parent/('preflight_highrate_detailed' if highrate else 'preflight')/'summary.json'
    if highrate and not inspection_path.exists():
        from .markov_preflight import audit_dataset
        audit_dataset(source,inspection_path.parent)
    inspection = json.loads(inspection_path.read_text())
    if not inspection['passed']:
        raise ValueError('clean sensor audit required')
    if inspection['split_sha256'] != hashlib.sha256((source/'split.json').read_bytes()).hexdigest():
        raise ValueError('split changed')
    write_json(output/'split.json',dict(original, derived_protocol=MarkovConfig().protocol,source=str(source),
        rich_observation=rich_observation,fast_observation=fast_observation,runtime='observation derived exclusively from delivered RGB-D, calibrated geometry and encoders; labels separate'))
    tasks = [(path.parent,output,rich_observation,fast_observation) for split in ('train','validation') for family in original['families'][split]
             for path in sorted(source.glob(f'{family}_*/episode.npz'))]
    reports = []
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(prepare_record,task) for task in tasks]
        for future in as_completed(futures):
            reports.append(future.result())
            write_json(output/'progress.json',dict(recordings=reports))
    write_json(output/'complete.json',dict(recordings=reports,test_predictions_used=False,test_cache_prepared=False))


class CachedWindows(Dataset):
    def __init__(self, root, families):
        self.records = []
        self.indices = []
        complete = json.loads((root/'complete.json').read_text())
        if (root/'arrays').exists():
            available={row['recording']:row for row in complete['recordings']}
            for family in families:
                matches=sorted(name for name in available if name.startswith(str(family)+'_'))
                if not matches:
                    raise ValueError(f'missing mapped family {family}')
                for name in matches:
                    directory=root/'arrays'/name
                    record=available[name]
                    values={}
                    for channel,expected_hash in record['channels'].items():
                        path=directory/(channel+'.npy')
                        with path.open('rb') as stream:
                            actual=hashlib.file_digest(stream,'sha256').hexdigest()
                        if actual!=expected_hash:
                            raise ValueError('mapped training channel changed after preparation')
                        values[channel]=np.load(path,mmap_mode='r',allow_pickle=False)
                    self.records.append((directory,values))
                    self.indices.extend((len(self.records)-1,index) for index in range(record['windows']))
            return
        expected = {row['recording']:row['cache_sha256'] for row in complete['recordings']}
        for family in families:
            for path in sorted(root.glob(f'{family}_*.npz')):
                if hashlib.sha256(path.read_bytes()).hexdigest()!=expected[path.stem]:
                    raise ValueError('derived sensor state changed after preparation')
                with np.load(path,allow_pickle=False) as archive:
                    values = {name:archive[name] for name in archive.files if name not in ('neighborhoods','queries','query_age')}
                from .markov_support import estimate_support
                values['support_plane']=np.stack([estimate_support(observation[:,:3],valid)
                    for observation,valid in zip(values['observation'],values['point_valid'])])
                from .markov_patches import observed_patches
                values['patch_labels']=np.stack([observed_patches(observation,valid)
                    for observation,valid in zip(values['observation'],values['point_valid'])])
                record = len(self.records)
                self.records.append((path,values))
                self.indices.extend((record,index) for index in range(len(values['actions'])))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        record, window = self.indices[index]
        return {name:torch.tensor(value[window],dtype=torch.long if name=='loss_material' else torch.float32)
                for name,value in self.records[record][1].items()}


def loss(prediction, batch,kinematics=None):
    base = learning_loss(prediction,batch)
    if kinematics is not None:
        target_links,_=kinematics(batch['target_joint'][...,:9])
        link_error=(prediction['links']-target_links).square().sum(-1).amax(-1)
        horizon=batch['target_horizon_valid']
        weights=torch.linspace(1.,2.,horizon.shape[1],device=horizon.device)[None]
        base=base+10*(link_error*horizon*weights).sum()/(horizon*weights).sum().clamp(min=1)
    moving = (batch['target_current_velocity'].norm(dim=-1)>.2).float()
    valid = batch['target_current_mask']*batch['point_valid']*moving
    error = (prediction['initial_points']-batch['target_current_points']).square().sum(-1)
    velocity_error = (prediction['initial_velocity']-batch['target_current_velocity']).square().sum(-1)
    base = base+4*((error+.03*velocity_error)*valid).sum()/valid.sum().clamp(min=1)
    previous = torch.cat((batch['target_current_velocity'][:,None],batch['target_endpoint_velocity'][:,:-1]),dim=1)
    endpoint=batch['target_endpoint_velocity']
    if 'rigid_patch_labels' in prediction:
        labels=prediction['rigid_patch_labels']
        known=batch['point_valid']*batch['target_current_mask']
        previous=torch.stack([patch_mean(value,labels,known) for value in previous.unbind(1)],dim=1)
        endpoint=torch.stack([patch_mean(value,labels,known) for value in endpoint.unbind(1)],dim=1)
    change = (endpoint-previous)/.05
    static = (previous.norm(dim=-1)<.1)&(endpoint.norm(dim=-1)<.1)
    free = ((change-change.new_tensor([0,0,-9.81])).norm(dim=-1)<3.)&~static
    mode = torch.where(static,0,torch.where(free,1,2))
    selected = batch['supervision_mask']*batch['point_valid'][:,None]*batch['target_current_mask'][:,None]
    classification = torch.nn.functional.cross_entropy(prediction['modes'].flatten(0,2), mode.flatten(),reduction='none').reshape_as(mode)
    for transition_mode in (0,1,2):
        chosen = selected*(mode==transition_mode)
        base = base+.02*(classification*chosen).sum()/chosen.sum().clamp(min=1)
    return base


def train(root, output, epochs=100, seed=23, device='cuda',posterior_checkpoint=None,warm_start=None,support_context=False,rest_transition=False,rigid_patches=False,contact_geometry=False,resume_checkpoint=None,threads=2,geometric_message=False,history_half_life=0.,residual_state=False):
    if contact_geometry and not (support_context and rigid_patches):
        raise ValueError('contact geometry requires observed support and local patches')
    if resume_checkpoint is not None and (warm_start is not None or posterior_checkpoint is not None):
        raise ValueError('exact resume cannot also warm-start or replace posterior')
    output.mkdir(parents=True,exist_ok=False)
    freeze(output)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)
    spec = json.loads((root/'split.json').read_text())
    training = CachedWindows(root,spec['families']['train'])
    validation = CachedWindows(root,spec['families']['validation'])
    weights = []
    for record,index in training.indices:
        batch = training.records[record][1]
        moving = np.linalg.norm(batch['target_velocity'][index],axis=-1)>.2
        eligible = moving*(batch['loss_material'][index]==2)[None]*(batch['supervision_mask'][index]>.5)
        weights.append(12. if eligible.any() else 1.)
    loader = DataLoader(training,batch_size=16,sampler=WeightedRandomSampler(weights,len(weights),replacement=True))
    val_loader = DataLoader(validation,batch_size=16)
    rich = spec.get('rich_observation',False)
    history_mode = 'recent-delivered' if spec['protocol'].endswith('async-camera-v6') else 'observation-history'
    model = CoupledMarkovDynamics(MarkovConfig(posterior_context=rich,observation_features=155 if rich else 43,
        camera_history=history_mode,controller_memory=history_mode=='recent-delivered',
        support_context=support_context,rest_transition=rest_transition,rigid_patches=rigid_patches,
        contact_geometry=contact_geometry,
        geometric_message=geometric_message,
        history_half_life_s=history_half_life,residual_state=residual_state,
        protocol='panda-rgbd-lidar/markov-residual-history-v12' if (history_half_life or residual_state) else ('panda-rgbd-lidar/markov-geometric-message-v11' if geometric_message else ('panda-rgbd-lidar/markov-contact-geometry-v10' if contact_geometry else (
            'panda-rgbd-lidar/markov-rigid-v9' if rigid_patches else (
            'panda-rgbd-lidar/markov-contact-v8' if support_context or rest_transition else 'panda-rgbd-lidar/markov-v6')))))).to(device)
    epoch_offset = 0
    if warm_start is not None:
        saved = torch.load(warm_start,map_location=device,weights_only=True)
        previous_config=asdict(MarkovConfig(**saved['config']))
        next_config=asdict(model.config)
        for name in ('support_context','rest_transition','rigid_patches','contact_geometry','geometric_message','history_half_life_s','residual_state'):
            previous_config.pop(name)
            next_config.pop(name)
        if {previous_config['protocol'],next_config['protocol']}<=set(('panda-rgbd-lidar/markov-v6','panda-rgbd-lidar/markov-contact-v8','panda-rgbd-lidar/markov-rigid-v9','panda-rgbd-lidar/markov-contact-geometry-v10','panda-rgbd-lidar/markov-geometric-message-v11','panda-rgbd-lidar/markov-residual-history-v12')):
            previous_config.pop('protocol')
            next_config.pop('protocol')
        if previous_config!=next_config:
            raise ValueError('warm-start Markov configuration differs')
        if not set(saved['training_families']).issubset(spec['families']['train']):
            raise ValueError('warm-start sources overlap held-out families')
        initialize_compatible(model,saved['state_dict'])
        epoch_offset = saved.get('curriculum_epoch',saved['epoch'])
    if posterior_checkpoint is not None:
        saved = torch.load(posterior_checkpoint,map_location=device,weights_only=True)
        if set(saved['training_families'])!=set(spec['families']['train']):
            raise ValueError('posterior training sources differ')
        initialize_compatible(model,{'environment.posterior.'+name:value for name,value in saved['posterior_state_dict'].items()})
    probe = next(iter(DataLoader(training,batch_size=2)))
    probe = {name:value.to(device) for name,value in probe.items()}
    with torch.inference_mode():
        original = model(probe)
        altered = model({name:torch.full_like(value,999) if name.startswith('target_') or name in ('loss_material','supervision_mask','observed')
                         else value for name,value in probe.items()})
        if not all(torch.equal(value,altered[name]) for name,value in original.items()):
            raise ValueError('offline labels influence model prediction')
    probe_loss = loss(model(probe),probe,model.kinematics if contact_geometry else None)
    probe_loss.backward()
    for module in (model.system,model.environment):
        gradients = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
        if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
            raise ValueError('invalid model training gradients')
        if sum(float(gradient.abs().sum()) for gradient in gradients)<=0:
            raise ValueError('missing model gradient')
    model.zero_grad(set_to_none=True)
    write_json(output/'pretraining_gate.json',dict(passed=True,label_isolation=True,finite_gradients=True,
               parameters=sum(parameter.numel() for parameter in model.parameters())))
    write_json(output/'configuration.json',dict(config=asdict(model.config),seed=seed,epochs=epochs,patience=20,
        model_selection='robot/cube 0.2/0.4 s plus all available precontact falling horizons P95; report absent horizons explicitly; no test use' if spec.get('objective','').startswith('geometry until first') else (
            'worst normalized robot/cube/fan and fixed observed-fall cohort P95 at 0.2/0.4 s; no test use' if contact_geometry else 'unchanged worst normalized robot/cube/fan P95 at 0.2/0.4 s; no test use'),
        parameters=sum(parameter.numel() for parameter in model.parameters()),source=str(root),
        data_split_sha256=hashlib.sha256((root/'split.json').read_bytes()).hexdigest(),
        data_complete_sha256=hashlib.sha256((root/'complete.json').read_bytes()).hexdigest(),
        observation_definition='sensor posterior correction, then coupled Markov transition; no historical sensor lookup during rollout'))
    write_json(output/'training_protocol.json',dict(
        teacher_initial_state='training-only current position/velocity supervision, fully enabled through epoch 5 and faded out by epoch 25; validation always sensor-only',
        minimum_epochs=30,patience=20,maximum_epochs=epochs,
        posterior_checkpoint=None if posterior_checkpoint is None else str(posterior_checkpoint),
        warm_start=None if warm_start is None else str(warm_start),curriculum_epoch_offset=epoch_offset,
        optimizer_reset=warm_start is not None,
        test_predictions_used=False))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0003 if warm_start is not None else .0007,weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.00004)
    best, best_epoch, history = (float('inf'),float('inf')),0,[]
    first_epoch=1
    if resume_checkpoint is not None:
        saved=torch.load(resume_checkpoint,map_location=device,weights_only=True)
        if MarkovConfig(**saved['config'])!=model.config:
            raise ValueError('resume architecture must match exactly')
        if set(saved['training_families'])!=set(spec['families']['train']) or set(saved['validation_families'])!=set(spec['families']['validation']):
            raise ValueError('resume families differ')
        if saved['scheduler_state_dict']['T_max']!=epochs:
            raise ValueError('resume must preserve original scheduler horizon')
        model.load_state_dict(saved['state_dict'])
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        scheduler.load_state_dict(saved['scheduler_state_dict'])
        first_epoch=saved['epoch']+1
        epoch_offset=saved['curriculum_epoch']-saved['epoch']
        history=json.loads((resume_checkpoint.parent/'curve.json').read_text())
        history=[item for item in history if item['epoch']<=saved['epoch']]
        selected=min(history,key=lambda item:(item['score'],item['validation']))
        best=(selected['score'],selected['validation'])
        best_epoch=selected['epoch']
        shutil.copyfile(resume_checkpoint.parent/'best.pt',output/'best.pt')
        torch.set_rng_state(saved['torch_rng_state'].cpu())
        if str(device).startswith('cuda'):
            torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng_state']])
        write_json(output/'resume.json',dict(checkpoint=str(resume_checkpoint),epoch=saved['epoch'],
            optimizer_and_scheduler_restored=True,rng_restored=True,epochs=epochs,source=str(resume_checkpoint.parent/'implementation'),
            code_scope='new frozen source retained; compare source manifest before claiming bitwise reproduction'))
    for epoch in range(first_epoch,epochs+1):
        curriculum_epoch = epoch+epoch_offset
        started = perf_counter()
        model.train()
        losses = []
        for batch in loader:
            batch = {name:value.to(device) for name,value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            if spec['protocol'].endswith('async-camera-v6') and curriculum_epoch<=25:
                probability = min(1.,max(0.,1-(curriculum_epoch-5)/20))
                posterior = model.posterior(batch)
                initial_points,initial_velocity = posterior['position'],posterior['velocity']
                known = batch['target_current_mask']*batch['point_valid']
                draws=torch.rand_like(known)
                if rigid_patches:
                    draws=draws.gather(1,batch['patch_labels'].long().clamp(min=0))
                use_teacher = (draws<probability)&(known>.5)
                posterior['position'] = torch.where(use_teacher[...,None],batch['target_current_points'],posterior['position'])
                posterior['velocity'] = torch.where(use_teacher[...,None],batch['target_current_velocity'],posterior['velocity'])
                teacher_prediction = model.rollout(batch,**posterior)
                value = loss(teacher_prediction,batch,model.kinematics if contact_geometry else None)
                current = (initial_points-batch['target_current_points']).square().sum(-1)
                current += .03*(initial_velocity-batch['target_current_velocity']).square().sum(-1)
                value = value+10*(current*known).sum()/known.sum().clamp(min=1)
            else:
                prediction = model(batch)
                initial_points,initial_velocity = prediction['initial_points'],prediction['initial_velocity']
                value = loss(prediction,batch,model.kinematics if contact_geometry else None)
            if curriculum_epoch<=10:
                known = batch['target_current_mask']*batch['point_valid']
                warm = (initial_points-batch['target_current_points']).square().sum(-1)
                warm += .03*(initial_velocity-batch['target_current_velocity']).square().sum(-1)
                value = value+10*(warm*known).sum()/known.sum().clamp(min=1)
            if not torch.isfinite(value):
                raise ValueError('nonfinite optimization loss')
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(value.detach()))
        scheduler.step()
        validation_value,score,metrics = validation_loss(model,val_loader,device,details=True,observed_cohort=contact_geometry,
            precontact_objective=spec.get('objective','').startswith('geometry until first'))
        item = dict(epoch=epoch,curriculum_epoch=curriculum_epoch,train=float(np.mean(losses)),validation=validation_value,score=score,
                    metrics=metrics,seconds=perf_counter()-started)
        history.append(item)
        if (score,validation_value)<best:
            best,best_epoch = (score,validation_value),epoch
            torch.save(dict(config=asdict(model.config),state_dict=model.state_dict(),epoch=epoch,curriculum_epoch=curriculum_epoch,seed=seed,
                            training_families=spec['families']['train'],validation_families=spec['families']['validation']),output/'best.pt')
        torch.save(dict(config=asdict(model.config),state_dict=model.state_dict(),epoch=epoch,curriculum_epoch=curriculum_epoch,seed=seed,
                        training_families=spec['families']['train'],validation_families=spec['families']['validation'],
                        optimizer_state_dict=optimizer.state_dict(),scheduler_state_dict=scheduler.state_dict(),
                        torch_rng_state=torch.get_rng_state(),cuda_rng_state=torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else []),output/'last.pt')
        write_json(output/'curve.json',history)
        print(json.dumps(item),flush=True)
        if epoch-best_epoch>=20 and curriculum_epoch>=30:
            break
    write_json(output/'selection.json',dict(epoch=best_epoch,score=best[0],epochs_run=len(history),test_predictions_used=False))


def geometry_gate(metrics, precontact_objective=False):
    """Keep unavailable post-contact horizons distinct from prediction errors."""
    failures=[f'{category}_{horizon}' for category,limit in (('robot',.02),('cube',.04))
              for horizon in (4,8)
              if metrics.get(f'{category}_{horizon}') is None or metrics[f'{category}_{horizon}']['p95_m']>limit]
    if not precontact_objective:
        failures += [f'fan_{horizon}' for horizon in (4,8)
                     if metrics.get(f'fan_{horizon}') is None or metrics[f'fan_{horizon}']['p95_m']>.08]
        return dict(passed=not failures,failures=failures,unavailable_precontact_horizons=[])
    available=[horizon for horizon in range(1,9) if metrics.get(f'observed_fall_{horizon}') is not None]
    failures += [f'observed_fall_{horizon}' for horizon in available
                 if metrics[f'observed_fall_{horizon}']['p95_m']>.08]
    if not available:
        failures.append('no_observed_precontact_falling_surfaces')
    return dict(passed=not failures,failures=failures,
                unavailable_precontact_horizons=[horizon for horizon in range(1,9) if horizon not in available])


@torch.inference_mode()
def evaluate(root, checkpoint, output, device='cuda'):
    if output.exists():
        raise ValueError('retain previous validation')
    torch.set_num_threads(2)
    spec = json.loads((root/'split.json').read_text())
    saved = torch.load(checkpoint,map_location=device,weights_only=True)
    if set(saved['training_families']) & set(spec['families']['validation']):
        raise ValueError('held-out family overlap')
    model = CoupledMarkovDynamics(MarkovConfig(**saved['config'])).to(device).eval()
    model.load_state_dict(saved['state_dict'])
    dataset = CachedWindows(root,spec['families']['validation'])
    storage = {}
    set_errors = {}
    speed_errors = {}
    for record,(path,values) in enumerate(dataset.records):
        family = int(path.stem.split('_')[0])
        samples = [{name:torch.tensor(value[index:index+4],dtype=torch.long if name=='loss_material' else torch.float32).to(device)
                    for name,value in values.items()} for index in range(0,len(values['actions']),4)]
        for batch in samples:
            prediction = model(batch)
            error = (prediction['points']-batch['target_points']).norm(dim=-1)
            links,_ = model.kinematics(batch['target_joint'][...,:9])
            robot = (prediction['links']-links).norm(dim=-1).amax(-1)
            valid = batch['point_valid'][:,None]*batch['supervision_mask']>.5
            observed = batch['observed']>.5
            for category,label,threshold in (('cube',1,.05),('fan',2,.2),('observed_fall',2,.2)):
                selected = valid & (batch['loss_material']==label)[:,None]
                if category=='observed_fall':
                    selected &= (batch['target_current_velocity'].norm(dim=-1)>.2)[:,None]
                    selected &= (batch['target_current_mask']>.5)[:,None]
                else:
                    selected &= batch['target_velocity'].norm(dim=-1)>threshold
                if category in ('fan','observed_fall'):
                    selected &= observed[:,None]
                for horizon in range(model.config.horizon):
                    mask = selected[:,horizon]
                    group = storage.setdefault(f'{category}_{horizon+1}',dict(values=[],families=set(),windows=0))
                    group['values'].extend(error[:,horizon][mask].cpu().tolist())
                    if mask.any():
                        group['families'].add(family)
                        group['windows'] += int(mask.any(1).sum())
                    speed_error = (prediction['endpoint_velocity'][:,horizon]-batch['target_endpoint_velocity'][:,horizon]).norm(dim=-1)
                    speed_errors.setdefault(f'{category}_{horizon+1}',[]).extend(speed_error[mask].cpu().tolist())
                    if horizon in (3,7):
                        for row in range(len(mask)):
                            if int(mask[row].sum())>=3:
                                pair = torch.cdist(prediction['points'][row,horizon][mask[row]],batch['target_points'][row,horizon][mask[row]])
                                distances = torch.cat((pair.amin(0),pair.amin(1)))
                                set_errors.setdefault(f'{category}_{horizon+1}',[]).extend(distances.cpu().tolist())
                current = (batch['loss_material']==label)&(batch['target_current_mask']>.5)&(batch['point_valid']>.5)
                if label==2:
                    current &= observed & (batch['target_current_velocity'].norm(dim=-1)>.2)
                current_error = (prediction['initial_points']-batch['target_current_points']).norm(dim=-1)
                group = storage.setdefault(f'current_{category}',dict(values=[],families=set(),windows=0))
                group['values'].extend(current_error[current].cpu().tolist())
                if current.any():
                    group['families'].add(family)
                    group['windows'] += int(current.any(1).sum())
            for horizon in range(model.config.horizon):
                group = storage.setdefault(f'robot_{horizon+1}',dict(values=[],families=set(),windows=0))
                selected = batch['target_horizon_valid'][:,horizon]>.5
                group['values'].extend(robot[:,horizon][selected].cpu().tolist())
                if selected.any():
                    group['families'].add(family)
                    group['windows'] += int(selected.sum())
    metrics = {name:dict(n=len(group['values']),mean_m=float(np.mean(group['values'])),
                        p95_m=float(np.percentile(group['values'],95)),families=sorted(group['families']),windows=group['windows'])
               if group['values'] else None for name,group in storage.items()}
    precontact_objective=spec.get('objective','').startswith('geometry until first')
    gate=geometry_gate(metrics,precontact_objective)
    failures=gate['failures']
    fixed_cohort_failures=[f'observed_fall_{horizon}' for horizon in (4,8)
                          if metrics[f'observed_fall_{horizon}'] is None or metrics[f'observed_fall_{horizon}']['p95_m']>.08]
    coverage={name:dict(families=len(group['families']),windows=group['windows'],points=len(group['values']))
              for name,group in storage.items() if name.endswith(('_4','_8'))}
    missing_families=[name for name,item in coverage.items()
                      if name.startswith(('robot_','cube_','observed_fall_')) and item['families']<len(spec['families']['validation'])]
    cpu_batch = {name:value[:1].cpu() for name,value in batch.items() if not name.startswith('target_') and name not in ('loss_material','supervision_mask','observed')}
    ready = {name:value.to(device) for name,value in cpu_batch.items()}
    for warmup in range(5):
        model(ready)
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()
    timings = []
    for repeat in range(40):
        started = perf_counter()
        model(ready)
        if str(device).startswith('cuda'):
            torch.cuda.synchronize()
        timings.append((perf_counter()-started)*1000)
    report = dict(metrics=metrics,**gate,selected_epoch=saved['epoch'],
        objective=spec.get('objective','full geometric forecast'),
        fixed_observed_cohort_passed=not fixed_cohort_failures,fixed_observed_cohort_failures=fixed_cohort_failures,
        validation_family_coverage=coverage,missing_validation_family_coverage=missing_families,
        development_promotion_ready=not (failures or fixed_cohort_failures or missing_families or gate['unavailable_precontact_horizons']),
        promotion_scope=('available precontact-horizon geometry gate; unavailable horizons are not prediction failures, but block full-horizon promotion; development evidence only'
                         if precontact_objective else 'original geometry gate plus fixed observed moving-to-stopped cohort and family coverage; development evidence, not independent test or safety certification'),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),test_predictions_used=False,
        timing_ms=dict(p50=float(np.percentile(timings,50)),p95=float(np.percentile(timings,95)),maximum=max(timings)),
        timing_scope=f'cached sensor posterior inputs plus coupled eight-step {device} forward; excludes RGB-D state estimation and visual contact inference',
        observed_surface_set_error={name:dict(n=len(values),mean_m=float(np.mean(values)),p95_m=float(np.percentile(values,95)))
                                    for name,values in set_errors.items()},
        instantaneous_velocity_error={name:dict(n=len(values),p95_mps=float(np.percentile(values,95))) if values else None
                                      for name,values in speed_errors.items()},
        set_metric_scope='symmetric nearest-neighbor distance between predicted and offline target query subsets; sampled visible surfaces only, not full occupancy; primary material-point gate unchanged')
    write_json(output,report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','train','evaluate'))
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--rich-observation',action='store_true')
    parser.add_argument('--posterior-checkpoint',type=Path)
    parser.add_argument('--warm-start',type=Path)
    parser.add_argument('--device',default='cuda',choices=('cpu','cuda'))
    parser.add_argument('--support-context',action='store_true')
    parser.add_argument('--rest-transition',action='store_true')
    parser.add_argument('--rigid-patches',action='store_true')
    parser.add_argument('--contact-geometry',action='store_true')
    parser.add_argument('--geometric-message',action='store_true')
    parser.add_argument('--history-half-life',type=float,default=0.)
    parser.add_argument('--residual-state',action='store_true')
    parser.add_argument('--resume-checkpoint',type=Path)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--fast-observation',action='store_true')
    args = parser.parse_args()
    if args.command=='prepare':
        prepare(args.data,args.output,args.workers,args.rich_observation,args.resume,args.fast_observation)
    elif args.command=='train':
        train(args.data,args.output,args.epochs,device=args.device,posterior_checkpoint=args.posterior_checkpoint,warm_start=args.warm_start,
              support_context=args.support_context,rest_transition=args.rest_transition,rigid_patches=args.rigid_patches,contact_geometry=args.contact_geometry,
              resume_checkpoint=args.resume_checkpoint,threads=args.threads,geometric_message=args.geometric_message,
              history_half_life=args.history_half_life,residual_state=args.residual_state)
    else:
        evaluate(args.data,args.checkpoint,args.output,device=args.device)


if __name__=='__main__':
    main()
