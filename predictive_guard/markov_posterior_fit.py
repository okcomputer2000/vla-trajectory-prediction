"""Isolate current-state learning before attributing error to future dynamics."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .markov_experiment import CachedWindows, freeze
from .markov_models import CoupledMarkovDynamics, MarkovConfig
from .workbench_learning import write_json


def flatten(dataset, context_model=None):
    observations,positions,velocities,materials,weights = [],[],[],[],[]
    for path,values in dataset.records:
        valid = (values['point_valid']>.5)&(values['target_current_mask']>.5)
        observation = values['observation']
        if context_model is not None:
            with torch.inference_mode():
                device=next(context_model.parameters()).device
                context = context_model.observation_context(dict(observation=torch.tensor(observation,device=device),
                    joint_state=torch.tensor(values['joint_state'],device=device),
                    support_plane=torch.tensor(values['support_plane'],device=device))).cpu().numpy()
            observation = np.concatenate((observation,context),axis=-1)
        observations.append(observation[valid])
        positions.append(values['target_current_points'][valid])
        velocities.append(values['target_current_velocity'][valid])
        materials.append(values['loss_material'][valid])
    observation = torch.tensor(np.concatenate(observations),dtype=torch.float32)
    position = torch.tensor(np.concatenate(positions),dtype=torch.float32)
    velocity = torch.tensor(np.concatenate(velocities),dtype=torch.float32)
    material = torch.tensor(np.concatenate(materials),dtype=torch.long)
    weights = torch.zeros(len(observation))
    for label in range(4):
        selected = material==label
        moving = selected & (velocity.norm(dim=-1)>.2)
        weights[selected] += 1./max(int(selected.sum()),1)
        weights[moving] += 4./max(int(moving.sum()),1)
    return observation,position,velocity,material,weights


def fit(root,output,steps=2400,device='cuda',contact_context=False,warm_start=None,support_context=False):
    output.mkdir(parents=True,exist_ok=False)
    freeze(output)
    torch.set_num_threads(2)
    torch.manual_seed(29)
    specification = json.loads((root/'split.json').read_text())
    rich = specification.get('rich_observation',False)
    dimension = 155 if rich else 43
    model = CoupledMarkovDynamics(MarkovConfig(posterior_context=contact_context,observation_features=dimension,
                                             support_context=support_context)).to(device)
    if warm_start is not None:
        saved = torch.load(warm_start,map_location=device,weights_only=True)
        if not set(saved['training_families']).issubset(specification['families']['train']):
            raise ValueError('posterior initialization overlaps held-out sources')
        state = saved.get('posterior_state_dict')
        if state is None:
            state = {name.removeprefix('environment.posterior.'):value for name,value in saved['state_dict'].items()
                     if name.startswith('environment.posterior.')}
        expected=model.environment.posterior.state_dict()
        if state['0.weight'].shape!=expected['0.weight'].shape:
            expanded=torch.zeros_like(expected['0.weight'])
            expanded[:,:state['0.weight'].shape[1]]=state['0.weight']
            state['0.weight']=expanded
        model.environment.posterior.load_state_dict(state)
    context_model = model if contact_context else None
    train = flatten(CachedWindows(root,specification['families']['train']),context_model)
    validation = flatten(CachedWindows(root,specification['families']['validation']),context_model)
    observation,position,velocity,material,weights = [value.to(device) for value in train]
    optimizer = torch.optim.AdamW(model.environment.posterior.parameters(),lr=.0003 if warm_start is not None else .001,weight_decay=.0001)
    best,history = float('inf'),[]
    started = perf_counter()
    for step in range(1,steps+1):
        index = torch.multinomial(weights,2048,replacement=True)
        current,rate,acceleration,memory = model.environment.observe(observation[index,:dimension],
            observation[index,dimension:] if contact_context else None)
        position_loss = torch.nn.functional.smooth_l1_loss(current/.03,position[index]/.03)
        velocity_loss = torch.nn.functional.smooth_l1_loss(rate/.5,velocity[index]/.5)
        value = position_loss+velocity_loss
        optimizer.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.environment.posterior.parameters(),10.,error_if_nonfinite=True)
        optimizer.step()
        if step%100==0:
            metrics = {}
            with torch.inference_mode():
                measured = validation[0].to(device)
                estimated,rate,acceleration,memory = model.environment.observe(measured[:,:dimension],measured[:,dimension:] if contact_context else None)
                error = (estimated.cpu()-validation[1]).norm(dim=-1)
                speed_error = (rate.cpu()-validation[2]).norm(dim=-1)
                for label in range(4):
                    selected = validation[3]==label
                    if label==2:
                        selected &= validation[2].norm(dim=-1)>.2
                    metrics[str(label)] = dict(n=int(selected.sum()),p95_m=float(torch.quantile(error[selected],.95)),
                                              velocity_p95_mps=float(torch.quantile(speed_error[selected],.95)))
            score = metrics['2']['p95_m']+.01*metrics['2']['velocity_p95_mps']
            if score<best:
                best = score
                torch.save(dict(posterior_state_dict=model.environment.posterior.state_dict(),step=step,
                                posterior_context=contact_context,training_families=specification['families']['train']),output/'best.pt')
            report = dict(step=step,loss=float(value.detach()),score=score,metrics=metrics,seconds=perf_counter()-started)
            history.append(report)
            write_json(output/'curve.json',history)
            print(json.dumps(report),flush=True)
    write_json(output/'summary.json',dict(best_score=best,steps=steps,test_predictions_used=False,
                                        interpretation='current-state diagnostic, not future dynamics or safety'))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=2400)
    parser.add_argument('--contact-context',action='store_true')
    parser.add_argument('--warm-start',type=Path)
    parser.add_argument('--support-context',action='store_true')
    args = parser.parse_args()
    fit(args.data,args.output,args.steps,contact_context=args.contact_context,warm_start=args.warm_start,support_context=args.support_context)
