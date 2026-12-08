"""Compare learned rollout with elementary motion using the same sensor posterior."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .markov_experiment import CachedWindows
from .markov_models import CoupledMarkovDynamics,MarkovConfig
from .workbench_learning import write_json


@torch.inference_mode()
def evaluate(root,checkpoint,output,device='cpu'):
    if output.exists():
        raise ValueError('retain previous baseline')
    torch.set_num_threads(2)
    spec=json.loads((root/'split.json').read_text())
    saved=torch.load(checkpoint,map_location=device,weights_only=True)
    if set(saved['training_families'])&set(spec['families']['validation']):
        raise ValueError('baseline sources overlap training')
    model=CoupledMarkovDynamics(MarkovConfig(**saved['config'])).to(device).eval()
    model.load_state_dict(saved['state_dict'])
    errors={}
    for batch in DataLoader(CachedWindows(root,spec['families']['validation']),batch_size=4):
        batch={name:value.to(device) for name,value in batch.items()}
        prediction=model(batch)
        position=prediction['initial_points'][:,None]
        velocity=prediction['initial_velocity'][:,None]
        time=torch.arange(1,model.config.horizon+1,device=device)*model.config.period_s
        time=time[None,:,None,None]
        gravity=position.new_tensor([0.,0.,-9.81])
        predictions=dict(learned=prediction['points'],constant_velocity=position+time*velocity,
            gravity=position+time*velocity+.5*time.square()*gravity,
            static=position.expand_as(prediction['points']))
        selected=(batch['loss_material']==2)&(batch['point_valid']>.5)&(batch['target_current_mask']>.5)&(batch['observed']>.5)
        selected&=batch['target_current_velocity'].norm(dim=-1)>.2
        mask=selected[:,None]&(batch['supervision_mask']>.5)
        for name,value in predictions.items():
            error=(value-batch['target_points']).norm(dim=-1)
            for horizon in range(model.config.horizon):
                errors.setdefault(f'{name}_{horizon+1}',[]).extend(error[:,horizon][mask[:,horizon]].cpu().tolist())
    report=dict(metrics={name:dict(n=len(value),mean_m=float(np.mean(value)),p95_m=float(np.percentile(value,95))) if value else None
        for name,value in errors.items()},checkpoint=str(checkpoint),test_predictions_used=False,
        scope='same learned sensor posterior for all methods; labels select and score observed precontact falling surfaces only; gravity baseline has no contact response and does not use true initial states')
    write_json(output,report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    args=parser.parse_args()
    evaluate(args.data,args.checkpoint,args.output,args.device)
