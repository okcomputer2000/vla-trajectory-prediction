"""Conditional collision diagnostics from observed falling-surface forecasts.

Offline labels select the diagnostic cohort and score physical contact only.
The predictor never sees object labels, collision answers or event clocks.
"""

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
        raise ValueError('retain previous contact diagnostics')
    torch.set_num_threads(2)
    spec=json.loads((root/'split.json').read_text())
    saved=torch.load(checkpoint,map_location=device,weights_only=True)
    if set(saved['training_families'])&set(spec['families']['validation']):
        raise ValueError('evaluation source leakage')
    model=CoupledMarkovDynamics(MarkovConfig(**saved['config'])).to(device).eval()
    model.load_state_dict(saved['state_dict'])
    dataset=CachedWindows(root,spec['families']['validation'])
    rows=[]
    offset=0
    for batch in DataLoader(dataset,batch_size=4):
        batch={name:value.to(device) for name,value in batch.items()}
        prediction=model(batch)
        observed=(batch['loss_material']==2)&(batch['point_valid']>.5)&(batch['observed']>.5)
        observed&=(batch['target_before_robot_contact']>.5)[:,None]
        observed&=batch['target_current_velocity'].norm(dim=-1)>.2
        links,rotation=model.kinematics(batch['joint_state'][:,-1,:9])
        robot=model.kinematics.surface(links,rotation)
        points=prediction['initial_points']
        distances=torch.full_like(batch['point_valid'],float('inf'))
        for step in range(model.config.horizon):
            next_links,next_rotation=model.kinematics(prediction['joint'][:,step,:9])
            next_robot=model.kinematics.surface(next_links,next_rotation)
            next_points=prediction['points'][:,step]
            valid_step=(batch['target_horizon_valid'][:,step]>.5)[:,None]
            for fraction in (0.,.25,.5,.75,1.):
                query=points+(next_points-points)*fraction
                geometry=robot+(next_robot-robot)*fraction
                minimum=torch.cdist(query,geometry).amin(-1)
                distances=torch.minimum(distances,minimum.masked_fill(~valid_step,float('inf')))
            robot,points=next_robot,next_points
        minimum=distances.masked_fill(~observed,float('inf')).amin(-1)
        for local in range(len(minimum)):
            record,index=dataset.indices[offset+local]
            rows.append(dict(recording=dataset.records[record][0].stem,index=index,
                observed_falling_points=int(observed[local].sum()),eligible=bool(observed[local].any()),
                actual_collision=bool(batch['target_robot_collision'][local]>.5),
                minimum_predicted_sampled_distance_m=float(minimum[local]) if torch.isfinite(minimum[local]) else None))
        offset+=len(minimum)
    eligible=[row for row in rows if row['eligible']]
    thresholds=[]
    for threshold in (.02,.04,.06,.08,.1,.12):
        tp=fp=tn=fn=0
        for row in eligible:
            predicted=row['minimum_predicted_sampled_distance_m']<threshold
            actual=row['actual_collision']
            tp+=int(predicted and actual)
            fp+=int(predicted and not actual)
            tn+=int(not predicted and not actual)
            fn+=int(not predicted and actual)
        thresholds.append(dict(threshold_m=threshold,tp=tp,fp=fp,tn=tn,fn=fn,
            recall=tp/(tp+fn) if tp+fn else None,false_positive_rate=fp/(fp+tn) if fp+tn else None))
    write_json(output,dict(checkpoint=str(checkpoint),rows=rows,thresholds=thresholds,
        eligible_windows=len(eligible),positive_windows=sum(row['actual_collision'] for row in eligible),
        positive_recordings=sorted({row['recording'] for row in eligible if row['actual_collision']}),
        scope='conditional observed falling-surface geometry diagnostic; offline labels select cohort only; not deployed foreground identification, complete occupancy or damage classification',
        thresholds_are_diagnostics=True,thresholds_safety_calibrated=False,test_predictions_used=False))
    print(json.dumps(dict(eligible_windows=len(eligible),thresholds=thresholds)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    args=parser.parse_args()
    evaluate(args.data,args.checkpoint,args.output,args.device)
