"""Replay delivered sensor inputs through both predictors and local visual evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .markov_runtime import MarkovGuard
from .markov_contact_model import CONTACT_PROTOCOL
from .rigid_contact import ContactProfile
from .visual_contact import VisualContactModel
from .workbench_data import WorkbenchEpisode


def replay(recording,checkpoint,output,index,property_checkpoint=None,device='cpu',contact_profile=None):
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    episode=WorkbenchEpisode.load(recording/'episode.npz')
    inputs={name:value[index] for name,value in episode.inputs.items()}
    with np.load(recording/'sensors.npz',allow_pickle=False) as archive:
        history={name:archive[name] for name in ('rgb','depth','camera_times','camera_pose','camera_valid') if name in archive.files}
    visual=VisualContactModel(device=device,property_checkpoint=property_checkpoint)
    profile = None
    if contact_profile is not None:
        profile_file = json.loads(contact_profile.read_text())
        if profile_file['protocol'] != CONTACT_PROTOCOL:
            raise ValueError('contact profile protocol does not match this implementation')
        profile = ContactProfile(**profile_file['parameters'])
    guard=MarkovGuard(checkpoint,visual_model=visual,device=device,contact_profile=profile)
    remaining=int(episode.horizon_valid[index].sum())
    result=guard.check(inputs,episode.actions[index],remaining_steps=remaining,
        raw_camera_history=history,decision_time=float(episode.times[index]))
    forecast=result.pop('forecast_points',None)
    if forecast is not None:
        np.savez_compressed(output/'forecast.npz',points=forecast)
    report=dict(recording=str(recording),index=index,checkpoint=str(checkpoint),result=result,
        mode='sensor-only runtime replay; no hidden truth, material label, release time or scene metadata passed to guard',
        remaining_steps_source='recorded action validity metadata for offline replay only; deployment receives issued prefix length from chunk interface',
        validation='model is not safety-qualified; safe prefix remains zero until separate error-bound qualification',
        limits='no controller interception or VLA loop; self-surface and hidden-occupancy limitations remain; image properties are priors')
    (output/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--index',type=int,required=True)
    parser.add_argument('--property-checkpoint',type=Path)
    parser.add_argument('--contact-profile',type=Path)
    parser.add_argument('--device',default='cpu',choices=('cpu','cuda'))
    arguments=parser.parse_args()
    replay(arguments.recording,arguments.checkpoint,arguments.output,arguments.index,arguments.property_checkpoint,
           arguments.device,arguments.contact_profile)
