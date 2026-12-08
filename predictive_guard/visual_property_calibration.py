"""Validation-only support-region calibration for local visual property priors."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def calibrate(source,output):
    output.mkdir(parents=True,exist_ok=False)
    saved = torch.load(source/'best.pt',map_location='cpu',weights_only=True)
    with np.load(source/'features.npz',allow_pickle=False) as archive:
        features = torch.tensor(archive['features'])
        labels = torch.tensor(archive['label'])
    records = json.loads((source/'dataset.json').read_text())
    train_mask = torch.tensor([record['split']=='train' for record in records])
    validation_mask = torch.tensor([record['split']=='validation' for record in records])
    prototypes,radii = [],[]
    for category in range(2):
        selected = train_mask&(labels==category)
        prototype = torch.nn.functional.normalize(features[selected].mean(0),dim=0)
        validation = features[validation_mask&(labels==category)]
        distance = 1-validation@prototype
        prototypes.append(prototype)
        radii.append(float(torch.quantile(distance,.99))+.005)
    saved.update(embedding_prototypes=torch.stack(prototypes),embedding_radii=torch.tensor(radii),
                 domain_calibration='class prototype from train; 99th percentile validation cosine distance plus 0.005; no test use')
    torch.save(saved,output/'best.pt')
    (output/'calibration.json').write_text(json.dumps(dict(radii=radii,train_images=int(train_mask.sum()),validation_images=int(validation_mask.sum()),
        test_used=False,scope='synthetic image support region; not universal OOD or probability calibration'),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    calibrate(args.data,args.output)
