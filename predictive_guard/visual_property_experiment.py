"""Simulation-trained visual property priors with unobservable-mass controls."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch

from .visual_contact import VisualContactModel, VisualPropertyHead
from .visual_contact_experiment import scene_xml


def experiment(output,varied=False):
    import mujoco
    from PIL import Image
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(47)
    encoder = VisualContactModel(device='cuda')
    embeddings, labels, masses, images = [], [], [], []
    random = np.random.default_rng(47)
    train_count,validation_count,test_count = (256,64,64) if varied else (128,32,32)
    validation_end = train_count+validation_count
    for split, seeds in (('train',range(train_count)),('validation',range(1000,1000+validation_count)),('test',range(2000,2000+test_count))):
        for seed in seeds:
            label = seed%2
            kind = ('fabric','ceramic')[label]
            xml = ET.fromstring(scene_xml(kind,seed+1700))
            resolution = (128,224,384)[seed%3] if varied else 224
            if varied:
                from .workbench_simulation import camera_rotation
                position = np.array([.9,-1.5,.9])+random.uniform(-.1,.1,3)
                rotation = camera_rotation(position,np.array([0.,0.,.42]))
                camera = xml.find('.//camera')
                camera.set('pos',' '.join(map(str,position)))
                camera.set('xyaxes',' '.join(map(str,np.r_[rotation[:,0],rotation[:,1]])))
                camera.set('fovy',str(float(random.uniform(36,44))))
            factor = float(np.exp(random.uniform(-.8,.8)))
            for geometry in xml.findall('.//geom'):
                if geometry.get('mass'):
                    geometry.set('mass',str(float(geometry.get('mass'))*factor))
            model = mujoco.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model,data)
            renderer = mujoco.Renderer(model,resolution,resolution)
            try:
                renderer.update_scene(data,camera='observation')
                rgb = renderer.render().copy()
            finally:
                renderer._mjr_context.free()
                renderer._gl_context.free()
            tensor = encoder.processor(images=Image.fromarray(rgb),return_tensors='pt')['pixel_values'].cuda()
            with torch.inference_mode():
                embedding = torch.nn.functional.normalize(encoder.model.get_image_features(pixel_values=tensor),dim=-1)[0].cpu()
            embeddings.append(embedding)
            labels.append(label)
            body_masses = model.body_mass[1:]
            masses.append(float(np.sum(body_masses)))
            images.append(dict(split=split,seed=seed,label=kind,offline_mass_kg=masses[-1],hidden_mass_scale=factor,resolution=resolution))
            if seed%16==0:
                print(json.dumps(dict(split=split,seed=seed,completed=len(images))),flush=True)
            if split=='test' and seed<2008:
                Image.fromarray(rgb).save(output/f'test_{seed}.png')
    features = torch.stack(embeddings)
    target = torch.tensor(labels)
    log_mass = torch.tensor(masses).log()
    model = VisualPropertyHead()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    best, selected = float('inf'),0
    history = []
    for epoch in range(1,401):
        model.train()
        value = model(features[:train_count])
        deviation = value[:,3].clamp(-2,2).exp()
        nll = (((log_mass[:train_count]-value[:,2])/deviation).square()/2+deviation.log()).mean()
        loss = torch.nn.functional.cross_entropy(value[:,:2],target[:train_count])+nll
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.inference_mode():
            validation = model(features[train_count:validation_end])
            deviation = validation[:,3].clamp(-2,2).exp()
            score = float(torch.nn.functional.cross_entropy(validation[:,:2],target[train_count:validation_end])+
                (((log_mass[train_count:validation_end]-validation[:,2])/deviation).square()/2+deviation.log()).mean())
        history.append(dict(epoch=epoch,train=float(loss.detach()),validation=score))
        if score<best:
            best,selected = score,epoch
            torch.save(dict(state_dict=model.state_dict(),epoch=epoch,backbone='openai/clip-vit-base-patch32',
                            scope='rendered fabric and ceramic category priors; never exact mass measurement'),output/'best.pt')
    model.load_state_dict(torch.load(output/'best.pt',weights_only=True)['state_dict'])
    with torch.inference_mode():
        predictions = model(features[validation_end:])
    predicted = predictions[:,:2].argmax(-1)
    deviation = predictions[:,3].clamp(-2,2).exp().clamp(min=.35)
    covered = (log_mass[validation_end:]-predictions[:,2]).abs()<=1.96*deviation
    pairs = predictions[:,2].reshape(-1,2)
    report = dict(selected_epoch=selected,test_count=test_count,material_correct=int((predicted==target[validation_end:]).sum()),
        mass_interval_coverage=float(covered.float().mean()),pair_mass_prior_order_correct=int((pairs[:,0]<pairs[:,1]).sum()),
        pairs=test_count//2,scope='single synthetic generator, held-out colors and varied camera/resolution; not real-world calibration or general material recognition',
        unobservable_mass_control='mass was randomized independently of pixels; intervals must retain that uncertainty',
        records=[dict(row,log_mass_mean=float(predictions[index,2]),log_mass_std=float(deviation[index]))
                 for index,row in enumerate(images[validation_end:])])
    (output/'summary.json').write_text(json.dumps(report,indent=2))
    (output/'curve.json').write_text(json.dumps(history,indent=2))
    (output/'dataset.json').write_text(json.dumps(images,indent=2))
    np.savez_compressed(output/'features.npz',features=features.numpy(),label=target.numpy(),mass_kg=np.array(masses))
    print(json.dumps({name:value for name,value in report.items() if name!='records'},indent=2),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--varied',action='store_true')
    args=parser.parse_args()
    experiment(args.output,args.varied)
