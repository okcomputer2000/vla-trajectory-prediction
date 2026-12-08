"""Render held-out camera views; assess local visual priors without semantic inputs."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .visual_contact import VisualContactModel, contact_decision


def scene_xml(kind, seed):
    from .workbench_simulation import camera_rotation
    random = np.random.default_rng(seed)
    color = random.uniform(.15,.8,3)
    rgba = ' '.join(str(value) for value in color)+' 1'
    if kind=='fabric':
        objects = []
        for column in range(40):
            horizontal = (column-19.5)*.014
            depth = .035*np.cos(column*.4)
            angle = np.arctan(-np.sin(column*.4))
            objects.append(f'<body pos="{horizontal} {depth} .5" euler="0 0 {angle}"><joint type="hinge" axis="1 0 0" damping=".02"/>'
                           f'<geom type="box" size=".012 .002 .25" mass=".003" rgba="{rgba}" material="textile"/></body>')
        objects = ''.join(objects)
        objects += '<geom type="capsule" fromto="-.32 0 .76 .32 0 .76" size=".012" rgba=".3 .3 .3 1"/>'
    else:
        objects = f'<body pos="0 0 .23"><geom type="cylinder" size=".15 .17" mass="1" rgba="{rgba}"/>'
        objects += '<geom type="cylinder" pos="0 0 .175" size=".155 .012" mass=".02" rgba=".4 .25 .15 1"/>'
        objects += '<geom type="cylinder" pos="0 0 .189" size=".13 .003" mass=".02" rgba=".12 .07 .025 1"/>'
        objects += '<geom type="capsule" fromto="0 0 .19 0 0 .48" size=".01" mass=".001" rgba=".1 .35 .1 1"/>'
        for leaf in range(5):
            angle = leaf*1.256
            horizontal,lateral = .14*np.cos(angle),.14*np.sin(angle)
            objects += f'<geom type="ellipsoid" pos="{horizontal*.5} {lateral*.5} {.35+leaf*.03}" size=".085 .025 .01" euler="0 .3 {angle}" mass=".001" rgba=".12 .4 .1 1"/>'
        objects += '</body>'
    position = np.array([.9,-1.5,.9])
    rotation = camera_rotation(position,np.array([0,0,.42]))
    axes = ' '.join(str(value) for value in np.r_[rotation[:,0],rotation[:,1]])
    return '<mujoco><visual><quality offsamples="0"/><headlight ambient=".5 .5 .5"/></visual>'\
        '<asset><texture name="weave" type="2d" builtin="checker" rgb1=".7 .7 .7" rgb2=".8 .8 .8" width="64" height="64"/>'\
        '<material name="textile" texture="weave" texrepeat="25 25" specular="0"/></asset>'\
        '<worldbody><light pos="0 -1 2" diffuse=".8 .8 .8"/>'\
        '<geom type="plane" size="2 2 .1" rgba=".85 .85 .85 1"/>'\
        '<geom type="box" pos="0 1 1" size="2 .05 1" rgba=".7 .7 .65 1"/>'\
        f'<camera name="observation" pos=".9 -1.5 .9" xyaxes="{axes}" fovy="40"/>'\
        +objects+'</worldbody></mujoco>'


def experiment(output,property_checkpoint=None):
    import mujoco
    import torch
    from PIL import Image
    torch.set_num_threads(2)
    output.mkdir(parents=True,exist_ok=False)
    visual = VisualContactModel(property_checkpoint=property_checkpoint)
    reports = []
    for kind in ('fabric','ceramic'):
        for seed in range(4):
            model = mujoco.MjModel.from_xml_string(scene_xml(kind,seed+190))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model,data)
            renderer = mujoco.Renderer(model,384,384)
            try:
                renderer.update_scene(data,camera='observation')
                rgb = renderer.render().copy()
            finally:
                renderer._mjr_context.free()
                renderer._gl_context.free()
            Image.fromarray(rgb).save(output/f'{kind}_{seed}.png')
            prior = visual.infer(rgb)
            decision = contact_decision(prior,True,.08,soft_contact_allowed=True,entanglement_excluded=True)
            uncertain = contact_decision(prior,True,.8,soft_contact_allowed=False,entanglement_excluded=False)
            reports.append(dict(scoring_category=kind,seed=seed,prior=asdict(prior),conditional_contact=decision,
                                high_speed_unapproved_contact=uncertain))
    report = dict(records=reports,correct=sum(row['prior']['material']==row['scoring_category'] for row in reports),
                  total=len(reports),scope='zero-shot rendered appearance diagnostic; no learned cloth dynamics or end-to-end robot safety validation',
                  contact_assumptions='slow allowed incidental contact and independently excluded entanglement are supplied explicit test conditions, not inferred from images')
    (output/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--property-checkpoint',type=Path)
    args = parser.parse_args()
    experiment(args.output,args.property_checkpoint)
