"""Sensor-only forecast and image-grounded contact evidence for action chunks."""

from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch

from .markov_fast_observation import fast_state,delivered_camera_history
from .markov_contact_model import CONTACT_PROTOCOL, apply_contact, prepare_contact
from .markov_models import CoupledMarkovDynamics,MarkovConfig
from .visual_contact import contact_decision
from .markov_support import estimate_support
from .markov_patches import observed_patches


def linear_sweep_separation(start_points, end_points, start_robot, end_robot):
    """Minimum distance and closest robot sample for each linear point trajectory."""
    initial = start_points[:, :, None] - start_robot[:, None, :]
    motion = (end_points - start_points)[:, :, None] - (end_robot - start_robot)[:, None, :]
    initial_x, initial_y, initial_z = initial.unbind(-1)
    motion_x, motion_y, motion_z = motion.unbind(-1)
    speed_squared = torch.addcmul(motion_x.square(), motion_y, motion_y).addcmul_(motion_z, motion_z)
    projection = torch.addcmul(initial_x * motion_x, initial_y, motion_y).addcmul_(initial_z, motion_z)
    denominator = torch.where(speed_squared > 0, speed_squared, 1.)
    fraction = (-projection / denominator).clamp(0., 1.)
    closest_x = torch.addcmul(initial_x, fraction, motion_x)
    closest_y = torch.addcmul(initial_y, fraction, motion_y)
    closest_z = torch.addcmul(initial_z, fraction, motion_z)
    squared_distance = torch.addcmul(closest_x.square(), closest_y, closest_y).addcmul_(closest_z, closest_z)
    minimum_squared, nearest = squared_distance.min(-1)
    return minimum_squared.sqrt(), nearest


class MarkovGuard:
    contact_profile = None

    def __init__(self, checkpoint, visual_model=None,validated=False,position_error_bound_m=None,device='cuda',
                 contact_profile=None):
        saved = torch.load(checkpoint,map_location=device,weights_only=True)
        self.model = CoupledMarkovDynamics(MarkovConfig(**saved['config'])).to(device).eval()
        self.model.load_state_dict(saved['state_dict'])
        self.device = device
        self.visual_model = visual_model
        self.validated = validated
        self.error_bound = position_error_bound_m
        self.contact_profile = contact_profile

    def crop_for_point(self, inputs, query):
        best = None
        for view in range(inputs['depth'].shape[1]):
            if not inputs['camera_valid'][-1,view]:
                continue
            pose = inputs['camera_pose'][-1,view]
            optical = (query-pose[:3,3])@pose[:3,:3]
            if optical[2]<.05:
                continue
            projected = inputs['camera_intrinsic'][-1,view]@optical
            column,row = np.rint(projected[:2]/projected[2]).astype(int)
            height,width = inputs['depth'].shape[-2:]
            if not (0<=row<height and 0<=column<width):
                continue
            measured = inputs['depth'][-1,view,row,column]
            discrepancy = abs(float(measured-optical[2])) if measured>0 else 10.
            if discrepancy>.05:
                continue
            radius = max(24,int(inputs['camera_intrinsic'][-1,view,0,0]*.18/optical[2]))
            crop = (max(0,column-radius),max(0,row-radius),min(width,column+radius),min(height,row+radius))
            if best is None or discrepancy<best[0]:
                best = discrepancy,view,crop
        return best

    @torch.inference_mode()
    def check(self, inputs, actions, remaining_steps=None,soft_contact_allowed=False,entanglement_excluded=False,
              raw_camera_history=None,decision_time=None):
        started = perf_counter()
        estimation_inputs = inputs
        if self.model.config.camera_history=='recent-delivered':
            if (raw_camera_history is None or decision_time is None
                    or np.count_nonzero(raw_camera_history['camera_times'][:, 1] <= decision_time + 1e-8) < 4):
                return dict(status='unknown',safe_prefix=0,first_unconfirmed_step=0,
                            reason='checkpoint requires timestamped recently delivered camera history')
            estimation_inputs = delivered_camera_history(inputs,raw_camera_history,decision_time)
        depth = estimation_inputs['depth']
        usable_depth = np.isfinite(depth) & (depth > 0.) & (estimation_inputs['camera_valid'][..., None, None] > .5)
        if not usable_depth.any():
            return dict(status='unknown', safe_prefix=0, first_unconfirmed_step=0,
                        reason='no delivered depth measurements')
        observation = fast_state(estimation_inputs)
        batch = dict(observation=torch.tensor(observation[None],device=self.device),
            joint_state=torch.tensor(inputs['joint_state'][None],dtype=torch.float32,device=self.device),
            point_valid=torch.tensor(inputs['point_valid'][None],dtype=torch.float32,device=self.device),
            actions=torch.tensor(actions[None],dtype=torch.float32,device=self.device))
        if self.model.config.controller_memory:
            batch['past_actions'] = torch.tensor(inputs['past_actions'][None],dtype=torch.float32,device=self.device)
        if self.model.config.support_context:
            plane=estimate_support(observation[:,:3],inputs['point_valid'])
            batch['support_plane']=torch.tensor(plane[None],device=self.device)
        if self.model.config.rigid_patches:
            labels=observed_patches(observation,inputs['point_valid'])
            batch['patch_labels']=torch.tensor(labels[None],device=self.device)
        if self.contact_profile is None:
            prediction = self.model(batch)
        else:
            prediction = apply_contact(prepare_contact(self.model, batch, inputs), self.model.config, self.contact_profile)
        remaining = len(actions) if remaining_steps is None else remaining_steps
        if not 1<=remaining<=len(actions) or remaining>self.model.config.horizon:
            raise ValueError('invalid action prefix')
        bound = .05 if self.error_bound is None else self.error_bound
        evidence = []
        visual_priors = {}
        first_unconfirmed = 0 if not self.validated or self.error_bound is None or self.contact_profile is not None else None
        first_risk = None
        current_links,current_rotations = self.model.kinematics(batch['joint_state'][:,-1,:9])
        current_robot = self.model.kinematics.surface(current_links,current_rotations)
        current_points = prediction['initial_points']
        for step in range(remaining):
            links,rotations = self.model.kinematics(prediction['joint'][:,step,:9])
            robot = self.model.kinematics.surface(links,rotations)
            points = prediction['points'][:,step]
            separation, nearest_samples = linear_sweep_separation(current_points, points, current_robot, robot)
            minimum = separation[0]
            candidates = (minimum<bound+.02)&(batch['point_valid'][0]>.5)
            if candidates.any():
                point = int(minimum.masked_fill(~candidates,float('inf')).argmin())
                robot_speed = (robot-current_robot)/self.model.config.period_s
                nearest = int(nearest_samples[0, point])
                relative_speed = float((prediction['endpoint_velocity'][0,step,point]-robot_speed[0,nearest]).norm())
                location = self.crop_for_point(estimation_inputs,prediction['initial_points'][0,point].cpu().numpy())
                if location is not None and self.visual_model is not None:
                    discrepancy,view,crop = location
                    key = (view,crop)
                    if key not in visual_priors:
                        visual_priors[key] = self.visual_model.infer(estimation_inputs['rgb'][-1,view],crop)
                    prior = visual_priors[key]
                    consequence = contact_decision(prior,True,relative_speed,soft_contact_allowed,
                                                   entanglement_excluded,bound)
                    properties = asdict(prior)
                else:
                    consequence = dict(status='unknown',reason='no reliable image region for predicted geometry')
                    properties = None
                if consequence['status']=='risk' and first_risk is None:
                    first_risk = step
                if consequence['status']!='safe' and first_unconfirmed is None:
                    first_unconfirmed = step
                evidence.append(dict(step=step,minimum_separation_m=float(minimum[point]),query_index=point,
                    predicted_position=points[0,point].cpu().tolist(),relative_speed_mps=relative_speed,
                    visual_properties=properties,contact=consequence))
            current_points,current_robot = points,robot
        forecast = prediction['points'][0,:remaining].cpu().numpy()
        elapsed = (perf_counter()-started)*1000
        deadline_missed = elapsed>self.model.config.period_s*1000
        if deadline_missed:
            first_unconfirmed = 0
        status = 'risk' if first_risk is not None else 'unknown' if first_unconfirmed is not None else 'safe'
        return dict(status=status,safe_prefix=remaining if first_unconfirmed is None else first_unconfirmed,
            first_risk_step=first_risk,first_unconfirmed_step=first_unconfirmed,evidence=evidence,
            forecast_points=forecast,elapsed_ms=elapsed,deadline_missed=deadline_missed,
            forecast_protocol=CONTACT_PROTOCOL if self.contact_profile is not None else self.model.config.protocol,
            refresh_required=deadline_missed,
            limitations='observed surface samples and linearly interpolated point trajectories only',
            feedback_text='' if first_unconfirmed is None else f'Do not execute action chunk from step {first_unconfirmed}; {status}. Replan to avoid the reported predicted contact.')
