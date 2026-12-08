"""Two action-conditioned Markov predictors with sensor posterior correction."""

from dataclasses import dataclass
import math

import torch
from torch import nn

from .workbench_kinematics import PandaKinematics
from .workbench_interactions import GeometricInteraction


def multilayer(inputs, outputs, width=128):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, outputs))


def patch_mean(values,labels,valid):
    same=(labels[:,:,None]==labels[:,None])&(labels[:,:,None]>=0)
    weights=same.to(values.dtype)*valid[:,None]
    return torch.bmm(weights,values)/weights.sum(-1,keepdim=True).clamp(min=1)


class PatchReduction:
    def __init__(self, labels, valid, dtype):
        groups, self.index = torch.unique(labels, dim=1, return_inverse=True)
        members = (groups[..., None] == labels[:, None]) & (groups[..., None] >= 0)
        self.weights = members.to(dtype) * valid[:, None]
        self.total = self.weights.sum(-1, keepdim=True).clamp(min=1)
        self.usable = members & (valid[:, None] > .5)

    def mean(self, values):
        return (torch.bmm(self.weights, values) / self.total).index_select(1, self.index)

    def minimum(self, values):
        return values[:, None].expand_as(self.usable).masked_fill(~self.usable, 1e3).amin(-1, keepdim=True).index_select(1, self.index)


def rotate_vectors(vectors,angular):
    theta=angular.norm(dim=-1,keepdim=True)
    first=torch.sinc(theta/torch.pi)
    second=.5*torch.sinc(theta/(2*torch.pi)).square()
    cross=torch.cross(angular,vectors,dim=-1)
    return vectors+first*cross+second*torch.cross(angular,cross,dim=-1)


def patch_twist(position,velocity,labels,valid,patches=None):
    patches = PatchReduction(labels, valid, position.dtype) if patches is None else patches
    center=patches.mean(position)
    linear_velocity=patches.mean(velocity)
    offset=position-center
    identity=torch.eye(3,device=position.device,dtype=position.dtype)
    inertia=offset.square().sum(-1)[...,None,None]*identity-offset[...,None]*offset[...,None,:]
    inertia=patches.mean(inertia.flatten(-2)).unflatten(-1,(3,3))
    momentum=patches.mean(torch.cross(offset,velocity-linear_velocity,dim=-1))
    regularization=1e-6+1e-4*inertia.diagonal(dim1=-2,dim2=-1).sum(-1)
    angular_velocity=torch.linalg.solve(inertia+regularization[...,None,None]*identity,momentum[...,None]).squeeze(-1)
    return center,linear_velocity,angular_velocity


def initialize_compatible(model,saved):
    expected=model.state_dict()
    for name,value in saved.items():
        target=expected[name]
        if target.shape==value.shape:
            expected[name]=value
        elif name in ('environment.posterior.0.weight','environment.transition.0.weight') and target.shape[0]==value.shape[0] and target.shape[1]>value.shape[1]:
            expanded=torch.zeros_like(target)
            expanded[:,:value.shape[1]]=value
            expected[name]=expanded
        else:
            raise ValueError(f'incompatible learned parameter: {name}')
    model.load_state_dict(expected)


@dataclass(frozen=True)
class MarkovConfig:
    period_s: float = .05
    horizon: int = 8
    width: int = 128
    protocol: str = 'panda-rgbd-lidar/markov-v6'
    posterior_context: bool = False
    observation_features: int = 43
    camera_history: str = 'observation-history'
    controller_memory: bool = False
    support_context: bool = False
    rest_transition: bool = False
    rigid_patches: bool = False
    contact_geometry: bool = False
    geometric_message: bool = False
    history_half_life_s: float = 0.
    residual_state: bool = False
    delay_residual: bool = False

    def __post_init__(self):
        if not math.isfinite(self.history_half_life_s) or self.history_half_life_s < 0:
            raise ValueError('history half-life must be finite and nonnegative')
        if (self.history_half_life_s or self.residual_state or self.delay_residual) and self.observation_features != 155:
            raise ValueError('residual state and history decay require four-frame RGB-D features')
        if self.delay_residual and self.residual_state:
            raise ValueError('use one state residual representation')


class MarkovSystem(nn.Module):
    def __init__(self, width,controller_memory=False):
        super().__init__()
        self.controller_memory = controller_memory
        self.transition = multilayer(18+7+12+(32 if controller_memory else 0), 18, width)
        if controller_memory:
            self.history = nn.GRU(25,32,batch_first=True)
            self.update = nn.GRUCell(25,32)
        nn.init.zeros_(self.transition[-1].weight)
        nn.init.zeros_(self.transition[-1].bias)

    def observe(self,batch):
        previous = batch['past_actions']
        past = torch.cat((previous.new_zeros((previous.shape[0], 1, previous.shape[-1])), previous),dim=1)
        hidden = self.history(torch.cat((batch['joint_state'],past),dim=-1))[1][0]
        return hidden

    def forward(self, state, action, context, dt,memory=None):
        values = [state,action,context]
        if self.controller_memory:
            values.append(memory)
        correction = self.transition(torch.cat(values,dim=-1))
        speed = state[:, 9:] + correction[:, :9]
        position = state[:, :9] + dt*(state[:, 9:]+speed)/2 + .01*correction[:, 9:]
        next_state = torch.cat((position,speed),dim=-1)
        next_memory = self.update(torch.cat((next_state,action),dim=-1),memory) if self.controller_memory else memory
        return next_state,next_memory


class MarkovEnvironment(nn.Module):
    def __init__(self, width, posterior_context=False, observation_features=43,support_context=False,rest_transition=False,rigid_patches=False,contact_geometry=False):
        super().__init__()
        self.posterior_context = posterior_context
        self.support_context=support_context
        self.rest_transition=rest_transition
        self.rigid_patches=rigid_patches
        self.contact_geometry=contact_geometry
        self.context_dimensions=29+(7 if support_context else 0)
        self.observation_features=observation_features
        self.history_half_life_s = 0.
        self.posterior = multilayer(observation_features+(self.context_dimensions if posterior_context else 0), 9+32, width)
        scales = [1.]*3+[3.]*3+[20.]*3+[1.]*4+[.2,.1]+[1.]*3+[.2,3.,20.,1.,.2]
        scales += [.15,.15,.15,.2,1.]*4
        scales += [1.]*(observation_features-43)
        self.register_buffer('observation_scale',torch.tensor(scales))
        self.transition = multilayer(9+32+36+7+8+6+(7 if support_context else 0)+(18 if contact_geometry else 0), 9+3+32, width)
        self.gravity = nn.Parameter(torch.tensor([0., 0., -9.81]))
        nn.init.zeros_(self.posterior[-1].weight)
        nn.init.zeros_(self.posterior[-1].bias)

    def weight_history(self, observation):
        history = observation[..., 23:43].unflatten(-1, (4, 5))
        views = observation[..., 43:155].unflatten(-1, (4, 28))
        timestamps = history[..., 3]
        usable = history[..., 4] > .5
        latest = timestamps.masked_fill(~usable, -torch.inf).amax(-1, keepdim=True)
        age = (latest - timestamps).clamp_min(0.)
        weight = torch.exp2(-age / self.history_half_life_s) * usable
        intervals = timestamps.diff(dim=-1)
        valid_intervals = usable[..., 1:] & usable[..., :-1] & (intervals > .001)
        pair_weight = weight[..., 1:] * valid_intervals
        pair_speed = history[..., :3].diff(dim=-2) / intervals.clamp_min(.001)[..., None]
        pair_speed = pair_speed.clamp(-8., 8.)
        speed = (pair_speed * pair_weight[..., None]).sum(-2)
        speed = speed / pair_weight.sum(-1, keepdim=True).clamp_min(1e-6)
        speed = torch.where(valid_intervals.any(-1, keepdim=True),
                            observation[..., 3:6].lerp(speed, .25), observation[..., 3:6])
        weighted_history = torch.cat((history[..., :3] * weight[..., None], history[..., 3:]), dim=-1)
        return torch.cat((observation[..., :3], speed, observation[..., 6:19],
                          speed.norm(dim=-1, keepdim=True), observation[..., 20:23],
                          weighted_history.flatten(-2), (views * weight[..., None]).flatten(-2)), dim=-1)

    def observe(self, observation, context=None):
        normalized = observation/self.observation_scale
        if self.posterior_context:
            if context is None or context.shape[-1]!=self.context_dimensions:
                raise ValueError('measured robot interaction context required')
            normalized = torch.cat((normalized,context),dim=-1)
        correction = self.posterior(normalized)
        if hasattr(self,'temporal_posterior'):
            geometry=normalized[...,:self.observation_features]
            sequence=torch.cat((geometry[...,23:43].unflatten(-1,(4,5)),
                                geometry[...,43:155].unflatten(-1,(4,28))),dim=-1)
            flat=sequence.flatten(0,1)
            temporal=self.temporal_posterior(flat)[1][0].unflatten(0,observation.shape[:2])
            correction=correction+self.temporal_posterior_gate.tanh()*self.temporal_posterior_head(temporal)
        position = observation[..., :3] + .1*correction[..., :3]
        velocity = observation[..., 3:6] + correction[..., 3:6]
        if hasattr(self, 'state_residual'):
            state_delta = self.state_residual(torch.cat((normalized, correction[..., :9]), dim=-1)).tanh()
            position = position + .05 * state_delta[..., :3]
            velocity = velocity + .5 * state_delta[..., 3:]
        acceleration = observation[..., 6:9] + 10*correction[..., 6:9]
        if hasattr(self, 'delay_residual'):
            age = observation[..., 13:14].clamp_min(0.)
            residual = self.delay_residual(torch.cat((normalized, correction[..., :9]), dim=-1)).tanh()
            delta_velocity = 2. * residual[..., :3]
            delta_acceleration = 20. * residual[..., 3:]
            position = position + age * delta_velocity + .5 * age.square() * delta_acceleration
            velocity = velocity + delta_velocity + age * delta_acceleration
            acceleration = acceleration + delta_acceleration
        memory = correction[...,9:]
        if self.posterior_context:
            memory = memory+torch.cat((normalized[...,self.observation_features-3:self.observation_features],context[...,:29]),dim=-1) if observation.shape[-1]>43 else memory+normalized[...,9:41]
        return position, velocity, acceleration, memory

    def forward(self, position, velocity, acceleration, memory, system, next_system, action, relation, neighbors, dt,support=None,
                patch_labels=None,valid=None,contact_geometry=None,patches=None):
        count = position.shape[1]
        shared = torch.cat((system, next_system, action), dim=-1)[:, None].expand(-1, count, -1)
        features=[position,velocity,acceleration/10,memory,shared,relation,neighbors]
        if self.support_context:
            features.append(support)
        if self.contact_geometry:
            features.append(contact_geometry)
        values = self.transition(torch.cat(features,dim=-1))
        if self.rigid_patches:
            patches = PatchReduction(patch_labels, valid, position.dtype) if patches is None else patches
            values=patches.mean(values)
            center,linear_velocity,angular_velocity=patch_twist(position,velocity,patch_labels,valid,patches)
            offset=position-center
        else:
            linear_velocity=velocity
        modes = values[..., 9:12].softmax(-1)
        if self.rest_transition:
            free_velocity=linear_velocity+dt*self.gravity
            contact_velocity=linear_velocity+dt*values[...,:3]*20
            next_velocity=modes[...,1:2]*free_velocity+modes[...,2:3]*contact_velocity
            interval_velocity=modes[...,1:2]*(linear_velocity+free_velocity)/2
            interval_velocity+=modes[...,2:3]*((linear_velocity+contact_velocity)/2+values[...,3:6])
            next_acceleration=(next_velocity-velocity)/dt
        else:
            next_acceleration = modes[..., 1:2]*self.gravity + modes[..., 2:3]*(values[..., :3]*20)
            next_velocity = velocity + dt*next_acceleration
            interval_velocity = (velocity+next_velocity)/2 + modes[..., 2:3]*values[..., 3:6]
        next_position = position + dt*interval_velocity
        if self.rigid_patches:
            angular=modes[...,1:2]*angular_velocity+modes[...,2:3]*(angular_velocity+values[...,6:9]*5)
            rotated=rotate_vectors(offset,angular*dt)
            next_position=center+dt*interval_velocity+rotated
            next_velocity=next_velocity+torch.cross(angular,rotated,dim=-1)
            interval_velocity=(next_position-position)/dt
            next_acceleration=(next_velocity-velocity)/dt
        next_memory = memory + .1*values[..., 12:]
        return next_position, next_velocity, next_acceleration, next_memory, interval_velocity, values[..., 9:12]


class CoupledMarkovDynamics(nn.Module):
    def __init__(self, config=MarkovConfig()):
        super().__init__()
        self.config = config
        self.system = MarkovSystem(config.width,config.controller_memory)
        self.environment = MarkovEnvironment(config.width,config.posterior_context,config.observation_features,
                                             config.support_context,config.rest_transition,config.rigid_patches,config.contact_geometry)
        self.environment.history_half_life_s = config.history_half_life_s
        if config.geometric_message:
            self.environment.interaction=GeometricInteraction(32,neighbors=8,surface_contacts=True)
            self.environment.interaction_gate=nn.Parameter(torch.tensor(0.))
            if config.observation_features>=155:
                self.environment.temporal_posterior=nn.GRU(33,32,batch_first=True)
                self.environment.temporal_posterior_head=nn.Linear(32,41)
                self.environment.temporal_posterior_gate=nn.Parameter(torch.tensor(0.))
        if config.residual_state:
            context_features = self.environment.context_dimensions if config.posterior_context else 0
            self.environment.state_residual = multilayer(config.observation_features + context_features + 9, 6, width=48)
            nn.init.zeros_(self.environment.state_residual[-1].weight)
            nn.init.zeros_(self.environment.state_residual[-1].bias)
        if config.delay_residual:
            context_features = self.environment.context_dimensions if config.posterior_context else 0
            self.environment.delay_residual = multilayer(config.observation_features + context_features + 9, 6, width=48)
            nn.init.zeros_(self.environment.delay_residual[-1].weight)
            nn.init.zeros_(self.environment.delay_residual[-1].bias)
        self.kinematics = PandaKinematics(surface_geometry=True)

    def posterior(self, batch):
        observation = batch['observation']
        if self.config.history_half_life_s:
            observation = self.environment.weight_history(observation)
        context = self.observation_context(batch, observation) if self.config.posterior_context else None
        position, velocity, acceleration, memory = self.environment.observe(observation,context)
        system_memory = self.system.observe(batch) if self.config.controller_memory else None
        return dict(position=position, velocity=velocity, acceleration=acceleration, memory=memory,
                    system=batch['joint_state'][:, -1],system_memory=system_memory)

    def observation_context(self, batch, observation=None):
        if observation is None:
            observation = batch['observation']
        joints = batch['joint_state']
        links, rotations = self.kinematics(joints[:, -1, :9])
        previous_links, previous_rotations = self.kinematics(joints[:, -2, :9])
        robot = self.kinematics.surface(links,rotations)
        previous = self.kinematics.surface(previous_links,previous_rotations)
        measured = observation[...,15:18]
        estimated = observation[...,:3]
        distance,indices = torch.cdist(measured,robot).min(-1)
        rows = torch.arange(len(joints),device=joints.device)[:,None]
        nearest = robot[rows,indices]
        velocity = (robot-previous)/self.config.period_s
        relation = torch.cat((nearest-measured,nearest-estimated,distance[...,None],
                              (nearest-estimated).norm(dim=-1,keepdim=True),velocity[rows,indices]/3),dim=-1)
        context=torch.cat((joints[:,-1,None].expand(-1,measured.shape[1],-1),relation),dim=-1)
        if self.config.support_context:
            context=torch.cat((context,self.support_features(batch,estimated,observation[...,3:6])),dim=-1)
        return context

    def support_features(self,batch,position,velocity):
        plane=batch['support_plane']
        normal=plane[:,:3,None].transpose(1,2)
        separation=(position*normal).sum(-1,keepdim=True)+plane[:,None,3:4]
        rate=(velocity*normal).sum(-1,keepdim=True)
        tangent=(velocity-rate*normal).norm(dim=-1,keepdim=True)
        return torch.cat((separation/.1,normal.expand_as(position),plane[:,None,4:5].expand(-1,position.shape[1],-1),
                          rate/3,tangent/3),dim=-1)

    def forward(self, batch):
        return self.rollout(batch, **self.posterior(batch))

    def contact_features(self,batch,position,velocity,robot,next_robot,patches=None,distances=None,external=None):
        valid=batch['point_valid']
        labels=batch['patch_labels']
        patches = PatchReduction(labels, valid, position.dtype) if patches is None else patches
        center=patches.mean(position)
        variance=patches.mean((position-center).square())
        spread=(variance+1e-8).sqrt()
        normal=batch['support_plane'][:,None,:3]
        gap=(position*normal).sum(-1)+batch['support_plane'][:,None,3]
        future_gap=gap+self.config.period_s*(velocity*normal).sum(-1)
        lowest=patches.minimum(gap)
        future_lowest=patches.minimum(future_gap)
        confidence=batch['support_plane'][:,None,4:5]
        robot_distances, point_distances = (torch.cdist(position,robot), torch.cdist(position,position)) if distances is None else distances
        distance,indices=robot_distances.min(-1)
        rows=torch.arange(len(position),device=position.device)[:,None]
        relative=robot[rows,indices]-position
        robot_velocity=(next_robot-robot)/self.config.period_s
        relative_velocity=robot_velocity[rows,indices]-velocity
        closest=patches.minimum(distance)
        if external is None:
            external = (((labels[:,:,None] != labels[:,None]) | (labels[:,:,None] < 0))
                        & (valid[:,None] > .5) & (valid[:,:,None] > .5))
        external_distance=point_distances.masked_fill(~external,1e3)
        external_minimum,external_index=external_distance.min(-1)
        external_offset=position[rows,external_index]-position
        external_velocity=velocity[rows,external_index]-velocity
        external_valid=(external_minimum<1e3)[...,None]
        return torch.cat((relative/.1,relative_velocity/3,spread/.1,lowest*confidence/.1,
                          future_lowest*confidence/.1,closest/.1,external_offset*external_valid/.1,
                          external_velocity*external_valid/3),dim=-1)

    def rollout(self, batch, position, velocity, acceleration, memory, system,system_memory=None):
        initial_position, initial_velocity = position, velocity
        dt = self.config.period_s
        outputs = {name:[] for name in ('points','endpoint_velocity','velocity','acceleration','joint','links','modes')}
        valid = batch['point_valid']
        weight = valid[..., None]
        labels = batch.get('patch_labels')
        patches = PatchReduction(labels, valid, position.dtype) if self.config.rigid_patches or self.config.contact_geometry else None
        eligible = (valid[:, :, None] > .5) & (valid[:, None] > .5)
        external = None
        if self.config.contact_geometry:
            external = eligible & ((labels[:,:,None] != labels[:,None]) | (labels[:,:,None] < 0))
        eligible &= ~torch.eye(position.shape[1],dtype=torch.bool,device=position.device)[None]
        rows = torch.arange(position.shape[0],device=position.device)[:,None,None]
        links, rotations = self.kinematics(system[:, :9])
        robot = self.kinematics.surface(links, rotations)
        for action in batch['actions'].unbind(1):
            features = torch.cat((position, velocity), dim=-1)
            mean = (features*weight).sum(1)/weight.sum(1).clamp(min=1)
            maximum = features.masked_fill(weight < .5, -1e4).amax(1)
            context = torch.cat((mean, maximum), dim=-1)
            next_system,system_memory = self.system(system, action, context, dt,system_memory)
            next_links, next_rotations = self.kinematics(next_system[:, :9])
            next_robot = self.kinematics.surface(next_links, next_rotations)
            robot_distances = torch.cdist(position, robot)
            point_distances = torch.cdist(position, position)
            masked_distance = point_distances.masked_fill(~eligible, 1e4)
            near, indices = masked_distance.topk(min(8,position.shape[1]),largest=False)
            if self.config.geometric_message:
                updated=self.environment.interaction(memory,position,velocity,valid,robot,next_robot,dt,
                                                     neighborhood=(near, indices), robot_distances=robot_distances)
                memory=memory+self.environment.interaction_gate.tanh()*(updated-memory)
            relation = torch.cat((position-links[:, None, self.kinematics.eef_index],
                                  position-next_links[:, None, self.kinematics.eef_index],
                                  robot_distances.amin(-1,keepdim=True),
                                  torch.cdist(position,next_robot).amin(-1,keepdim=True)),dim=-1)
            other = position[rows, indices]
            other_velocity = velocity[rows, indices]
            weights = torch.exp(-near/.06)*(near<.2)
            neighbor = torch.cat((other-position[:,:,None],other_velocity-velocity[:,:,None]),dim=-1)
            neighbor = (neighbor*weights[...,None]).sum(2)/weights.sum(2,keepdim=True).clamp(min=1e-6)
            position, velocity, acceleration, memory, interval_velocity, modes = self.environment(
                position, velocity, acceleration, memory, system, next_system, action, relation, neighbor, dt,
                self.support_features(batch,position,velocity) if self.config.support_context else None,
                labels,valid,
                self.contact_features(batch,position,velocity,robot,next_robot,patches,
                                      (robot_distances,point_distances),external) if self.config.contact_geometry else None,
                patches)
            system = next_system
            links, robot = next_links, next_robot
            for name,value in dict(points=position, endpoint_velocity=velocity,velocity=interval_velocity,
                                   acceleration=acceleration,joint=system,links=next_links,modes=modes).items():
                outputs[name].append(value)
        result = {name:torch.stack(values,1) for name,values in outputs.items()}
        result.update(initial_points=initial_position,initial_velocity=initial_velocity)
        if self.config.rigid_patches:
            result['rigid_patch_labels']=batch['patch_labels']
        return result
