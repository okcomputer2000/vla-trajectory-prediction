"""Small coupled articulated dynamics with spatially projected RGB-D features.

Forward consumes only delivered sensors, fixed calibration and issued actions.
No material identities, object poses, release times or future labels are inputs.
This predicts observed material surfaces, not complete hidden-space occupancy.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .workbench_data import PROTOCOL, INTERACTION_PROTOCOL, INTERACTION_PROTOCOLS
from .workbench_kinematics import PandaKinematics


@dataclass(frozen=True)
class WorkbenchModelConfig:
    history: int = 4
    horizon: int = 8
    period_s: float = .05
    width: int = 64
    visual_channels: int = 24
    protocol: str = PROTOCOL
    motion_features: bool = False
    interaction_graph: bool = False
    aligned_history: bool = False
    robot_surface: bool = False
    aligned_sequence: bool = False
    contact_integration: bool = False
    time_aware_motion: bool = False

    def __post_init__(self):
        if (self.history < 2 or self.horizon < 1 or self.width < 8 or self.visual_channels % 4
                or self.visual_channels < 4 or not 0 < self.period_s <= 1 or self.protocol not in (PROTOCOL, *INTERACTION_PROTOCOLS)
                or (self.interaction_graph and self.protocol not in INTERACTION_PROTOCOLS)
                or ((self.aligned_history or self.robot_surface) and not self.interaction_graph)):
            raise ValueError("invalid multimodal dynamics configuration")
        if self.aligned_sequence and not self.aligned_history:
            raise ValueError('aligned sequence requires aligned history')
        if self.time_aware_motion and not self.aligned_history:
            raise ValueError('timestamp-aware motion requires aligned history')


def project_queries(queries, camera_pose, intrinsic, height: int, width: int):
    """Base-frame xyz -> top-left optical pixels, without simulator poses.

    Poses map optical coordinates to the fixed calibrated robot base frame.
    Returns normalized grid, optical depth and the positive-depth image mask.
    """
    delta = queries[:, None, None] - camera_pose[..., None, :3, 3]
    optical = torch.einsum("btvji,btvqj->btvqi", camera_pose[..., :3, :3], delta)
    pixel = torch.einsum("btvij,btvqj->btvqi", intrinsic, optical)
    z = optical[..., 2]
    uv = pixel[..., :2] / z.clamp(min=1e-6)[..., None]
    grid = 2 * (uv + .5) / uv.new_tensor([width, height]) - 1
    valid = (z > .05) & (grid.abs() <= 1).all(dim=-1)
    return grid, z, valid


def masked_summary(memory, valid):
    weight = valid[..., None]
    mean = (memory * weight).sum(1) / weight.sum(1).clamp(min=1)
    maximum = memory.masked_fill(weight < .5, -1e4).amax(1)
    maximum = torch.where(weight.sum(1) > 0, maximum, 0)
    return torch.cat((mean, maximum), dim=-1)


def causal_surface_velocity(neighborhoods):
    """A noisy geometric history feature, not future or ground-truth velocity.

    Local nearest-surface displacement can be ambiguous at edges/occlusion;
    learned residuals are still responsible for dynamics and interactions.
    """
    valid = neighborhoods[...,4:5]
    center = (neighborhoods[...,:3]*valid).sum(-2)/valid.sum(-2).clamp(min=1)
    age = (neighborhoods[...,3:4]*valid).sum(-2)/valid.sum(-2).clamp(min=1)
    interval = age[:,0]-age[:,-1]
    usable = (interval>.025)&(valid[:,0].sum(-2)>0)&(valid[:,-1].sum(-2)>0)
    velocity = (center[:,-1]-center[:,0])/interval.clamp(min=.025)
    velocity = torch.where(usable,velocity,0)
    return velocity*(4/velocity.norm(dim=-1,keepdim=True).clamp(min=4))


class RGBDEncoder(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(5, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, channels, 3, stride=2, padding=1), nn.GroupNorm(4, channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, stride=2, padding=1), nn.GroupNorm(4, channels), nn.SiLU())

    def forward(self, rgb, depth, camera_pose, intrinsic, camera_age, camera_valid, queries):
        b, t, v, h, w = depth.shape
        depth_valid = (depth > 0).float()
        channels = torch.cat((rgb.permute(0, 1, 2, 5, 3, 4),
                              depth[..., None, :, :] / 3, depth_valid[..., None, :, :]), dim=3)
        maps = self.network(channels.reshape(b * t * v, 5, h, w))
        global_features = torch.cat((maps.mean((-2, -1)), maps.amax((-2, -1))), dim=-1).reshape(b, t, v, -1)
        camera_weight = camera_valid[..., None]
        global_features = (global_features * camera_weight).sum(2) / camera_weight.sum(2).clamp(min=1)
        grid, z, inside = project_queries(queries, camera_pose, intrinsic, h, w)
        sampling_grid = grid.reshape(b * t * v, -1, 1, 2)
        sampled = F.grid_sample(maps, sampling_grid, align_corners=False).squeeze(-1).transpose(1, 2)
        sampled = sampled.reshape(b, t, v, queries.shape[1], -1)
        measured = F.grid_sample(depth.reshape(b * t * v, 1, h, w), sampling_grid,
                                 mode="nearest", align_corners=False).reshape(b, t, v, -1)
        # Historical query projection need not be visible: retain a mask and
        # depth discrepancy, rather than treating occlusion as free space.
        visible = inside & (measured > 0) & ((measured - z).abs() < .08) & (camera_valid[..., None] > .5)
        weight = visible[..., None].float()
        local = (sampled * weight).sum(2) / weight.sum(2).clamp(min=1)
        residual = ((measured - z).clamp(-1, 1) * visible).sum(2) / visible.sum(2).clamp(min=1)
        depth_context = (measured * visible).sum(2) / visible.sum(2).clamp(min=1)
        age = (camera_age[..., None] * visible).sum(2) / visible.sum(2).clamp(min=1)
        local = torch.cat((local, residual[..., None], depth_context[..., None],
                           visible.float().mean(2)[..., None], age[..., None]), dim=-1)
        return global_features, local


class ArticulatedSystemModel(nn.Module):
    def __init__(self, width, visual_channels):
        super().__init__()
        self.history = nn.GRU(26 + 2 * visual_channels, width, batch_first=True)
        self.acceleration = nn.Sequential(nn.Linear(3 * width + 25, width), nn.SiLU(), nn.Linear(width, 9))
        self.memory = nn.GRUCell(25, width)


class MultimodalEnvironmentModel(nn.Module):
    def __init__(self, width, visual_channels):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(5, 24), nn.SiLU(), nn.Linear(24, 24), nn.SiLU())
        self.lidar_history = nn.GRU(28, width, batch_first=True)
        self.visual_history = nn.GRU(visual_channels + 4, width, batch_first=True)
        self.fuse = nn.Sequential(nn.Linear(2 * width + 4, width), nn.SiLU())
        self.initial_velocity = nn.Sequential(nn.Linear(width + 3, width), nn.SiLU(), nn.Linear(width, 3))
        self.acceleration = nn.Sequential(nn.Linear(width + 57, width), nn.SiLU(), nn.Linear(width, 3))
        self.memory = nn.GRUCell(31, width)

    def encode(self, neighborhoods, visual, queries, ages):
        b, t, n = neighborhoods.shape[:3]
        neighbors = self.local(neighborhoods)
        valid = neighborhoods[..., 4:5]
        neighbors = neighbors.masked_fill(valid < .5, -1e4).amax(3)
        neighbors = torch.where(valid.sum(3) > 0, neighbors, 0)
        local = torch.cat((neighbors, queries[:, None].expand(-1, t, -1, -1),
                           ages[:, None, :, None].expand(-1, t, -1, -1)), dim=-1)
        _, lidar_memory = self.lidar_history(local.permute(0, 2, 1, 3).reshape(b * n, t, -1))
        _, visual_memory = self.visual_history(visual.permute(0, 2, 1, 3).reshape(b * n, t, -1))
        return self.fuse(torch.cat((lidar_memory[0].reshape(b, n, -1), visual_memory[0].reshape(b, n, -1),
                                    queries, ages[..., None]), dim=-1))


class CoupledWorkbenchDynamics(nn.Module):
    def __init__(self, config: WorkbenchModelConfig = WorkbenchModelConfig()):
        super().__init__()
        self.config = config
        self.vision = RGBDEncoder(config.visual_channels)
        self.kinematics = PandaKinematics(surface_geometry=config.robot_surface)
        self.system = ArticulatedSystemModel(config.width, config.visual_channels)
        self.environment = MultimodalEnvironmentModel(config.width, config.visual_channels)
        if config.contact_integration:
            self.system.interval_velocity = nn.Sequential(nn.Linear(3 * config.width + 25, config.width), nn.SiLU(), nn.Linear(config.width, 9))
            self.environment.interval_velocity = nn.Sequential(nn.Linear(config.width + 57, config.width), nn.SiLU(), nn.Linear(config.width, 3))
            for head in (self.system.interval_velocity[-1], self.environment.interval_velocity[-1]):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
        if config.motion_features:
            self.motion_encoder = nn.Sequential(nn.Linear(6, config.width), nn.SiLU(), nn.Linear(config.width, config.width))
        if config.interaction_graph:
            from .workbench_interactions import TemporalSurfaceEncoder, GeometricInteraction
            self.temporal = TemporalSurfaceEncoder(config.width, config.period_s)
            self.interaction = GeometricInteraction(config.width, surface_contacts=config.robot_surface)
            self.temporal_fuse = nn.Sequential(nn.Linear(2 * config.width, config.width), nn.SiLU())
            self.initial_offset = nn.Sequential(nn.Linear(config.width + 7, config.width), nn.SiLU(), nn.Linear(config.width, 3))
        if config.aligned_history:
            from .workbench_interactions import AlignedSurfaceMotion
            self.aligned = AlignedSurfaceMotion(config.period_s, sequence=config.aligned_sequence, time_aware=config.time_aware_motion)
            observed_width = 12 + (8*config.history if config.aligned_sequence else 0)
            self.aligned_encoder = nn.Sequential(nn.Linear(observed_width, config.width), nn.SiLU(), nn.Linear(config.width, config.width))
            self.aligned_state = nn.Sequential(nn.Linear(config.width+observed_width, config.width), nn.SiLU(), nn.Linear(config.width, 6))
            for head in (self.aligned_encoder[-1], self.aligned_state[-1]):
                nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)

    def encode_initial_state(self, batch: dict[str, torch.Tensor]):
        """Estimate decision-time state solely from delivered sensor history."""
        joint, queries, actions = batch["joint_state"], batch["queries"], batch["actions"]
        b, count = queries.shape[:2]
        if joint.shape[1:] != (self.config.history, 18) or actions.shape[1:] != (self.config.horizon, 7):
            raise ValueError("sensor history or action horizon differs from model configuration")
        global_vision, local_vision = self.vision(*(batch[name] for name in (
            "rgb", "depth", "camera_pose", "camera_intrinsic", "camera_age", "camera_valid", "queries")))
        point_memory = self.environment.encode(batch["neighborhoods"], local_vision, queries, batch["query_age"])
        if self.config.motion_features:
            point_memory = point_memory + self.motion_encoder(batch["visual_motion"])
        if self.config.interaction_graph:
            temporal = self.temporal(queries, batch["temporal_support"], batch["point_valid"])
            point_memory = self.temporal_fuse(torch.cat((point_memory, temporal), dim=-1))
            point_memory = self.interaction(point_memory, queries, torch.zeros_like(queries), batch["point_valid"])
        if self.config.aligned_history:
            observed_motion = self.aligned(queries, batch['query_age'], batch['temporal_support'], batch['point_valid'])
            point_memory = point_memory + self.aligned_encoder(observed_motion)
        initial_velocity = self.environment.initial_velocity(torch.cat((point_memory, queries), dim=-1))
        if self.config.interaction_graph:
            initial_velocity = initial_velocity * 2.
        if self.config.motion_features:
            # A noisy observed velocity prior; neural residual and neural
            # future accelerations remain learned, including contact changes.
            initial_velocity = initial_velocity + batch["visual_motion"][..., :3] * batch["visual_motion"][..., 3:4]
        velocity = initial_velocity
        points = queries + velocity * batch["query_age"][..., None]
        if self.config.interaction_graph:
            offset = self.initial_offset(torch.cat((point_memory, queries, velocity, batch["query_age"][..., None]), dim=-1))
            points = points + .15 * offset.tanh()
        if self.config.aligned_history:
            correction = self.aligned_state(torch.cat((point_memory, observed_motion),dim=-1))
            initial_velocity = initial_velocity + correction[...,:3]
            velocity = initial_velocity
            points = points + correction[...,:3]*batch['query_age'][...,None] + .1*correction[...,3:].tanh()
        initial_points = points
        past = torch.cat((actions.new_zeros(b, 1, 7), batch["past_actions"]), dim=1)
        _, system_memory = self.system.history(torch.cat((joint, batch["encoder_age"][..., None], past, global_vision), dim=-1))
        system_memory = system_memory[0]
        return dict(point_memory=point_memory, system_memory=system_memory,
                    state=joint[:, -1], points=initial_points, velocity=initial_velocity)

    def forward(self, batch: dict[str, torch.Tensor]):
        return self.rollout(batch, **self.encode_initial_state(batch))

    def rollout(self, batch, point_memory, system_memory, state, points, velocity):
        """Learned coupled rollout, also separable for offline initialization diagnosis.

        Normal inference always calls encode_initial_state; this method never
        looks up labels. Diagnostic interventions must be identified as oracle
        initialization and must not be reported as sensor prediction results.
        """
        actions = batch["actions"]
        b, count = points.shape[:2]
        initial_points, initial_velocity = points, velocity
        dt = self.config.period_s
        joints, surfaces, velocities, endpoint_velocities, link_predictions, accelerations = [], [], [], [], [], []
        velocity_changes, joint_interval_velocities = [], []
        links, rotations = self.kinematics(state[:, :9])
        robot_points = self.kinematics.surface(links, rotations) if self.config.robot_surface else links
        for action in actions.unbind(1):
            context = masked_summary(point_memory, batch["point_valid"])
            system_features = torch.cat((system_memory, context, state, action), dim=-1)
            acceleration = self.system.acceleration(system_features)
            next_speed = state[:, 9:] + dt * acceleration
            joint_interval_velocity = (state[:, 9:] + next_speed) / 2
            if self.config.contact_integration:
                joint_interval_velocity = joint_interval_velocity + self.system.interval_velocity(system_features)
            next_q = state[:, :9] + dt * joint_interval_velocity
            next_state = torch.cat((next_q, next_speed), dim=-1)
            next_links, next_rotations = self.kinematics(next_q)
            next_robot_points = self.kinematics.surface(next_links, next_rotations) if self.config.robot_surface else next_links
            if self.config.interaction_graph:
                point_memory = self.interaction(point_memory, points, velocity, batch["point_valid"], robot_points, next_robot_points, dt)
            shared = torch.cat((state, next_state, action), dim=-1)[:, None].expand(-1, count, -1)
            # Explicit spatial association uses known kinematics, rather than
            # asking the learned dynamics to rediscover the robot's link chain.
            relation = torch.cat((points - links[:, None, self.kinematics.eef_index],
                                  points - next_links[:, None, self.kinematics.eef_index],
                                  torch.cdist(points, robot_points).amin(-1, keepdim=True),
                                  torch.cdist(points, next_robot_points).amin(-1, keepdim=True)), dim=-1)
            environment_features = torch.cat((point_memory, points, velocity, shared, relation), dim=-1)
            acceleration = self.environment.acceleration(environment_features)
            if self.config.interaction_graph:
                acceleration = acceleration * 10.
            next_velocity = velocity + dt * acceleration
            accelerations.append(acceleration)
            interval_velocity = (velocity + next_velocity) / 2
            if self.config.contact_integration:
                interval_velocity = interval_velocity + self.environment.interval_velocity(environment_features)
            next_points = points + dt * interval_velocity
            memory_input = torch.cat((next_points, next_velocity,
                                      next_state[:, None].expand(-1, count, -1), action[:, None].expand(-1, count, -1)), dim=-1)
            point_memory = self.environment.memory(memory_input.reshape(b * count, -1), point_memory.reshape(b * count, -1)).reshape(b, count, -1)
            system_memory = self.system.memory(torch.cat((next_state, action), dim=-1), system_memory)
            velocities.append(interval_velocity)
            velocity_changes.append(next_velocity - velocity)
            joint_interval_velocities.append(joint_interval_velocity)
            endpoint_velocities.append(next_velocity)
            link_predictions.append(next_links)
            state, points, velocity = next_state, next_points, next_velocity
            links = next_links
            robot_points = next_robot_points
            joints.append(state)
            surfaces.append(points)
        return dict(joint=torch.stack(joints, 1), points=torch.stack(surfaces, 1),
                    velocity=torch.stack(velocities, 1), endpoint_velocity=torch.stack(endpoint_velocities, 1),
                    links=torch.stack(link_predictions, 1), initial_velocity=initial_velocity,
                    initial_points=initial_points, acceleration=torch.stack(accelerations, 1),
                    velocity_change=torch.stack(velocity_changes, 1), joint_interval_velocity=torch.stack(joint_interval_velocities, 1))


def workbench_loss(prediction, batch):
    """Motion-weighted regression, separately from safety or calibration metrics."""
    mask = batch["supervision_mask"] * batch["point_valid"][:, None]
    weight = mask * (1 + 5 * batch["target_velocity"].norm(dim=-1).clamp(max=3))
    point = ((prediction["points"] - batch["target_points"]).square().sum(-1) * weight).sum() / weight.sum().clamp(min=1)
    velocity = ((prediction["velocity"] - batch["target_velocity"]).square().sum(-1) * weight).sum() / weight.sum().clamp(min=1)
    joint = (prediction["joint"][..., :9] - batch["target_joint"][..., :9]).square().mean()
    speed = (prediction["joint"][..., 9:] - batch["target_joint"][..., 9:]).square().mean()
    return 5 * joint + .1 * speed + point + .05 * velocity
