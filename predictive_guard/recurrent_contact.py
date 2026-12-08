"""A sensor-conditioned rigid-patch dynamics model for airborne motion."""

from dataclasses import dataclass

import torch
from torch import nn

from .markov_ballistic import support_ballistic
from .markov_models import patch_mean, patch_twist, rotate_vectors


def prepare_geometry(model, batch, state=None):
    if state is None:
        state = model.posterior(batch)
    position, velocity = state['position'], state['velocity']
    labels, valid = batch['patch_labels'], batch['point_valid']
    center, linear, spin = patch_twist(position, velocity, labels, valid)
    normal = batch['support_plane'][:, None, :3]
    plane_offset = batch['support_plane'][:, None, 3]
    confidence = batch['support_plane'][:, None, 4].expand_as(valid)
    gap = (position * normal).sum(-1) + plane_offset
    same = (labels[:, :, None] == labels[:, None, :]) & (labels[:, :, None] >= 0) & (valid[:, None] > .5)
    lowest = gap[:, None].masked_fill(~same, 10.).amin(-1)
    observation = batch['observation']
    patch = position - center
    sequence = torch.cat((observation[..., 23:43].unflatten(-1, (4, 5)),
                          observation[..., 43:155].unflatten(-1, (4, 28))), dim=-1)
    features = torch.cat((center, patch * 5., velocity / 4., linear / 4., spin / 5.,
                          state['acceleration'] / 15., observation[..., 3:6] / 4.,
                          observation[..., 6:9] / 15., observation[..., 12:14],
                          gap[..., None], lowest[..., None], confidence[..., None]), dim=-1)
    descent = (linear * normal).sum(-1)
    active = (confidence > .25) & (same.sum(-1) >= 4) & (valid > .5)
    active &= (lowest > .045) & (lowest < 1.2) & (descent < -.45)
    return dict(position=position, center=center, linear=linear, spin=spin, normal=normal, plane_offset=plane_offset,
                valid=valid, labels=labels, active=active, sequence=sequence, features=features), state


def patch_minimum(gap, geometry):
    batch, steps, points = gap.shape
    # Scatter the closest observed point per patch at every substep.
    # Invalid/padded queries stay out of all real patches.
    labels = geometry['labels'].long().masked_fill(geometry['valid'] < .5, -1) + 1
    groups = labels[:, None].expand(batch, steps, points)
    minima = gap.new_full((batch, steps, points + 1), 10.)
    minima.scatter_reduce_(2, groups, gap, reduce='amin', include_self=False)
    return minima.gather(2, groups)


def patch_support(positions, geometry):
    gap = (positions * geometry['normal'][:, None]).sum(-1) + geometry['plane_offset'][:, None]
    return patch_minimum(gap, geometry)


def support_impulse(rotated, spin, linear, at_impact, covered, geometry, friction):
    """Approximate the first normal impulse using the observed rigid surface."""
    labels, valid, normal = geometry['labels'], geometry['valid'], geometry['normal']
    signed = (at_impact * normal).sum(-1) + geometry['plane_offset']
    signed = signed.masked_fill(~covered, 10.)
    lowest = patch_minimum(signed[:, None], geometry).squeeze(1)
    touching = (signed <= lowest + .004) & (signed < .1)
    lever = patch_mean(rotated, labels, valid * touching)
    identity = torch.eye(3, dtype=rotated.dtype, device=rotated.device)
    inertia = rotated.square().sum(-1)[..., None, None] * identity - rotated[..., :, None] * rotated[..., None, :]
    inertia = patch_mean(inertia.flatten(-2), labels, valid).unflatten(-1, (3, 3))
    torque = torch.cross(lever, normal, dim=-1)
    inertia = inertia + .002 * identity
    angular_response = torch.linalg.solve(inertia, torque[..., None]).squeeze(-1)
    contact_velocity = linear + torch.cross(spin, lever, dim=-1)
    normal_speed = (contact_velocity * normal).sum(-1)
    inverse_mass = 1. + (angular_response * torque).sum(-1)
    impulse = (-normal_speed).clamp_min(0.) / inverse_mass
    tangent = linear - (linear * normal).sum(-1, keepdim=True) * normal
    spin = spin + impulse[..., None] * angular_response
    if friction > 0.:
        slip = tangent + torch.cross(spin, lever, dim=-1)
        slip = slip - (slip * normal).sum(-1, keepdim=True) * normal
        speed = slip.norm(dim=-1, keepdim=True)
        direction = -slip / speed.clamp_min(1e-6)
        torque = torch.cross(lever, direction, dim=-1)
        response = torch.linalg.solve(inertia, torque[..., None]).squeeze(-1)
        inverse_mass = 1. + (response * torque).sum(-1, keepdim=True)
        tangential_impulse = torch.minimum(speed / inverse_mass, friction * impulse[..., None])
        tangent = tangent + tangential_impulse * direction
        spin = spin + tangential_impulse * response
    return tangent, spin.clamp(-20., 20.)


@dataclass(frozen=True)
class ContactConfig:
    period_s: float = .05
    substeps: int = 4
    width: int = 40


class RecurrentContactDynamics(nn.Module):
    """Infer patch-level initial motion and integrate gravity and support contact."""

    def __init__(self, config=ContactConfig()):
        super().__init__()
        self.config = config
        self.history = nn.GRU(33, config.width, batch_first=True)
        self.parameters_head = nn.Sequential(nn.Linear(config.width + 29, config.width), nn.SiLU(),
                                             nn.Linear(config.width, 12))
        nn.init.zeros_(self.parameters_head[-1].weight)
        nn.init.zeros_(self.parameters_head[-1].bias)

    def forward(self, geometry, horizon, learned=True, support_filter=None, continue_after_impact=False,
                kinetic_friction=0.):
        p = geometry['position']
        if learned:
            history = self.history(geometry['sequence'].flatten(0, 1))[1][0].unflatten(0, p.shape[:2])
            raw = self.parameters_head(torch.cat((history, geometry['features']), dim=-1))
            raw = patch_mean(raw, geometry['labels'], geometry['valid']).tanh()
        else:
            raw = p.new_zeros((*p.shape[:2], 12))
        center = geometry['center'] + .025 * raw[..., :3]
        linear = geometry['linear'] + .55 * raw[..., 3:6]
        spin = (geometry['spin'] + 1.5 * raw[..., 6:9]).clamp(-8., 8.)
        gravity = p.new_tensor([0., 0., -9.81]) + 1.25 * raw[..., 9:10] * geometry['normal']
        contact_height = .018 * raw[..., 10]
        sliding = .04 * raw[..., 11].clamp_min(0.)
        offsets = p - geometry['center']

        def interpolate(seconds):
            return (center[:, None] + linear[:, None] * seconds + .5 * gravity[:, None] * seconds.square()
                    + rotate_vectors(offsets[:, None], spin[:, None] * seconds))

        dt = self.config.period_s / self.config.substeps
        steps = torch.arange(horizon * self.config.substeps + 1, dtype=p.dtype, device=p.device) * dt
        free = interpolate(steps[None, :, None, None])
        point_gap = (free * geometry['normal'][:, None]).sum(-1) + geometry['plane_offset'][:, None]
        point_gap = point_gap - contact_height[:, None]
        support = None
        if support_filter is not None:
            support = support_filter(free, point_gap, geometry)
            point_gap = point_gap.masked_fill(~support[:, None], 10.)
        gap = patch_minimum(point_gap, geometry)
        crossing = gap <= 0.
        impact = crossing.int().argmax(dim=1)
        current = gap.gather(1, impact[:, None]).squeeze(1)
        previous = gap.gather(1, (impact - 1).clamp_min(0)[:, None]).squeeze(1)
        fraction = (previous / (previous - current).clamp_min(1e-6)).clamp(0., 1.)
        impact_time = ((impact - 1).clamp_min(0) + fraction * (impact > 0)) * dt
        impact_time = torch.where(crossing.any(dim=1), impact_time, steps[-1] + dt)
        times = steps[self.config.substeps::self.config.substeps][None, :, None]
        moving_time = torch.minimum(times, impact_time[:, None])
        points = interpolate(moving_time[..., None])
        after = (times - impact_time[:, None]).clamp_min(0.)
        normal = geometry['normal']
        impact_velocity = linear + impact_time[..., None] * gravity
        if continue_after_impact:
            center_at_impact = center + linear * impact_time[..., None] + .5 * gravity * impact_time[..., None].square()
            rotated = rotate_vectors(offsets, spin * impact_time[..., None])
            tangent, contact_spin = support_impulse(rotated, spin, impact_velocity, center_at_impact + rotated,
                                                    (point_gap <= 0.).any(dim=1), geometry, kinetic_friction)
            translation_time = -.12 * torch.expm1(-after / .12)
            rotation_time = -.045 * torch.expm1(-after / .045)
            continued = center_at_impact[:, None] + rotate_vectors(rotated[:, None], contact_spin[:, None] * rotation_time[..., None])
            continued = continued + tangent[:, None] * translation_time[..., None]
            points = torch.where((after > 0.)[..., None], continued, points)
        else:
            tangent = impact_velocity - (impact_velocity * normal).sum(-1, keepdim=True) * normal
            slide_time = sliding[:, None] * (1. - torch.exp(-after / .05))
            points = points + slide_time[..., None] * tangent[:, None]
        floor_gap = patch_support(points, geometry)
        if support is not None:
            point_gap = (points * normal[:, None]).sum(-1) + geometry['plane_offset'][:, None]
            floor_gap = patch_minimum(point_gap.masked_fill(~support[:, None], 10.), geometry)
        before_contact = 0. if support_filter is not None else (-floor_gap).clamp_min(0.)
        correction = torch.where(times >= impact_time[:, None], contact_height[:, None] - floor_gap, before_contact)
        points = points + correction[..., None] * normal[:, None]
        initial = center + offsets
        interval_velocity = torch.diff(torch.cat((initial[:, None], points), dim=1), dim=1) / self.config.period_s
        return points, interval_velocity, initial


@torch.no_grad()
def baseline_forecast(model, batch):
    geometry, state = prepare_geometry(model, batch)
    baseline = model.rollout(batch, **state)
    points, _ = support_ballistic(batch, state['position'], state['velocity'], baseline['points'].shape[1],
                                  model.config.period_s, minimum_confidence=.25)
    physical = torch.where(geometry['active'][:, None, :, None], points, baseline['points'])
    return geometry, baseline, physical
