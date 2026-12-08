"""Versioned system/environment forecast with sensor-conditioned contact dynamics."""

import numpy as np
from scipy.spatial import cKDTree
import torch

from .markov_support import depth_support
from .recurrent_contact import prepare_geometry
from .rgb_surface import score_history, verified_rgb_queries
from .rgbd_rigid_motion import align_capture, registered_geometry
from .rigid_contact import ObservedSupport, rigid_rollout


CONTACT_PROTOCOL = 'panda-rgbd-lidar/rigid-contact-v25'


def prepare_contact(model, batch, camera_inputs, recover_points=False, recent_history=None, bridge_impact=False):
    observation = prepare_contact_observation(model, batch, camera_inputs, recover_points, recent_history, bridge_impact)
    return forecast_contact(model, batch, observation)


def prepare_contact_observation(model, batch, camera_inputs, recover_points=False, recent_history=None, bridge_impact=False,
                                *, appearance=None, recover_appearance=False, short_pair=False):
    """Compute the posterior and contact geometry for one delivered observation."""
    state = model.posterior(batch)
    plane, support = depth_support(*(camera_inputs[key][-1] for key in
                                    ('depth', 'camera_pose', 'camera_intrinsic', 'camera_valid')))
    if plane[4] <= .25:
        return state, plane, support, []
    support_plane = batch['observation'].new_tensor(plane[None])
    geometry, _ = prepare_geometry(model, dict(batch, support_plane=support_plane), state)
    cpu_geometry = {key: value.cpu() for key, value in geometry.items()}
    _, registered, anchor, accepted, landmarks = registered_geometry(
        cpu_geometry, batch['observation'].cpu(), camera_inputs, model.config.period_s)
    groups = registered_groups(registered, anchor, accepted)
    observation = batch['observation'].cpu()
    measured = observation[0].numpy()
    valid = batch['point_valid'][0].cpu().numpy() > .5
    if recover_points and groups:
        unassigned = np.flatnonzero(valid & ~accepted[0].numpy() & (measured[:, 13] <= .1))
        if len(unassigned):
            recover_visible_points(groups, landmarks, registered['labels'][0].numpy(), measured, unassigned)
    if recent_history is not None:
        remaining = valid.copy()
        for group in groups:
            remaining[group['indices']] = False
        distances = measured[:, 15:18] @ plane[:3] + plane[3]
        fresh_support = ObservedSupport(plane, support, .055).covered(measured[:, 15:18])
        motion = np.linalg.norm(measured[:, 3:6], axis=-1)
        near = remaining & fresh_support & (distances > -.025) & (distances < .15) & (motion > .40)
        near &= measured[:, 13] < .027
        appearance_masks = None
        if appearance is not None and not recover_appearance and near.any():
            appearance_masks = score_history(recent_history, appearance)
        geometry = dict(cpu_geometry, active=torch.from_numpy(near)[None],
                        valid=cpu_geometry['valid'] * torch.from_numpy(remaining)[None])
        _, registered, anchor, accepted, _ = registered_geometry(
            geometry, observation, recent_history, model.config.period_s, near_support=True,
            allow_descending=bridge_impact, appearance_masks=appearance_masks)
        groups.extend(registered_groups(registered, anchor, accepted, near_support=True))
        if recover_appearance and appearance is not None:
            proposed = remaining & ~accepted[0].numpy() & fresh_support & (distances > -.025) & (distances < .15)
            proposed &= (motion > .15) & (measured[:, 13] < .027)
            if np.count_nonzero(proposed) >= 6:
                masks = score_history(recent_history, appearance)
                proposed &= verified_rgb_queries(measured[:, 15:18], measured[:, 13], recent_history, masks)
                recovery = dict(cpu_geometry, active=torch.from_numpy(proposed)[None],
                                valid=cpu_geometry['valid'] * torch.from_numpy(proposed)[None])
                _, registered, anchor, accepted, _ = registered_geometry(
                    recovery, observation, recent_history, model.config.period_s, near_support=True,
                    allow_descending=bridge_impact, appearance_masks=masks, short_pair=short_pair)
                groups.extend(registered_groups(registered, anchor, accepted, near_support=True))
    return state, plane, support, groups


def forecast_contact(model, batch, observation):
    """Associate prepared sensor geometry with a candidate action rollout."""
    state, plane, support, groups = observation
    prediction = model.rollout(batch, **state)
    if groups:
        joints = torch.cat((batch['joint_state'][:, -1:, :9], prediction['joint'][..., :9]), dim=1)
        links, rotations = model.kinematics(joints)
        robot = model.kinematics.surface(links, rotations)[0].cpu().numpy()
        groups = [dict(group, robot=robot) for group in groups]
    return prediction, plane, support, groups


def registered_groups(geometry, anchor, accepted, near_support=False):
    groups = []
    accepted = accepted[0].numpy()
    labels = geometry['labels'][0].numpy()
    position = geometry['position'][0].numpy()
    for label in np.unique(labels[accepted]):
        indices = np.flatnonzero(accepted & (labels == label))
        index = indices[0]
        measured = anchor[0, indices].numpy()
        points = measured if near_support else position[indices]
        groups.append(dict(indices=indices, center=geometry['center'][0, index].numpy(), points=points,
                           measured_points=measured, contact_points=points, measured_contact_points=measured,
                           velocity=geometry['linear'][0, index].numpy(), spin=geometry['spin'][0, index].numpy(),
                           near_support=near_support))
    return groups


def recover_visible_points(groups, landmarks, labels, observation, unassigned):
    surfaces = {labels[seed]: (seed, surface) for seed, surface in landmarks}
    proposals, matches = [], []
    for group in groups:
        seed, surface = surfaces[labels[group['indices'][0]]]
        measured = align_capture(observation[unassigned, 15:18], observation[unassigned, 13:14],
                                 group['center'], group['velocity'], group['spin'])
        distance = cKDTree(surface).query(measured)[0]
        similar = np.linalg.norm(observation[unassigned, 9:12] - observation[seed, 9:12], axis=-1) < .035
        matches.append(similar & (distance < .038))
        proposals.append(measured)
    unique = np.sum(matches, axis=0) == 1
    for group, matched, measured in zip(groups, matches, proposals, strict=True):
        selected = matched & unique
        group['indices'] = np.concatenate((group['indices'], unassigned[selected]))
        group['measured_points'] = np.concatenate((group['measured_points'], measured[selected]))
        group['points'] = np.concatenate((group['points'], measured[selected]))


def rollout_observed_groups(plane, samples, groups, profile, period_s, horizon, anchor_weight=0.,
                            fixed_collision_geometry=False):
    """Predict observed rigid motion until action-conditioned fusion sets its cutoff."""
    if not groups:
        return []
    support = ObservedSupport(plane, samples, profile.coverage_radius_m)
    rollouts = []
    for group in groups:
        shape = (1. - anchor_weight) * group['points'] + anchor_weight * group['measured_points']
        contact_points = group['contact_points'] if fixed_collision_geometry else shape
        inertia_points = None
        first_impact_points = None
        if profile.collision_geometry == 'measured_fixed_inertia':
            inertia_points = contact_points
        if profile.collision_geometry in ('measured', 'measured_fixed_inertia'):
            contact_points = group['measured_contact_points']
        if profile.collision_geometry == 'measured_first_impact':
            first_impact_points = group['measured_contact_points']
        trajectory, velocity, events = rigid_rollout(group['center'], contact_points, group['velocity'], group['spin'],
                                                     support, period_s, horizon, profile, query_points=shape,
                                                     inertia_points=inertia_points, first_impact_points=first_impact_points)
        rollouts.append((shape, trajectory, velocity, events))
    return rollouts


def apply_contact(prepared, config, profile, anchor_weight=0., fixed_collision_geometry=False, diagnostics=None,
                  *, observed_rollouts=None):
    base, plane, samples, groups = prepared
    initial = base['initial_points']
    horizon = base['points'].shape[1]
    coverage = torch.zeros_like(base['points'][..., 0], dtype=torch.bool)
    applied = torch.zeros_like(coverage)
    result = dict(base, rigid_update=coverage, position_corrected=applied)
    if not groups:
        return result
    if observed_rollouts is None:
        observed_rollouts = rollout_observed_groups(plane, samples, groups, profile, config.period_s, horizon,
                                                    anchor_weight, fixed_collision_geometry)
    points = base['points'].clone()
    endpoints = base['endpoint_velocity'].clone()
    initial = initial.clone()
    initial_velocity = base['initial_velocity'].clone()
    for group, (shape, trajectory, velocity, events) in zip(groups, observed_rollouts, strict=True):
        indices = torch.as_tensor(group['indices'], dtype=torch.long, device=points.device)
        robot = group['robot']
        surface = np.concatenate((shape[None], trajectory))
        cutoff = robot_handoff_step(surface, robot, .025)
        fraction = 0.
        if (profile.fractional_handoff and cutoff < horizon
                and (not events or events[0] > (cutoff + 1) * config.period_s)):
            fraction = handoff_fraction(surface[cutoff:cutoff + 2], robot[cutoff:cutoff + 2], .025)
        if diagnostics is not None:
            diagnostics.append(dict(indices=group['indices'], cutoff=cutoff, fraction=fraction,
                                    support_events_s=[event for event in events if event < (cutoff + fraction) * config.period_s]))
        if cutoff == 0 and fraction == 0.:
            continue
        selected = points[0].index_select(1, indices)
        rigid = points.new_tensor(trajectory[:cutoff])
        physical_start = points.new_tensor(surface[cutoff])
        learned_start = selected[cutoff - 1] if cutoff else initial[0].index_select(0, indices)
        shift = physical_start - learned_start
        if fraction:
            physical_delta = points.new_tensor(surface[cutoff + 1] - surface[cutoff])
            shift = shift + fraction * (physical_delta - (selected[cutoff] - learned_start))
        remainder = selected[cutoff:] + shift
        points[0].index_copy_(1, indices, torch.cat((rigid, remainder), dim=0))
        endpoints[0, :cutoff].index_copy_(1, indices, endpoints.new_tensor(velocity[:cutoff]))
        coverage[0, :cutoff].index_fill_(1, indices, True)
        applied[0].index_fill_(1, indices, True)
        initial[0].index_copy_(0, indices, initial.new_tensor(shape))
        first_velocity = group['velocity'] + np.cross(group['spin'], shape - group['center'])
        initial_velocity[0].index_copy_(0, indices, initial_velocity.new_tensor(first_velocity))
    speed = torch.diff(torch.cat((initial[:, None], points), dim=1), dim=1) / config.period_s
    acceleration = torch.diff(torch.cat((initial_velocity[:, None], endpoints), dim=1), dim=1) / config.period_s
    result.update(initial_points=initial, initial_velocity=initial_velocity, points=points, endpoint_velocity=endpoints,
                  velocity=torch.where(applied[..., None], speed, base['velocity']),
                  acceleration=torch.where(coverage[..., None], acceleration, base['acceleration']))
    return result


def robot_handoff_step(surface, robot, radius):
    """Find the first close endpoint or midpoint of the original sampled sweep."""
    def near(points, links):
        distances, _ = cKDTree(links).query(points, distance_upper_bound=radius)
        return bool(np.any(distances < radius))

    if near(surface[0], robot[0]):
        return 0
    for step in range(len(surface) - 1):
        if near(surface[step + 1], robot[step + 1]):
            return step
        middle_surface = .5 * (surface[step] + surface[step + 1])
        middle_robot = .5 * (robot[step].astype(float) + robot[step + 1])
        if near(middle_surface, middle_robot):
            return step
    return len(surface) - 1


def handoff_fraction(surface, robot, radius):
    """First entry into the proximity radius for one linear handoff interval."""
    offset = surface[0, :, None] - robot[0, None, :]
    motion = (surface[1] - surface[0])[:, None] - (robot[1] - robot[0])[None]
    gap = np.einsum('...i,...i->...', offset, offset) - radius**2
    if np.any(gap <= 0.):
        return 0.
    speed_squared = np.einsum('...i,...i->...', motion, motion)
    slope = np.einsum('...i,...i->...', offset, motion)
    discriminant = slope**2 - speed_squared * gap
    approaching = (slope < 0.) & (discriminant > 0.)
    if not approaching.any():
        return 0.
    entry = float(np.min(gap[approaching] / (-slope[approaching] + np.sqrt(discriminant[approaching]))))
    return entry if entry <= 1. else 0.
