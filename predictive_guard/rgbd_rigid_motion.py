"""Estimate short rigid surface motion from already delivered RGB-D frames."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from .markov_observation import normalized_color
from .workbench_geometry import depth_points


def register_surface(source, target):
    """Align two partially visible surfaces with trimmed nearest-neighbor fits."""
    origin = np.median(source, axis=0)
    translation = np.median(target, axis=0) - origin
    rotation = np.eye(3)
    tree = cKDTree(target)
    previous_matches = None
    for _ in range(14):
        predicted = (source - origin) @ rotation.T + origin + translation
        distance, indices = tree.query(predicted)
        keep = distance <= min(.035, np.quantile(distance, .85))
        if keep.sum() < 20:
            return None
        matches = np.where(keep, indices, -1)
        if np.array_equal(previous_matches, matches):
            break
        previous_matches = matches
        before, after = source[keep] - origin, target[indices[keep]] - origin
        left, _, right = np.linalg.svd((before - before.mean(0)).T @ (after - after.mean(0)))
        right[-1] *= np.linalg.det(left @ right)
        rotation = (left @ right).T
        translation = after.mean(0) - before.mean(0) @ rotation.T
    distance = tree.query((source - origin) @ rotation.T + origin + translation)[0]
    if np.median(distance) > .012 or np.quantile(distance, .8) > .028:
        return None
    return origin, translation, Rotation.from_matrix(rotation).as_rotvec()


def fit_rigid_motion(frames, times, center, speed, color, recent=False, gravity_compensated=True, short_pair=False):
    gravity = np.array([0., 0., -9.81 if gravity_compensated else 0.])
    clouds = []
    for (points, colors), time in zip(frames, times):
        predicted = center + speed * time + .5 * gravity * time**2
        select = (np.linalg.norm(colors - color, axis=-1) < .05)
        select &= np.linalg.norm(points - predicted, axis=-1) < .235
        clouds.append(points[select])
    if len(clouds[-1]) < 25:
        return None
    if short_pair:
        previous, latest = clouds[-2:]
        dt = times[-2] - times[-1]
        if len(previous) < 25 or not -.025 <= dt <= -.012:
            return None
        backward = register_surface(latest, previous)
        forward = register_surface(previous, latest)
        if backward is None or forward is None:
            return None
        origin, translation, rotation = backward
        reverse_origin, reverse_translation, reverse_rotation = forward
        past_center = origin + translation + Rotation.from_rotvec(rotation).apply(center - origin)
        round_trip = reverse_origin + reverse_translation + Rotation.from_rotvec(reverse_rotation).apply(past_center - reverse_origin)
        if np.linalg.norm(round_trip - center) > .008 or np.linalg.norm(rotation + reverse_rotation) > .10:
            return None
        velocity = (past_center - center) / dt
        angular = rotation / dt
        if np.linalg.norm(velocity - speed) > 3.8 or np.linalg.norm(angular) > 8.:
            return None
        return velocity, angular, latest
    spin, linear, lags = [], [], []
    for points, time in zip(clouds[:-1], times[:-1]):
        dt = time - times[-1]
        if len(points) < 25 or dt > (-.012 if recent else -.035):
            continue
        aligned = register_surface(clouds[-1], points)
        if aligned is None:
            continue
        origin, translation, rotation = aligned
        rate = rotation / dt
        velocity = translation / dt - .5 * gravity * (time + times[-1])
        if np.linalg.norm(rate) > (28. if recent else 9.) or np.linalg.norm(velocity - speed) > (3.8 if recent else 1.25):
            continue
        linear.append(velocity + np.cross(rate, center - origin))
        spin.append(rate)
        lags.append(-dt)
    if len(lags) < 2 or np.max(np.linalg.norm(spin - np.median(spin, axis=0), axis=-1)) > (6. if recent else 2.25):
        return None
    if recent and np.max(np.linalg.norm(linear - np.median(linear, axis=0), axis=-1)) > .65:
        return None
    return np.average(linear, axis=0, weights=lags), np.average(spin, axis=0, weights=lags), clouds[-1]


def align_capture(points, age, center, velocity, angular, normal_acceleration=-9.81):
    gravity = np.array([0., 0., normal_acceleration])
    center_at_capture = center - age * velocity + .5 * age**2 * gravity
    return center + Rotation.from_rotvec(age * angular).apply(points - center_at_capture)


def extend_geometry(geometry, landmarks):
    """Include dense observed surface points in the contact calculation only."""
    if not landmarks:
        return geometry
    ids = np.concatenate([np.full(len(points), index) for index, points in landmarks])
    extension = {key: geometry[key][:, ids] for key in ('position', 'valid', 'labels', 'center', 'linear', 'spin')}
    extension['position'] = geometry['position'].new_tensor(np.concatenate([points for _, points in landmarks]))[None]
    return dict(geometry, **{key: torch.cat((geometry[key], value), dim=1) for key, value in extension.items()})


def registered_geometry(geometry, observation, inputs, period_s, near_support=False, allow_descending=False,
                        *, appearance_masks=None, short_pair=False):
    """Update only observable airborne components with a compatible RGB-D fit."""
    if not geometry['active'].any():
        return geometry, geometry, geometry['position'], torch.zeros_like(geometry['active']), []
    positions = geometry['position'][0].numpy()
    velocities = geometry['linear'][0].numpy()
    colors = observation[0, :, 9:12].numpy()
    active = geometry['active'][0].numpy()
    eligible = geometry['valid'][0].numpy() > .5
    if not near_support:
        eligible &= velocities[:, 2] < -.45
    view_frames = [[], []]
    rgb_frames = [[], []]
    for frame in range(len(inputs['depth'])):
        xyz, references = depth_points(inputs['depth'][frame], inputs['camera_pose'][frame],
                                       inputs['camera_intrinsic'][frame], frame, stride=1)
        rgb = inputs['rgb'][frame][references[:, 0], references[:, 2], references[:, 3]] / 255.
        for view, history in enumerate(view_frames):
            match = (references[:, 0] == view) & (inputs['camera_valid'][frame, view] > .5)
            history.append((xyz[match], normalized_color(rgb[match])))
            if appearance_masks is not None:
                selected = references[match]
                confident = appearance_masks[frame, view, selected[:, 2], selected[:, 3]]
                frame_points, frame_colors = history[-1]
                rgb_frames[view].append((frame_points[confident], frame_colors[confident]))
    offsets = inputs.get('camera_history_offsets', period_s * np.arange(len(inputs['depth']) - 1, -1, -1))
    times = -np.asarray(offsets)[:, None] - inputs['camera_age']
    spin, linear = geometry['spin'].clone(), geometry['linear'].clone()
    shared_center = geometry['center'].clone()
    shared_linear = linear.clone()
    shared_labels = geometry['labels'].clone()
    anchor = geometry['position'].clone()
    landmarks = []
    accepted = np.zeros(len(positions), dtype=bool)
    pending = active.copy()
    while pending.any():
        seed = np.flatnonzero(pending)[0]
        group = eligible & ~accepted & (np.linalg.norm(positions - positions[seed], axis=-1) < .28)
        group &= np.linalg.norm(colors - colors[seed], axis=-1) < .055
        pending[group] = False
        pending[seed] = False
        if group.sum() < 6:
            continue
        center = np.mean(positions[group], axis=0)
        speed = np.median(velocities[group], axis=0)
        color = np.median(colors[group], axis=0)
        for view, frames in enumerate(view_frames):
            fitted = None
            if appearance_masks is not None:
                fitted = fit_rigid_motion(rgb_frames[view], times[:, view], center, speed, color,
                                          recent=near_support, gravity_compensated=not near_support)
            if fitted is None and short_pair:
                fitted = fit_rigid_motion(rgb_frames[view], times[:, view], center, speed, color,
                                          recent=True, gravity_compensated=False, short_pair=True)
            if fitted is None and not short_pair:
                fitted = fit_rigid_motion(frames, times[:, view], center, speed, color, recent=near_support,
                                          gravity_compensated=not near_support)
            if fitted is None:
                continue
            velocity, angular, surface = fitted
            acceleration = 0. if near_support else -9.81
            if near_support:
                if np.linalg.norm(velocity) < .15 or velocity[2] > 1.8 or np.linalg.norm(angular) > 8.:
                    continue
                if velocity[2] < -1.8:
                    if not allow_descending:
                        continue
                    velocity = velocity + np.array([0., 0., .5 * 9.81 * (times[0, view] + times[-1, view])])
                    acceleration = -9.81
            age = observation[0, group, 13].numpy()[:, None]
            raw = observation[0, group, 15:18].numpy()
            projected = align_capture(raw, age, center, velocity, angular, acceleration)
            surface_now = align_capture(surface, -times[-1, view], center, velocity, angular, acceleration)
            if near_support:
                normal = geometry['normal'][0, 0].numpy()
                offset = float(geometry['plane_offset'][0, 0])
                if acceleration < 0. and np.min(projected @ normal + offset) < -.008:
                    continue
                consistent = (age[:, 0] <= .1) & (cKDTree(surface_now).query(projected)[0] < .04)
                members = np.flatnonzero(group)[consistent]
                if len(members) < 6 or seed not in members:
                    continue
                group = np.zeros_like(group)
                group[members] = True
                projected = projected[consistent]
            offset = geometry['center'][0, group].numpy() - center
            linear[0, group] = torch.as_tensor(velocity + np.cross(angular, offset), dtype=linear.dtype)
            spin[0, group] = torch.as_tensor(angular, dtype=spin.dtype)
            shared_center[0, group] = torch.as_tensor(center, dtype=linear.dtype)
            shared_linear[0, group] = torch.as_tensor(velocity, dtype=linear.dtype)
            shared_labels[0, group] = len(positions) + seed
            anchor[0, group] = torch.as_tensor(projected, dtype=anchor.dtype)
            _, unique = np.unique(np.floor(surface / .025).astype(int), axis=0, return_index=True)
            landmarks.append((seed, surface_now[unique]))
            accepted |= group
            break
    assigned = shared_labels >= 0
    _, remapped = torch.unique(shared_labels[assigned], return_inverse=True)
    shared_labels[assigned] = remapped.to(shared_labels.dtype)
    common = dict(geometry, center=shared_center, linear=shared_linear, spin=spin, labels=shared_labels)
    return dict(geometry, linear=linear, spin=spin), common, anchor, torch.from_numpy(accepted)[None], landmarks
