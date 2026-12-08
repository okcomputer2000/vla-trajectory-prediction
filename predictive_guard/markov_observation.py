"""Metric Markov-state estimates from delivered RGB-D and LiDAR queries."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .workbench_geometry import depth_points


@dataclass(frozen=True)
class ObservationConfig:
    period_s: float = .05
    color_radius: float = .065
    spatial_radius_m: float = .42
    minimum_patch_points: int = 6
    registration_iterations: int = 5
    balanced_views: bool = False
    patch_features: bool = False


def normalized_color(rgb):
    rgb = np.asarray(rgb, dtype=float)
    return rgb / np.maximum(rgb.sum(-1, keepdims=True), .05)


def rigid_registration(source, target, iterations=5):
    rotation = np.eye(3)
    translation = np.median(target, axis=0) - np.median(source, axis=0)
    tree = cKDTree(target)
    residual = .1
    for iteration in range(iterations):
        moved = source @ rotation.T + translation
        distance, indices = tree.query(moved)
        cutoff = min(.06, max(.008, float(np.percentile(distance, 80))))
        selected = distance <= cutoff
        if selected.sum() < 6:
            break
        left, right = source[selected], target[indices[selected]]
        left_mean, right_mean = left.mean(0), right.mean(0)
        left_vectors, singular, right_vectors = np.linalg.svd((left-left_mean).T @ (right-right_mean))
        adjustment = np.eye(3)
        adjustment[-1, -1] = np.linalg.det(right_vectors.T @ left_vectors.T)
        rotation = right_vectors.T @ adjustment @ left_vectors.T
        translation = right_mean - rotation @ left_mean
        residual = float(np.median(np.linalg.norm(left @ rotation.T + translation-right, axis=1)))
    return rotation, translation, residual


def estimate_state(inputs, config=ObservationConfig()):
    required = ('rgb', 'depth', 'camera_pose', 'camera_intrinsic', 'camera_age', 'camera_valid',
                'queries', 'query_age', 'point_valid', 'joint_state')
    if any(name not in inputs for name in required):
        raise ValueError('delivered calibrated sensors required')
    queries = np.asarray(inputs['queries'], dtype=float)
    count = len(queries)
    history = len(inputs['depth'])
    frames, colors, ages, views = [], [], [], []
    for frame in range(history):
        xyz, references = depth_points(inputs['depth'][frame], inputs['camera_pose'][frame],
                                       inputs['camera_intrinsic'][frame], frame, stride=1)
        rgb = inputs['rgb'][frame][references[:, 0], references[:, 2], references[:, 3]].astype(float)
        if rgb.max(initial=0) > 1.:
            rgb /= 255.
        delivered = inputs['camera_valid'][frame][references[:, 0]] > .5
        selected = delivered & np.all((xyz > [-.1, -.8, -.5]) & (xyz < [1.5, .8, 1.5]), axis=1)
        frames.append(xyz[selected])
        colors.append(normalized_color(rgb[selected]))
        ages.append((history-1-frame)*config.period_s + inputs['camera_age'][frame][references[selected, 0]])
        views.append(references[selected,0])
    features = np.zeros((count, 155 if config.patch_features else 43), dtype=np.float32)
    features[:, :3] = queries
    features[:, 14] = .1
    features[:, 13] = inputs['query_age']
    trees = [cKDTree(frame) for frame in frames]
    color_trees = [cKDTree(color) for color in colors]
    candidates = np.stack([tree.query(queries)[0] + .5*np.abs(np.median(age)-inputs['query_age'])
                           for tree, age in zip(trees, ages)], axis=1)
    reference_frames = candidates.argmin(1)
    cache = {}
    for point in range(count):
        if not inputs['point_valid'][point]:
            continue
        reference_frame = reference_frames[point]
        distance, index = trees[reference_frame].query(queries[point])
        if distance > .045:
            continue
        chroma = colors[reference_frame][index]
        key = (reference_frame, *np.rint(chroma/.035).astype(int), *np.floor(queries[point]/.4).astype(int))
        if key not in cache:
            patches, patch_ages, descriptors = [], [], []
            for xyz, color, age, view, color_tree in zip(frames, colors, ages, views, color_trees):
                candidates = np.array(color_tree.query_ball_point(chroma,config.color_radius),dtype=int)
                candidates = candidates[np.linalg.norm(xyz[candidates]-queries[point],axis=1)<config.spatial_radius_m]
                patch = xyz[candidates]
                descriptor = []
                for camera in range(2):
                    region = xyz[candidates[view[candidates]==camera]]
                    if len(region)>=3:
                        center = np.median(region,axis=0)
                        extent = np.percentile(region,95,axis=0)-np.percentile(region,5,axis=0)
                        covariance = np.cov(region.T)
                        descriptor.extend(np.r_[(center-queries[point])/.3,extent/.3,
                            covariance[np.triu_indices(3)]/.03,1.,min(len(region),1000)/1000].tolist())
                    else:
                        descriptor.extend([0.]*14)
                descriptors.append(descriptor)
                if config.balanced_views and len(patch):
                    _, unique = np.unique(np.floor(patch/.008).astype(int),axis=0,return_index=True)
                    patch = patch[np.sort(unique)]
                if len(patch) > 512:
                    patch = patch[np.linspace(0, len(patch)-1, 512, dtype=int)]
                patches.append(patch)
                patch_ages.append(float(np.median(age[candidates])) if len(candidates) else np.nan)
            reference = patches[reference_frame]
            transforms = []
            for patch in patches:
                if min(len(reference), len(patch)) >= config.minimum_patch_points:
                    transforms.append(rigid_registration(reference, patch, config.registration_iterations))
                else:
                    transforms.append(None)
            cache[key] = patches, np.array(patch_ages), transforms, np.array(descriptors)
        patches, patch_ages, transforms, descriptors = cache[key]
        if config.patch_features:
            features[point,43:] = descriptors.reshape(-1)
        usable = np.array([transform is not None for transform in transforms])
        usable &= np.isfinite(patch_ages)
        if usable.sum() < 2:
            continue
        trajectory = np.array([queries[point] @ transform[0].T + transform[1] if transform is not None else queries[point]
                               for transform in transforms])
        times = -patch_ages[usable]
        order = np.argsort(times)
        times, position = times[order], trajectory[usable][order]
        unique = np.r_[True, np.diff(times) > .001]
        times, position = times[unique], position[unique]
        if len(times) < 2:
            continue
        degree = min(2, len(times)-1)
        coefficients = np.polynomial.polynomial.polyfit(times, position, degree)
        velocity = coefficients[1]
        acceleration = 2*coefficients[2] if degree == 2 else np.zeros(3)
        estimated = coefficients[0]
        fitted = np.polynomial.polynomial.polyval(times, coefficients).T
        residual = float(np.sqrt(np.mean((fitted-position)**2)))
        if np.linalg.norm(velocity) > 8 or np.linalg.norm(acceleration) > 80:
            velocity = (position[-1]-position[-2])/(times[-1]-times[-2])
            acceleration = np.zeros(3)
            estimated = position[-1]-times[-1]*velocity
            residual = max(residual, .05)
        sigma = min(.3, .003 + residual + max(0., -times[-1])*.08)
        latest = position[-1]
        features[point, :3] = estimated
        features[point, 3:6] = velocity
        features[point, 6:9] = acceleration
        features[point, 9:12] = chroma
        features[point, 12] = float(np.exp(-residual/.02))
        features[point, 14] = sigma
        features[point, 15:18] = latest
        features[point, 18] = -times[-1]
        features[point, 19] = float(np.linalg.norm(velocity))
        features[point, 20] = float(np.linalg.norm(acceleration))
        features[point, 21] = len(times)/history
        features[point, 22] = float(np.max(np.linalg.norm(patches[reference_frame]-np.median(patches[reference_frame], axis=0), axis=1)))
        raw = np.zeros((history, 5))
        raw[usable, :3] = trajectory[usable]-queries[point]
        raw[usable, 3] = -patch_ages[usable]
        raw[usable, 4] = 1.
        features[point, 23:43] = raw.reshape(-1)
    if not np.isfinite(features).all():
        raise ValueError('nonfinite sensor state')
    return features
