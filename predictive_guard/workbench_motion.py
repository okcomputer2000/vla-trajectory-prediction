"""Causal RGB-D scene-flow features from delivered frames, without identities.

DIS optical flow estimates image correspondence. Metric depth and calibrated
camera poses convert it to a noisy base-frame velocity measurement. This is
an observed-motion feature, not a future constant-velocity prediction.
"""

import cv2
import numpy as np


def rgbd_motion(inputs):
    cv2.setNumThreads(1)
    queries = inputs["queries"]
    count = len(queries)
    proposals, weights, ages = [], [], []
    for view in range(inputs["depth"].shape[1]):
        if not np.all(inputs["camera_valid"][-2:, view]):
            continue
        old_rgb, new_rgb = inputs["rgb"][-2:, view]
        old_gray = cv2.cvtColor(old_rgb, cv2.COLOR_RGB2GRAY)
        new_gray = cv2.cvtColor(new_rgb, cv2.COLOR_RGB2GRAY)
        flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        backward = flow.calc(new_gray, old_gray, None)
        forward = flow.calc(old_gray, new_gray, None)
        old_pose, new_pose = inputs["camera_pose"][-2:, view]
        old_k, new_k = inputs["camera_intrinsic"][-2:, view]
        optical = (queries - new_pose[:3, 3]) @ new_pose[:3, :3]
        pixels = optical @ new_k.T
        uv = pixels[:, :2] / np.maximum(optical[:, 2:3], 1e-6)
        height, width = new_gray.shape
        new_uv = np.rint(uv).astype(int)
        inside = (optical[:, 2] > .05) & (new_uv[:, 0] >= 0) & (new_uv[:, 0] < width) & (new_uv[:, 1] >= 0) & (new_uv[:, 1] < height)
        new_uv = np.clip(new_uv, [0, 0], [width-1, height-1])
        back = backward[new_uv[:, 1], new_uv[:, 0]]
        old_uv = np.rint(new_uv + back).astype(int)
        inside &= (old_uv[:, 0] >= 0) & (old_uv[:, 0] < width) & (old_uv[:, 1] >= 0) & (old_uv[:, 1] < height)
        old_uv = np.clip(old_uv, [0, 0], [width-1, height-1])
        consistency = np.linalg.norm(back + forward[old_uv[:, 1], old_uv[:, 0]], axis=-1)
        new_depth = inputs["depth"][-1, view, new_uv[:, 1], new_uv[:, 0]]
        old_depth = inputs["depth"][-2, view, old_uv[:, 1], old_uv[:, 0]]
        dt = .05 + inputs["camera_age"][-2, view] - inputs["camera_age"][-1, view]
        good = inside & (new_depth > .05) & (old_depth > .05) & (np.abs(new_depth-optical[:, 2]) < .015) & (consistency < 2.) & (dt > .01)
        def backproject(uv, depth, intrinsic, pose):
            xyz = np.column_stack((uv, np.ones(count))) @ np.linalg.inv(intrinsic).T
            return (xyz * depth[:, None]) @ pose[:3, :3].T + pose[:3, 3]
        new_xyz = backproject(new_uv, new_depth, new_k, new_pose)
        old_xyz = backproject(old_uv, old_depth, old_k, old_pose)
        velocity = (new_xyz-old_xyz)/max(float(dt), .01)
        good &= np.linalg.norm(velocity, axis=-1) < 6.
        proposals.append(np.where(good[:, None], velocity, 0))
        weights.append(good.astype(float)*np.exp(-consistency))
        ages.append(np.full(count, inputs["camera_age"][-1, view]))
    if not proposals:
        return np.zeros((count, 6), dtype=np.float32)
    proposals, weights, ages = np.array(proposals), np.array(weights), np.array(ages)
    total = weights.sum(0)
    velocity = (proposals*weights[..., None]).sum(0)/np.maximum(total[:, None], 1e-6)
    spread = (np.linalg.norm(proposals-velocity[None], axis=-1)*weights).sum(0)/np.maximum(total, 1e-6)
    age = (ages*weights).sum(0)/np.maximum(total, 1e-6)
    return np.column_stack((velocity, np.minimum(total, 1), spread, age)).astype(np.float32)
