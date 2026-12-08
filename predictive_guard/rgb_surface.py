"""Local RGB appearance scores for the Panda falling surface."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class RGBSurfaceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.filters = nn.Sequential(nn.Conv2d(3, 16, 3), nn.SiLU(), nn.Conv2d(16, 12, 3),
                                     nn.SiLU(), nn.Conv2d(12, 1, 1))

    def forward(self, patches):
        return self.filters(patches.float() / 255. - .5)[:, 0]

    @torch.inference_mode()
    def scores(self, rgb):
        device = next(self.parameters()).device
        images = torch.as_tensor(np.ascontiguousarray(rgb), device=device).permute(0, 3, 1, 2)
        return self(F.pad(images, (2, 2, 2, 2), mode='replicate')).sigmoid().cpu().numpy()


def score_history(inputs, appearance):
    network, threshold = appearance
    images = inputs['rgb']
    scores = network.scores(images.reshape((-1, *images.shape[2:])))
    return scores.reshape(images.shape[:4]) >= threshold


def verified_rgb_queries(points, ages, inputs, masks):
    """Identify RGB-supported points at their capture time using measured depth."""
    matches = np.zeros(len(points), dtype=bool)
    for frame, view in np.argwhere(inputs['camera_valid'] > .5):
        indices = np.flatnonzero(~matches & (np.abs(ages - inputs['camera_age'][frame, view]) < .002))
        pose = inputs['camera_pose'][frame, view]
        optical = (points[indices] - pose[:3, 3]) @ pose[:3, :3]
        front = optical[:, 2] > .05
        projected = optical[front] @ inputs['camera_intrinsic'][frame, view].T
        pixels = np.rint(projected[:, :2] / projected[:, 2:]).astype(np.int64)
        depth = inputs['depth'][frame, view]
        inside = ((pixels >= 0) & (pixels < np.array(depth.shape[::-1]))).all(-1)
        col, row = pixels[inside].T
        measured = depth[row, col]
        consistent = (measured > 0.) & (np.abs(measured - projected[inside, 2]) < .025)
        matches[indices[front][inside]] |= masks[frame, view, row, col] & consistent
    return matches
