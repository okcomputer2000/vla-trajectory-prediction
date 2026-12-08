"""Sensor-only depth backprojection and geometry/motion-stratified queries."""

import numpy as np
from scipy.spatial import cKDTree


def depth_points(depth, poses, intrinsics, frame: int, stride: int = 2):
    points, references = [], []
    for view, image in enumerate(depth):
        rows, columns = np.mgrid[0:image.shape[0]:stride, 0:image.shape[1]:stride]
        z = image[rows, columns]
        valid = np.isfinite(z) & (z > 0)
        rows, columns, z = rows[valid], columns[valid], z[valid]
        pixels = np.column_stack((columns, rows, np.ones(len(z))))
        optical = (pixels @ np.linalg.inv(intrinsics[view]).T) * z[:, None]
        points.append(optical @ poses[view, :3, :3].T + poses[view, :3, 3])
        references.append(np.column_stack((np.full(len(z), view), np.full(len(z), frame), rows, columns)))
    return np.concatenate(points), np.concatenate(references).astype(int)


def depth_gap_returns(points, point_times, camera, now, max_age_s=.1, depth_tolerance_m=.02):
    """Keep fresh returns with no depth coverage in any delivered view."""
    if camera["available_at"] > now + 1e-8:
        raise ValueError("depth frame has not been delivered")
    age = now - point_times
    keep = np.isfinite(points).all(axis=1) & (age >= -1e-8) & (age <= max_age_s + 1e-8)
    offsets = np.array([-1, 0, 1])
    for image, pose, intrinsic in zip(camera["depth"], camera["camera_pose"], camera["camera_intrinsic"]):
        indices = np.flatnonzero(keep)
        optical = (points[indices] - pose[:3, 3]) @ pose[:3, :3]
        front = optical[:, 2] > 0
        indices, optical = indices[front], optical[front]
        pixels = optical @ intrinsic.T
        xy = pixels[:, :2] / pixels[:, 2:]
        height, width = image.shape
        inside = ((xy >= -.5) & (xy < np.array([width, height]) - .5)).all(axis=1)
        indices, optical = indices[inside], optical[inside]
        columns, rows = np.floor(xy[inside] + .5).astype(int).T
        columns = columns[:, None, None] + offsets[None, None, :]
        rows = rows[:, None, None] + offsets[None, :, None]
        valid = (rows >= 0) & (rows < height) & (columns >= 0) & (columns < width)
        depth = image[rows.clip(0, height - 1), columns.clip(0, width - 1)]
        covered = valid & np.isfinite(depth) & (depth > 0)
        covered &= depth >= optical[:, 2, None, None] - depth_tolerance_m
        keep[indices[covered.any(axis=(1, 2))]] = False
    return keep


def depth_first_queries(points, references, lower, upper, count, previous=None):
    """Reserve at most one eighth of samples for unobserved depth regions."""
    inside = ((points >= lower) & (points <= upper)).all(axis=1)
    depth = np.flatnonzero(inside & (references[:, 0] >= 0))
    lidar = np.flatnonzero(inside & (references[:, 0] < 0))
    gap_budget = min(count // 8, len(lidar))
    gap_selection = np.empty(0, dtype=int)
    if gap_budget:
        indices, valid = stratified_queries(points[lidar], lower, upper, gap_budget, previous)
        gap_selection = lidar[indices[valid]]
    depth_selection = np.empty(0, dtype=int)
    if len(depth):
        indices, valid = stratified_queries(points[depth], lower, upper, count - len(gap_selection), previous)
        depth_selection = depth[indices[valid]]
    selected = np.r_[depth_selection, gap_selection]
    if not len(selected):
        raise ValueError("no sensor surface in calibrated workspace")
    valid = np.arange(count) < len(selected)
    return np.pad(selected, (0, count - len(selected)), mode="edge"), valid


def stratified_queries(points, lower, upper, count, previous=None):
    """Select without IDs: uniform coverage, height above dominant support,
    and newly observed spatial change. Never use future displacement labels.
    """
    inside = np.all((points >= lower) & (points <= upper), axis=-1)
    candidates = np.flatnonzero(inside)
    if not len(candidates):
        raise ValueError("no sensor surface in calibrated workspace")
    _, unique = np.unique(np.floor(points[candidates] / .008).astype(int), axis=0, return_index=True)
    candidates = candidates[np.sort(unique)]
    xyz = points[candidates]
    bins, edges = np.histogram(xyz[:, 2], bins=np.arange(lower[2], upper[2] + .01, .01))
    support = (edges[np.argmax(bins)] + edges[np.argmax(bins) + 1]) / 2
    foreground = candidates[xyz[:, 2] > support + .015]
    if previous is not None and len(previous):
        change = cKDTree(previous).query(xyz)[0]
        changing = candidates[(change > .008) & (change < .25)]
    else:
        changing = np.empty(0, dtype=int)
    # Spatial ordering is independent of input order. Spread each quota across
    # all occupied voxels rather than selecting a contiguous camera patch.
    def spread(indices, quota):
        if not len(indices):
            return []
        cell = np.floor(points[indices] / .012).astype(int)
        order = np.lexsort((cell[:, 2], cell[:, 1], cell[:, 0]))
        return indices[order[np.linspace(0, len(order) - 1, min(quota, len(order)), dtype=int)]].tolist()
    selected = list(dict.fromkeys(spread(changing, count // 3) + spread(foreground, count // 3) + spread(candidates, count)))[:count]
    valid = np.arange(count) < len(selected)
    return np.pad(np.array(selected), (0, max(0, count - len(selected))), mode="edge")[:count], valid
