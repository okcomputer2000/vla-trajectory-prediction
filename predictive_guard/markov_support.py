"""Observed support-plane geometry; no map, simulator or semantic input."""

import numpy as np

from .workbench_geometry import depth_points


def depth_support(depth, poses, intrinsics, camera_valid):
    """Fit a support plane and return the measured points that cover it."""
    xyz, references = depth_points(depth, poses, intrinsics, frame=0, stride=2)
    valid = np.asarray(camera_valid)[references[:, 0]] > .5
    workspace = ((xyz >= [.35, -.4, -.2]) & (xyz <= [1.15, .4, .9])).all(-1)
    xyz = xyz[valid & workspace & np.isfinite(xyz).all(-1)]
    plane = estimate_support(xyz, np.ones(len(xyz)))
    points = xyz[abs(xyz @ plane[:3] + plane[3]) < .018]
    _, unique = np.unique(np.floor(points / .025).astype(int), axis=0, return_index=True)
    return plane, points[unique]


def estimate_support(points,valid):
    points=np.asarray(points)[np.asarray(valid)>.5]
    missing=np.array([0.,0.,1.,0.,0.],dtype=np.float32)
    if len(points)<20:
        return missing
    _,indices=np.unique(np.floor(points/.01).astype(int),axis=0,return_index=True)
    points=points[indices]
    bins=np.arange(float(points[:,2].min())-.01,float(points[:,2].max())+.02,.01)
    counts,edges=np.histogram(points[:,2],bins=bins)
    best=None
    for index in np.argsort(counts)[-6:]:
        height=(edges[index]+edges[index+1])/2
        selected=points[np.abs(points[:,2]-height)<.012]
        if len(selected)<12:
            continue
        extent=np.percentile(selected[:,:2],90,axis=0)-np.percentile(selected[:,:2],10,axis=0)
        if extent.min()<.08 or np.prod(extent)<.025:
            continue
        center=np.median(selected,axis=0)
        eigenvalues,eigenvectors=np.linalg.eigh(np.cov(selected.T))
        normal=eigenvectors[:,0]
        if normal[2]<0:
            normal=-normal
        if normal[2]<.85:
            continue
        residual=np.abs((selected-center)@normal)
        if np.percentile(residual,90)>.012:
            continue
        score=len(selected)*float(np.prod(extent))
        confidence=min(1.,len(selected)/40)*min(1.,float(np.prod(extent))/.08)
        result=np.r_[normal,-normal@center,confidence].astype(np.float32)
        if best is None or score>best[0]:
            best=score,result
    return missing if best is None else best[1]
