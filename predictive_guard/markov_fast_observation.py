"""Vectorized RGB-D posterior features with per-view temporal shape moments."""

import numpy as np
from scipy.spatial import cKDTree

from .markov_observation import normalized_color
from .workbench_geometry import depth_points


def fast_state(inputs):
    queries = inputs['queries']
    history = len(inputs['depth'])
    count = len(queries)
    frames,colors,views,ages = [],[],[],[]
    for frame in range(history):
        xyz,reference = depth_points(inputs['depth'][frame],inputs['camera_pose'][frame],inputs['camera_intrinsic'][frame],frame,stride=2)
        rgb = inputs['rgb'][frame][reference[:,0],reference[:,2],reference[:,3]]/255.
        valid = inputs['camera_valid'][frame][reference[:,0]]>.5
        valid &= np.all((xyz>[-.1,-.8,-.5])&(xyz<[1.5,.8,1.5]),axis=-1)
        frames.append(xyz[valid])
        colors.append(normalized_color(rgb[valid]))
        views.append(reference[valid,0])
        offset = inputs.get('camera_history_offsets',np.arange(history-1,-1,-1)*.05)[frame]
        ages.append(offset+inputs['camera_age'][frame][reference[valid,0]])
    features = np.zeros((count,155),dtype=np.float32)
    features[:,:3] = queries
    features[:,13] = inputs['query_age']
    features[:,14] = .1
    costs, matches = [], []
    for xyz, age, color in zip(frames, ages, colors):
        if not len(xyz):
            costs.append(np.full(count, np.inf))
            matches.append(np.zeros((count, 3)))
            continue
        error,index = cKDTree(xyz).query(queries)
        costs.append(error+.5*np.abs(np.median(age)-inputs['query_age']))
        matches.append(color[index])
    reference_frames = np.array(costs).argmin(0)
    chromas = np.stack(matches)[reference_frames,np.arange(count)]
    if 'query_color_reference' in inputs:
        chromas = inputs['query_color_reference']
    features[:,9:12] = chromas
    keys = np.rint(chromas/.035).astype(int)
    unique,inverse = np.unique(keys,axis=0,return_inverse=True)
    for group in range(len(unique)):
        selected = np.flatnonzero(inverse==group)
        reference = np.mean(queries[selected],axis=0)
        chroma = np.mean(chromas[selected],axis=0)
        descriptors,centers,stamps,confidence = [],[],[],[]
        for xyz,color,view,age in zip(frames,colors,views,ages):
            eligible = (np.linalg.norm(color-chroma,axis=-1)<.065)&(np.linalg.norm(xyz-reference,axis=-1)<1.)
            descriptor = []
            camera_centers = []
            for camera in range(2):
                region = xyz[eligible&(view==camera)]
                if len(region)>=4:
                    center = region.mean(0)
                    residual = region-center
                    covariance = residual.T@residual/max(len(region)-1,1)
                    extent = 4*np.sqrt(np.maximum(np.diag(covariance),0))
                    descriptor.extend(np.r_[center/.3,extent/.3,covariance[np.triu_indices(3)]/.03,1.,min(len(region),1000)/1000])
                    camera_centers.append(center)
                else:
                    descriptor.extend([0.]*14)
            descriptors.append(descriptor)
            centers.append(np.mean(camera_centers,axis=0) if camera_centers else reference)
            stamps.append(float(np.median(age[eligible])) if eligible.any() else (history-1-len(stamps))*.05+.05)
            confidence.append(float(bool(camera_centers)))
        centers = np.array(centers)
        stamps = np.array(stamps)
        descriptor = np.array(descriptors)
        usable = np.array(confidence)>.5
        if usable.sum()>=2:
            coefficients = np.polynomial.polynomial.polyfit(-stamps[usable],centers[usable],min(2,int(usable.sum())-1))
            velocity = np.clip(coefficients[1],-8,8)
            acceleration = np.clip(2*coefficients[2] if len(coefficients)>2 else np.zeros(3),-40,40)
        else:
            velocity,acceleration = np.zeros(3),np.zeros(3)
        features[selected,3:6] = velocity
        features[selected,6:9] = acceleration
        features[selected,12] = usable.mean()
        features[selected,14] = .02
        features[selected,15:18] = queries[selected]
        features[selected,18] = inputs['query_age'][selected]
        features[selected,19] = np.linalg.norm(velocity)
        features[selected,20] = np.linalg.norm(acceleration)
        features[selected,21] = usable.mean()
        features[selected,22] = np.max(np.linalg.norm(centers-centers[-1],axis=-1))
        raw = np.tile(np.c_[centers,-stamps,np.array(confidence)][None],(len(selected),1,1))
        raw[...,:3] -= queries[selected,None]
        features[selected,23:43] = raw.reshape(len(selected),-1)
        broadcast = np.tile(descriptor[None],(len(selected),1,1))
        broadcast[...,:3] -= queries[selected,None]/.3
        broadcast[...,14:17] -= queries[selected,None]/.3
        features[selected,43:] = broadcast.reshape(len(selected),-1)
    return features


def delivered_camera_history(inputs,sensors,decision_time):
    from scipy.spatial.transform import Rotation,Slerp
    eligible = np.flatnonzero(sensors['camera_times'][:,1]<=decision_time+1e-8)
    if len(eligible)<4:
        raise ValueError('four delivered camera frames required')
    indices = eligible[-4:]
    captured = sensors['camera_times'][indices,0]
    history = len(inputs['camera_pose'])
    colors,costs = [],[]
    for frame in range(history):
        xyz,reference = depth_points(inputs['depth'][frame],inputs['camera_pose'][frame],inputs['camera_intrinsic'][frame],frame,stride=2)
        available = inputs['camera_valid'][frame][reference[:, 0]] > .5
        xyz, reference = xyz[available], reference[available]
        if not len(xyz):
            costs.append(np.full(len(inputs['queries']), np.inf))
            colors.append(np.zeros((len(inputs['queries']), 3)))
            continue
        error,nearest = cKDTree(xyz).query(inputs['queries'])
        rgb = inputs['rgb'][frame][reference[nearest,0],reference[nearest,2],reference[nearest,3]]/255.
        age = (history-1-frame)*.05+inputs['camera_age'][frame][reference[nearest,0]]
        costs.append(error+.5*np.abs(age-inputs['query_age']))
        colors.append(normalized_color(rgb))
    source = np.array(costs).argmin(0)
    query_color = np.array(colors)[source,np.arange(len(inputs['queries']))]
    if 'camera_pose' in sensors:
        poses = sensors['camera_pose'][indices]
    else:
        known = decision_time-np.arange(history-1,-1,-1)*.05-inputs['camera_age'][:,0]
        distinct = np.r_[True,np.diff(known)>.0001]
        known = known[distinct]
        poses = np.tile(np.eye(4),(4,2,1,1))
        for view in range(2):
            observed = inputs['camera_pose'][distinct,view]
            for coordinate in range(3):
                poses[:,view,coordinate,3] = np.interp(captured,known,observed[:,coordinate,3])
            rotation = Slerp(known,Rotation.from_matrix(observed[:,:3,:3]))
            poses[:,view,:3,:3] = rotation(np.clip(captured,known[0],known[-1])).as_matrix()
    camera_valid = sensors['camera_valid'][indices] if 'camera_valid' in sensors else np.ones((4, 2))
    output = dict(inputs,rgb=sensors['rgb'][indices],depth=sensors['depth'][indices],camera_pose=poses,
        camera_intrinsic=np.tile(inputs['camera_intrinsic'][-1:],[4,1,1,1]),
        camera_age=np.tile((decision_time-captured)[:,None],(1,2)),camera_valid=camera_valid,
        camera_history_offsets=np.zeros(4),query_color_reference=query_color)
    return output
