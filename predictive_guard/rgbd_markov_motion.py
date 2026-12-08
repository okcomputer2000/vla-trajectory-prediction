"""Causal RGB-D material-point motion from locally computed optical flow."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp


def track_motion(inputs,sensors,decision_time,flow_model=None):
    cv2.setNumThreads(1)
    eligible = np.flatnonzero((sensors['camera_times'][:,1]<=decision_time+1e-8)&
                             (sensors['camera_times'][:,0]>=decision_time-.22))
    captures = sensors['camera_times'][eligible,0]
    count = len(inputs['queries'])
    output = np.zeros((count,12),dtype=np.float32)
    if len(eligible)<3:
        return output
    history = len(inputs['camera_pose'])
    known = decision_time-np.arange(history-1,-1,-1)*.05-inputs['camera_age'][:,0]
    distinct = np.r_[True,np.diff(known)>.0001]
    known = known[distinct]
    proposals = []
    for view in range(2):
        observed = inputs['camera_pose'][distinct,view]
        poses = np.tile(np.eye(4),(len(eligible),1,1))
        for coordinate in range(3):
            poses[:,coordinate,3] = np.interp(captures,known,observed[:,coordinate,3])
        poses[:,:3,:3] = Slerp(known,Rotation.from_matrix(observed[:,:3,:3]))(np.clip(captures,known[0],known[-1])).as_matrix()
        intrinsic = inputs['camera_intrinsic'][-1,view]
        inverse = np.linalg.inv(intrinsic)
        rgb = [sensors['rgb'][frame,view] for frame in eligible]
        gray = [cv2.cvtColor(image,cv2.COLOR_RGB2GRAY) for image in rgb]
        forward,backward = [],[]
        if flow_model is not None:
            forward,backward = flow_model.pairs(rgb)
        else:
            for earlier,later in zip(gray[:-1],gray[1:]):
                forward.append(cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(earlier,later,None))
                backward.append(cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(later,earlier,None))
        source_times = decision_time-inputs['query_age']
        source_frames = np.abs(captures[:,None]-source_times[None]).argmin(0)
        candidate = np.zeros((count,12),dtype=np.float32)
        for source in np.unique(source_frames):
            selected = np.flatnonzero(source_frames==source)
            pose = poses[source]
            optical = (inputs['queries'][selected]-pose[:3,3])@pose[:3,:3]
            projected = optical@intrinsic.T
            pixels = projected[:,:2]/np.maximum(projected[:,2:3],1e-6)
            height,width = gray[source].shape
            valid = (optical[:,2]>.05)&(np.abs(captures[source]-source_times[selected])<.012)
            source_column,source_row = np.rint(pixels).astype(int).T
            valid &= (source_column>=0)&(source_column<width)&(source_row>=0)&(source_row<height)
            source_column,source_row = np.clip(source_column,0,width-1),np.clip(source_row,0,height-1)
            valid &= np.abs(sensors['depth'][eligible[source],view,source_row,source_column]-optical[:,2])<.02
            first_frame = max(0,source-2)
            for frame in range(source,first_frame,-1):
                column,row = np.rint(pixels).astype(int).T
                column,row = np.clip(column,0,width-1),np.clip(row,0,height-1)
                displacement = backward[frame-1][row,column]
                earlier_pixels = pixels+displacement
                earlier_column,earlier_row = np.rint(earlier_pixels).astype(int).T
                inside = (earlier_column>=0)&(earlier_column<width)&(earlier_row>=0)&(earlier_row<height)
                earlier_column,earlier_row = np.clip(earlier_column,0,width-1),np.clip(earlier_row,0,height-1)
                valid &= inside&(np.linalg.norm(displacement+forward[frame-1][earlier_row,earlier_column],axis=-1)<1.5)
                pixels = earlier_pixels
            positions,times,masks = [],[],[]
            for frame in range(first_frame,len(eligible)):
                column,row = np.rint(pixels).astype(int).T
                inside = (column>=0)&(column<width)&(row>=0)&(row<height)
                column,row = np.clip(column,0,width-1),np.clip(row,0,height-1)
                depth = sensors['depth'][eligible[frame],view,row,column]
                valid &= inside&(depth>.05)
                if frame==source and first_frame==source:
                    valid &= np.abs(depth-optical[:,2])<.02
                xyz = np.c_[pixels,np.ones(len(selected))]@inverse.T
                xyz = (xyz*depth[:,None])@poses[frame,:3,:3].T+poses[frame,:3,3]
                if positions:
                    valid &= np.linalg.norm(xyz-positions[-1],axis=-1)<.15
                positions.append(xyz)
                times.append(captures[frame]-decision_time)
                masks.append(valid.copy())
                if frame<len(eligible)-1:
                    displacement = forward[frame][row,column]
                    next_pixels = pixels+displacement
                    next_column,next_row = np.rint(next_pixels).astype(int).T
                    next_column,next_row = np.clip(next_column,0,width-1),np.clip(next_row,0,height-1)
                    consistency = displacement+backward[frame][next_row,next_column]
                    valid &= np.linalg.norm(consistency,axis=-1)<1.5
                    pixels = next_pixels
            positions = np.array(positions)
            masks = np.array(masks)
            if len(times)>=2:
                interval = times[-1]-times[-2]
                velocity = (positions[-1]-positions[-2])/interval
                acceleration = np.zeros_like(velocity)
                if len(times)>=3:
                    previous_velocity = (positions[-2]-positions[-3])/(times[-2]-times[-3])
                    acceleration = (velocity-previous_velocity)/((times[-1]-times[-3])/2)
                    acceleration = np.clip(acceleration,-30,30)
                age = -times[-1]
                now_velocity = velocity+acceleration*(age+interval/2)
                now_position = positions[-1]+velocity*age+.5*acceleration*age*(age+interval)
                good = masks[-1]&masks[-2]&(np.linalg.norm(now_velocity,axis=-1)<8.)
                candidate[selected,:3] = now_position
                candidate[selected,3:6] = now_velocity
                candidate[selected,6:9] = acceleration
                candidate[selected,9] = good
                candidate[selected,10] = age
                candidate[selected,11] = np.linalg.norm(velocity,axis=-1)
        proposals.append(candidate)
    proposals = np.array(proposals)
    weight = proposals[...,9]
    total = weight.sum(0)
    output = (proposals*weight[...,None]).sum(0)/np.maximum(total[:,None],1)
    output[:,9] = np.minimum(total,1)
    return output.astype(np.float32)


class LocalRAFT:
    def __init__(self,checkpoint='models/raft/raft_small_C_T_V2-01064c6d.pth',device='cuda'):
        import torch
        from torchvision.models.optical_flow import raft_small
        self.device = device
        self.model = raft_small(weights=None).to(device).eval()
        self.model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))

    def pairs(self,images):
        import torch
        earlier = np.array(images[:-1]+images[1:])
        later = np.array(images[1:]+images[:-1])
        result = []
        with torch.inference_mode():
            for start in range(0,len(earlier),4):
                first = torch.tensor(earlier[start:start+4],dtype=torch.float32,device=self.device).permute(0,3,1,2)/127.5-1
                second = torch.tensor(later[start:start+4],dtype=torch.float32,device=self.device).permute(0,3,1,2)/127.5-1
                flow = self.model(first,second,num_flow_updates=12)[-1]
                result.extend(flow.permute(0,2,3,1).cpu().numpy())
        middle = len(result)//2
        return result[:middle],result[middle:]
