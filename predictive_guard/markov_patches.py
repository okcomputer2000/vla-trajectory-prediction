"""Local surface components inferred from observed color and metric geometry."""

import numpy as np


def observed_patches(observation,valid):
    position=observation[:,:3]
    chroma=observation[:,9:12]
    usable=np.asarray(valid)>.5
    distance=np.linalg.norm(position[:,None]-position[None],axis=-1)
    color=np.linalg.norm(chroma[:,None]-chroma[None],axis=-1)
    adjacent=(distance<.12)&(color<.035)&usable[:,None]&usable[None]
    labels=np.full(len(position),-1,dtype=int)
    group=0
    for start in np.flatnonzero(usable):
        if labels[start]>=0:
            continue
        labels[start]=group
        pending=[start]
        while pending:
            current=pending.pop()
            candidates=np.flatnonzero(adjacent[current]&(distance[start]<.18)&(color[start]<.035)&(labels<0))
            labels[candidates]=group
            pending.extend(candidates.tolist())
        group+=1
    return labels
