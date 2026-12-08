"""Small sensor-only temporal correspondence and dynamic geometric messages.

Inspired by scene-flow temporal consistency and particle interaction networks.
No object identities or simulator states are used. Local attention estimates
correspondence; it does not establish persistent object tracks.
"""

import torch
from torch import nn


class AlignedSurfaceMotion(nn.Module):
    """Timestamp-aware soft RGB/geometric correspondence of observed patches.

    Produces noisy observed-motion features, never future states or object IDs.
    Query color is obtained near its acquisition time, not blindly from the
    latest frame after the surface has moved. No persistent tracks are stored.
    Neural state and dynamics heads learn how much these features can be used.
    """
    def __init__(self, period_s, sequence=False, time_aware=False):
        super().__init__()
        self.period_s = period_s
        self.sequence = sequence
        self.time_aware = time_aware

    def forward(self, queries, query_age, support, valid):
        b,t,s,_ = support.shape
        n = queries.shape[1]
        time = torch.arange(t-1,-1,-1,device=queries.device,dtype=queries.dtype)*self.period_s
        age = support[...,6]+time[None,:,None]
        flat = support.reshape(b,t*s,9)
        distance = torch.cdist(queries, flat[...,:3])
        reference_cost = distance + 2*(age.reshape(b,1,t*s)-query_age[...,None]).abs()
        reference_cost = reference_cost.masked_fill(flat[:,None,:,7]<.5,1e4)
        index = reference_cost.argmin(-1)
        rows = torch.arange(b,device=queries.device)[:,None]
        reference = flat[rows,index]
        ref_distance = distance.gather(-1,index[...,None]).squeeze(-1)
        reference_valid = (ref_distance<.04).to(queries.dtype)*reference[...,8]*valid
        color = reference[...,3:6]
        centers=[]; ages=[]; masks=[]; spreads=[]
        for frame in range(t):
            position = support[:,frame,:,:3]
            dist = torch.cdist(queries,position)
            color_difference = (support[:,frame,None,:,3:6]-color[:,:,None]).square().sum(-1)
            paired = reference_valid[...,None]*support[:,frame,None,:,8]
            cost = dist/ .3 + 60*color_difference*paired + 4*(reference_valid[...,None]-paired)
            cost = cost.masked_fill(support[:,frame,None,:,7]<.5,1e4)
            values, indices = cost.topk(min(32,s),largest=False)
            candidates = support[:,frame][rows[...,None],indices]
            offset = candidates[...,:3]-queries[:,:,None]
            use = (offset.norm(dim=-1)<.65)&(candidates[...,7]>.5)&(valid[...,None]>.5)
            weight = (-values).softmax(-1)*use
            weight = weight/weight.sum(-1,keepdim=True).clamp(min=1e-8)
            center = (weight[...,None]*offset).sum(-2)
            centers.append(center)
            ages.append(((candidates[...,6]+time[frame])*weight).sum(-1))
            masks.append(use.any(-1).to(queries.dtype))
            spreads.append((((offset-center[:,:,None]).square()*weight[...,None]).sum(-2)+1e-8).sqrt())
        center = torch.stack(centers,2)
        age = torch.stack(ages,2)
        weight = torch.stack(masks,2)
        total = weight.sum(-1).clamp(min=1)
        mean_age=(weight*age).sum(-1)/total
        mean_center=(weight[...,None]*center).sum(2)/total[...,None]
        delta_age=age-mean_age[...,None]
        denominator=(weight*delta_age.square()).sum(-1).clamp(min=1e-5)
        velocity=-(weight[...,None]*delta_age[...,None]*(center-mean_center[:,:,None])).sum(2)/denominator[...,None]
        velocity=velocity.clamp(-6,6)
        if self.time_aware:
            interval=age[...,:-1]-age[...,1:]
            pair_valid=(interval>.001)&(weight[...,:-1]>.5)&(weight[...,1:]>.5)
            pair_velocity=(center[...,1:,:]-center[...,:-1,:])/interval.clamp(min=.001)[...,None]
            mid_age=(age[...,1:]+age[...,:-1])/2
            acceleration_valid=pair_valid[...,:-1]&pair_valid[...,1:]&((mid_age[...,:-1]-mid_age[...,1:])>.001)
            pair_acceleration=(pair_velocity[...,1:,:]-pair_velocity[...,:-1,:])/(mid_age[...,:-1]-mid_age[...,1:]).clamp(min=.001)[...,None]
            acceleration=(pair_acceleration*acceleration_valid[...,None]).sum(2)/acceleration_valid.sum(-1).clamp(min=1)[...,None]
            acceleration=acceleration.clamp(-30,30)
        else:
            interval=(age[...,1:]-age[...,:-1]).abs().clamp(min=.025)
            pair_velocity=(center[...,1:,:]-center[...,:-1,:])/interval[...,None]
            acceleration=((pair_velocity[...,-1,:]-pair_velocity[...,0,:])/max((t-2)*self.period_s,self.period_s)).clamp(-30,30)
        residual=center-mean_center[:,:,None]+velocity[:,:,None]*delta_age[...,None]
        spread=((weight[...,None]*residual.square()).sum(2)/total[...,None]+1e-8).sqrt()
        confidence=reference_valid*(weight.sum(-1)>=2)*(denominator>.001)
        summary = torch.cat((velocity, acceleration, confidence[...,None], spread,
                             reference_valid[...,None], query_age[...,None]),dim=-1)
        if self.sequence:
            # Preserve the actual trajectory and timestamps. A fitted mean
            # velocity alone suppresses acceleration and recent contact changes.
            trajectory = torch.cat((center,age[...,None],torch.stack(spreads,2),weight[...,None]),dim=-1)
            summary = torch.cat((summary,trajectory.flatten(-2)),dim=-1)
        return summary*valid[...,None]


class TemporalSurfaceEncoder(nn.Module):
    def __init__(self, width, period_s, neighbors=48):
        super().__init__()
        self.period_s, self.neighbors = period_s, neighbors
        self.score = nn.Sequential(nn.Linear(9, 32), nn.SiLU(), nn.Linear(32, 1))
        self.features = nn.Sequential(nn.Linear(12, width), nn.SiLU())
        self.history = nn.GRU(width, width, batch_first=True)

    def forward(self, queries, support, valid):
        b, t, s = support.shape[:3]
        n = queries.shape[1]
        xyz = support[..., :3]
        # Match appearance from the delivered last frame to prior geometric
        # candidates; invalid color (LiDAR-only) never acts like black paint.
        distance = torch.cdist(queries, xyz[:, -1]).masked_fill(support[:, -1, None, :, 7] < .5, 1e4)
        nearest = distance.argmin(-1)
        batch_index = torch.arange(b, device=queries.device)[:, None]
        reference = support[:, -1][batch_index, nearest]
        color = reference[..., 3:6]
        color_valid = reference[..., 8] * (distance.amin(-1) < .04)
        frames = []
        for index in range(t):
            dist = torch.cdist(queries, xyz[:, index]).masked_fill(support[:, index, None, :, 7] < .5, 1e4)
            # Keep both spatial and appearance-guided proposals: during fast
            # motion the nearest old surface may be the table, not the object.
            available_color = color_valid[..., None] * support[:, index, None, :, 8]
            color_distance = (support[:, index, None, :, 3:6] - color[:, :, None]).square().sum(-1).sqrt()
            matching_cost = dist + .35 * color_distance * available_color + .15 * (color_valid[..., None] - available_color)
            k = min(s, self.neighbors // 2)
            spatial = dist.topk(k, largest=False).indices
            appearance = matching_cost.topk(k, largest=False).indices
            indices = torch.cat((spatial, appearance), dim=-1)
            values = dist.gather(-1, indices)
            candidates = support[:, index][batch_index[..., None], indices]
            relative = candidates[..., :3] - queries[:, :, None]
            elapsed = (t - 1 - index) * self.period_s + candidates[..., 6]
            paired_color = color_valid[..., None] * candidates[..., 8]
            delta_color = (candidates[..., 3:6] - color[:, :, None]) * paired_color[..., None]
            usable = (values < .6) & (candidates[..., 7] > .5) & (valid[..., None] > .5)
            attributes = torch.cat((relative / .3, delta_color, paired_color[..., None],
                                    elapsed[..., None], values[..., None]), dim=-1)
            # Weak geometric and appearance priors stabilize early training;
            # learned scores can adapt their correspondence preferences.
            score = self.score(attributes).squeeze(-1) - values / .2 - 12 * delta_color.square().sum(-1)
            score = score.masked_fill(~usable, -1e4)
            weight = score.softmax(-1) * usable
            weight = weight / weight.sum(-1, keepdim=True).clamp(min=1e-8)
            center = (relative * weight[..., None]).sum(-2)
            spread = (((relative - center[..., None, :]).square() * weight[..., None]).sum(-2) + 1e-8).sqrt()
            mean_age = (elapsed * weight).sum(-1, keepdim=True)
            color_error = (delta_color.abs() * weight[..., None]).sum(-2)
            descriptor = torch.cat((center, spread, mean_age, color_error,
                                    usable.float().mean(-1, keepdim=True), color_valid[..., None]), dim=-1)
            frames.append(self.features(descriptor))
        sequence = torch.stack(frames, 2).reshape(b * n, t, -1)
        _, memory = self.history(sequence)
        return memory[0].reshape(b, n, -1) * valid[..., None]


class GeometricInteraction(nn.Module):
    """Recompute local graph on each predicted geometry, preserving permutation equivariance."""

    def __init__(self, width, neighbors=12, radius=.22, surface_contacts=False):
        super().__init__()
        self.neighbors, self.radius = neighbors, radius
        self.surface_contacts = surface_contacts
        self.message = nn.Sequential(nn.Linear(2 * width + 7, width), nn.SiLU(), nn.Linear(width, width))
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)
        self.robot = nn.Sequential(nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, memory, points, velocity, valid, links=None, next_links=None, dt=.05,
                *, neighborhood=None, robot_distances=None):
        b, n = points.shape[:2]
        if neighborhood is None:
            distance = torch.cdist(points, points)
            eye = torch.eye(n, device=points.device, dtype=torch.bool)[None]
            eligible = (valid[:, :, None] > .5) & (valid[:, None] > .5) & ~eye
            neighborhood = distance.masked_fill(~eligible, 1e4).topk(min(self.neighbors, n), largest=False)
        values, index = neighborhood
        batch_index = torch.arange(b, device=points.device)[:, None, None]
        other_points, other_velocity, other_memory = points[batch_index, index], velocity[batch_index, index], memory[batch_index, index]
        edge = torch.cat((memory[:, :, None].expand_as(other_memory), other_memory,
                          other_points - points[:, :, None], other_velocity - velocity[:, :, None],
                          values.clamp(max=self.radius)[..., None]), dim=-1)
        weight = ((values < self.radius).float() * torch.exp(-values / .1))[..., None]
        aggregate = (self.message(edge) * weight).sum(2) / weight.sum(2).clamp(min=1e-6)
        update = self.update(torch.cat((memory, aggregate), dim=-1)) * (weight.sum(2) > 0)
        if links is not None:
            if self.surface_contacts:
                # Sparse known mesh samples are numerous; use nearest local
                # surface features rather than allocating all point pairs.
                distance = torch.cdist(points, links) if robot_distances is None else robot_distances
                _, robot_index = distance.topk(min(8,links.shape[1]),largest=False)
                old_robot = links[batch_index,robot_index]
                next_robot = next_links[batch_index,robot_index]
            else:
                old_robot = links[:, None].expand(-1,n,-1,-1)
                next_robot = next_links[:, None].expand(-1,n,-1,-1)
            separation = old_robot - points[:, :, None]
            robot_velocity = (next_robot-old_robot)/dt
            relative_velocity = robot_velocity - velocity[:, :, None]
            motion = next_robot-old_robot
            message = self.robot(torch.cat((separation, relative_velocity, motion), dim=-1))
            proximity = torch.exp(-separation.square().sum(-1) / .08**2)[..., None]
            update = update + (message * proximity).sum(2) / proximity.sum(2).clamp(min=1)
        return self.norm(memory + update) * valid[..., None]
