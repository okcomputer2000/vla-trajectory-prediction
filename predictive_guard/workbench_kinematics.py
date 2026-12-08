"""Differentiable known Panda kinematics, independent of live simulator state."""

import json
from pathlib import Path

import torch
from torch import nn


class PandaKinematics(nn.Module):
    def __init__(self, surface_geometry=False):
        super().__init__()
        path = Path(__file__).with_name("assets") / "panda_kinematics.json"
        spec = json.loads(path.read_text(encoding="utf-8"))
        links = spec["links"]
        self.names = tuple(link["name"] for link in links)
        self.eef_index = self.names.index(spec["eef_body"])
        self.parents = tuple(link["parent"] for link in links)
        self.joint_indices = tuple(link["joint_index"] for link in links)
        self.joint_types = tuple(link["joint_type"] for link in links)
        for name in ("position", "rotation", "axis", "anchor", "reference"):
            self.register_buffer(name, torch.tensor([link[name] for link in links], dtype=torch.float32))
        axis = self.axis
        skew = axis.new_zeros(len(links), 3, 3)
        skew[:, 0, 1], skew[:, 0, 2] = -axis[:, 2], axis[:, 1]
        skew[:, 1, 0], skew[:, 1, 2] = axis[:, 2], -axis[:, 0]
        skew[:, 2, 0], skew[:, 2, 1] = -axis[:, 1], axis[:, 0]
        self.register_buffer("skew", skew)
        self.register_buffer("joint_lookup", torch.tensor([max(0, joint) for joint in self.joint_indices]), persistent=False)
        if surface_geometry:
            geometry = json.loads(path.with_name('panda_collision_surface_v1.json').read_text())
            self.register_buffer('surface_link', torch.tensor([p['link'] for p in geometry['points']],dtype=torch.long), persistent=False)
            self.register_buffer('surface_local', torch.tensor([p['xyz'] for p in geometry['points']],dtype=torch.float32), persistent=False)

    def surface(self, positions, rotations):
        """Transform a fixed local robot mesh sample with measured/predicted FK."""
        return positions[...,self.surface_link,:] + (rotations[...,self.surface_link,:,:] @ self.surface_local[...,None]).squeeze(-1)

    def forward(self, q):
        if q.shape[-1] != 9:
            raise ValueError("Panda kinematics requires 7 arm and 2 finger encoder positions")
        prefix = q.shape[:-1]
        rotations, positions = [], []
        identity = torch.eye(3, device=q.device, dtype=q.dtype)
        angles = (q[..., self.joint_lookup] - self.reference)[..., None, None]
        local_rotations = identity + angles.sin() * self.skew + (1 - angles.cos()) * (self.skew @ self.skew)
        for i, (parent, joint, kind) in enumerate(zip(self.parents, self.joint_indices, self.joint_types)):
            if parent < 0:
                r = self.rotation[i].expand(*prefix, 3, 3)
                p = self.position[i].expand(*prefix, 3)
            else:
                r = rotations[parent] @ self.rotation[i]
                p = positions[parent] + (rotations[parent] @ self.position[i][..., None]).squeeze(-1)
            if kind == "hinge":
                next_r = r @ local_rotations[..., i, :, :]
                p = p + ((r - next_r) @ self.anchor[i][..., None]).squeeze(-1)
                r = next_r
            elif kind == "slide":
                p = p + (r @ self.axis[i][..., None]).squeeze(-1) * (q[..., joint] - self.reference[i])[..., None]
            positions.append(p)
            rotations.append(r)
        return torch.stack(positions, dim=-2), torch.stack(rotations, dim=-3)
