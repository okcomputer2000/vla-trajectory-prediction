"""Versioned Panda sensor data; offline labels never enter model inputs."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


PROTOCOL = "panda-rgbd-lidar/action-chunks-v3"
INTERACTION_PROTOCOL = "panda-rgbd-lidar/action-chunks-v4"
CLEAN_INTERACTION_PROTOCOL = "panda-rgbd-lidar/action-chunks-v5"
HIGH_RATE_PROTOCOL = 'panda-rgbd-lidar/async-camera-v6'
RANGE_CAMERA_PROTOCOL = 'panda-rgbd-lidar/async-camera-range-v7'
DEPTH_FIRST_PROTOCOL = 'panda-rgbd-lidar/depth-first-v13'
MOVING_DEPTH_PROTOCOL = 'panda-rgbd-lidar/depth-first-moving-v14'
MOTION_COVERAGE_PROTOCOL = 'panda-rgbd-lidar/motion-coverage-v15'
CONTACT_DIVERSITY_PROTOCOL = 'panda-rgbd-lidar/contact-diversity-v17'
FALL_AUDIT_PROTOCOL = 'panda-rgbd-lidar/audited-fall-v18'
CLEAN_PROTOCOLS = (CLEAN_INTERACTION_PROTOCOL, HIGH_RATE_PROTOCOL, RANGE_CAMERA_PROTOCOL, DEPTH_FIRST_PROTOCOL,
                   MOVING_DEPTH_PROTOCOL, MOTION_COVERAGE_PROTOCOL, CONTACT_DIVERSITY_PROTOCOL, FALL_AUDIT_PROTOCOL)
INTERACTION_PROTOCOLS = (INTERACTION_PROTOCOL, *CLEAN_PROTOCOLS)
INPUT_NAMES = ("joint_state", "encoder_age", "past_actions", "rgb", "depth", "camera_pose", "camera_intrinsic",
               "camera_age", "camera_valid", "queries", "query_age", "neighborhoods", "point_valid")
INTERACTION_INPUT_NAMES = INPUT_NAMES + ("temporal_support",)


@dataclass
class WorkbenchEpisode:
    inputs: dict[str, np.ndarray]
    actions: np.ndarray
    truth_joint: np.ndarray
    truth_points: np.ndarray
    truth_velocity: np.ndarray
    supervision_mask: np.ndarray
    material_labels: np.ndarray
    times: np.ndarray
    metadata: dict
    current_points: np.ndarray | None = None
    current_velocity: np.ndarray | None = None
    endpoint_velocity: np.ndarray | None = None
    current_mask: np.ndarray | None = None
    horizon_valid: np.ndarray | None = None

    def validate(self) -> None:
        protocol = self.metadata.get("protocol")
        if protocol not in (PROTOCOL, *INTERACTION_PROTOCOLS) or not self.metadata.get("family_id"):
            raise ValueError("unknown workbench protocol or missing source family")
        if protocol in CLEAN_PROTOCOLS and (self.metadata.get('supervision_render_offsamples') != 0
                or not self.metadata['config'].get('clean_supervision')):
            raise ValueError('v5 requires categorical supervision with multisampling disabled')
        names = INTERACTION_INPUT_NAMES if protocol in INTERACTION_PROTOCOLS else INPUT_NAMES
        if set(self.inputs) != set(names):
            raise ValueError("sensor schema differs from the declared model interface")
        if self.actions.ndim != 3:
            raise ValueError("actions must have window/horizon/control axes")
        size, horizon = self.actions.shape[:2]
        if not size or self.actions.shape != (size, horizon, 7):
            raise ValueError("actions must be issued seven-channel OSC chunks")
        if (self.truth_joint.shape != (size, horizon, 18) or self.times.shape != (size,)
                or np.any(np.diff(self.times) <= 0)):
            raise ValueError("invalid joint targets or decision timestamps")
        history = self.metadata["config"]["history"]
        if horizon != self.metadata["config"]["horizon"]:
            raise ValueError("label horizon differs from declared configuration")
        count = self.metadata["config"]["queries"]
        pixels = self.metadata["config"]["image_size"]
        if protocol in INTERACTION_PROTOCOLS:
            support = self.inputs["temporal_support"]
            if support.shape != (size, history, self.metadata["config"]["support_points"], 9):
                raise ValueError("invalid temporal sensor support")
            if np.any(support[..., 6] < 0) or not np.isin(support[..., 7:], [0, 1]).all():
                raise ValueError("future support or invalid support mask")
            expected_labels = ((self.current_points, (size, count, 3)),
                               (self.current_velocity, (size, count, 3)),
                               (self.endpoint_velocity, (size, horizon, count, 3)),
                               (self.current_mask, (size, count)), (self.horizon_valid, (size, horizon)))
            if any(v is None or v.shape != shape or not np.isfinite(v).all() for v, shape in expected_labels):
                raise ValueError("invalid current-state or remaining-horizon supervision")
            if (not np.isin(self.horizon_valid, [0, 1]).all() or not np.isin(self.current_mask, [0, 1]).all()
                    or np.any(np.diff(self.horizon_valid, axis=1) > 0) or not self.horizon_valid[:, 0].all()
                    or np.any(self.supervision_mask * (1 - self.horizon_valid[..., None]))
                    or np.any(self.actions * (1 - self.horizon_valid[..., None]))):
                raise ValueError("remaining actions must form a nonempty prefix")
        expected = dict(joint_state=(size, history, 18), encoder_age=(size, history),
                        past_actions=(size, history - 1, 7), queries=(size, count, 3),
                        rgb=(size, history, 2, pixels, pixels, 3), depth=(size, history, 2, pixels, pixels),
                        camera_pose=(size, history, 2, 4, 4), camera_intrinsic=(size, history, 2, 3, 3),
                        camera_age=(size, history, 2), camera_valid=(size, history, 2),
                        query_age=(size, count), point_valid=(size, count))
        if any(self.inputs[key].shape != shape for key, shape in expected.items()):
            raise ValueError("sensor axes differ from declared configuration")
        if (self.inputs["neighborhoods"].ndim != 5 or self.inputs["neighborhoods"].shape[:3] != (size, history, count)
                or self.inputs["neighborhoods"].shape[-1] != 5):
            raise ValueError("invalid LiDAR neighborhoods")
        if (self.truth_points.shape != (size, horizon, count, 3)
                or self.truth_velocity.shape != self.truth_points.shape
                or self.supervision_mask.shape != (size, horizon, count)
                or self.material_labels.shape != (size, count)):
            raise ValueError("invalid geometric supervision")
        for name, value in self.inputs.items():
            if len(value) != size or not np.isfinite(value).all():
                raise ValueError(f"invalid sensor channel {name}")
        if self.inputs["rgb"].dtype != np.uint8 or self.inputs["rgb"].shape[-1] != 3:
            raise ValueError("raw RGB must be uint8 images")
        if any(np.any(self.inputs[name] < 0) for name in ("camera_age", "query_age", "encoder_age")):
            raise ValueError("future observations cannot enter a decision")
        if np.any(self.inputs["depth"] < 0) or np.max(np.abs(self.actions)) > 1:
            raise ValueError("invalid metric depth or normalized OSC commands")
        for name in ("point_valid", "camera_valid"):
            if not np.isin(self.inputs[name], [0, 1]).all():
                raise ValueError("sensor validity must be binary")
        if not np.isin(self.supervision_mask, [0, 1]).all():
            raise ValueError("supervision mask must be binary")
        if not np.all(self.inputs["point_valid"].any(1)):
            raise ValueError("each decision requires at least one observed query")
        local = self.inputs["neighborhoods"]
        if np.any(local[..., 3][local[..., 4] > .5] < 0):
            raise ValueError("future LiDAR neighbors cannot enter a decision")
        rotation = self.inputs["camera_pose"][..., :3, :3]
        if (not np.allclose(rotation @ np.swapaxes(rotation, -1, -2), np.eye(3), atol=1e-5)
                or not np.allclose(np.linalg.det(rotation), 1, atol=1e-5)
                or not np.allclose(self.inputs["camera_pose"][..., 3, :], [0, 0, 0, 1])):
            raise ValueError("camera calibration must contain rigid optical poses")
        if not np.all(self.inputs["camera_valid"]):
            raise ValueError("every stored training decision requires delivered images")
        if any(not np.isfinite(value).all() for value in (self.actions, self.truth_joint, self.truth_points,
                                                         self.truth_velocity, self.supervision_mask)):
            raise ValueError("nonfinite controls or targets")

    def save(self, path: Path) -> None:
        self.validate()
        extra = {name: getattr(self, name) for name in ("current_points", "current_velocity", "endpoint_velocity", "current_mask", "horizon_valid")
                 if getattr(self, name) is not None}
        np.savez_compressed(path, **{"input_" + key: value for key, value in self.inputs.items()}, **extra,
                            actions=self.actions, truth_joint=self.truth_joint, truth_points=self.truth_points,
                            truth_velocity=self.truth_velocity, supervision_mask=self.supervision_mask,
                            material_labels=self.material_labels, times=self.times,
                            metadata=np.array(json.dumps(self.metadata)))

    @classmethod
    def load(cls, path: Path) -> "WorkbenchEpisode":
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"].item()))
            names = INTERACTION_INPUT_NAMES if metadata["protocol"] in INTERACTION_PROTOCOLS else INPUT_NAMES
            extra = {name: data[name] for name in ("current_points", "current_velocity", "endpoint_velocity", "current_mask", "horizon_valid") if name in data.files}
            episode = cls({name: data["input_" + name] for name in names},
                          **{name: data[name] for name in ("actions", "truth_joint", "truth_points", "truth_velocity",
                                                           "supervision_mask", "material_labels", "times")},
                          metadata=metadata, **extra)
        episode.validate()
        return episode


class WorkbenchWindows(Dataset):
    def __init__(self, episodes: list[WorkbenchEpisode], motion_features=False):
        self.episodes = episodes
        for episode in episodes:
            episode.validate()
        self.indices = [(e, i) for e, episode in enumerate(episodes) for i in range(len(episode.times))]
        if not self.indices:
            raise ValueError("no workbench decisions")
        self.motion = None
        if motion_features:
            from .workbench_motion import rgbd_motion
            # Derived solely from the same delivered sensor allowlist; cache
            # once, rather than recomputing optical flow during every epoch.
            self.motion = [rgbd_motion({k: v[i] for k, v in episodes[e].inputs.items()})
                           for e, i in self.indices]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        e, i = self.indices[index]
        episode = self.episodes[e]
        # Explicit allowlist: neither metadata nor identities are input channels.
        result = {name: torch.tensor(value[i], dtype=torch.float32) for name, value in episode.inputs.items()}
        result["rgb"] = result["rgb"] / 255
        result["actions"] = torch.tensor(episode.actions[i], dtype=torch.float32)
        if self.motion is not None:
            result["visual_motion"] = torch.tensor(self.motion[index], dtype=torch.float32)
        result["target_joint"] = torch.tensor(episode.truth_joint[i], dtype=torch.float32)
        result["target_points"] = torch.tensor(episode.truth_points[i], dtype=torch.float32)
        result["target_velocity"] = torch.tensor(episode.truth_velocity[i], dtype=torch.float32)
        result["supervision_mask"] = torch.tensor(episode.supervision_mask[i], dtype=torch.float32)
        # Offline loss stratification only. forward() never consumes this key.
        result["loss_material"] = torch.tensor(episode.material_labels[i], dtype=torch.long)
        for name in ("current_points", "current_velocity", "endpoint_velocity", "current_mask", "horizon_valid"):
            value = getattr(episode, name)
            if value is not None:
                result["target_" + name] = torch.tensor(value[i], dtype=torch.float32)
        return result


def require_workbench_disjoint(*splits: list[WorkbenchEpisode]) -> None:
    families = [{episode.metadata["family_id"] for episode in split} for split in splits]
    for index, group in enumerate(families):
        if any(group & previous for previous in families[:index]):
            raise ValueError("source family overlap: branches must stay in the same split")


def require_clean_training_protocol(protocol: str) -> None:
    if protocol not in CLEAN_PROTOCOLS:
        raise ValueError('new workbench training requires v5 clean supervision; earlier camera labels have known MSAA contamination; retain old data for historical reproduction')
