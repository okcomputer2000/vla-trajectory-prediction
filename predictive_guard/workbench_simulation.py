"""Articulated Panda with delivered RGB-D, calibrated LiDAR and encoders.

Uses robosuite's Panda, OSC controller, cameras and MuJoCo contact dynamics.
Scene/body identities and physical trajectories are confined to offline labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .field_data import neighborhood_features
from .radar import LidarConfig, PointCloud, RollingLidar
from .workbench_data import INPUT_NAMES, PROTOCOL, INTERACTION_PROTOCOL, CLEAN_INTERACTION_PROTOCOL,HIGH_RATE_PROTOCOL,RANGE_CAMERA_PROTOCOL, DEPTH_FIRST_PROTOCOL, MOVING_DEPTH_PROTOCOL, MOTION_COVERAGE_PROTOCOL, CONTACT_DIVERSITY_PROTOCOL, FALL_AUDIT_PROTOCOL, INTERACTION_INPUT_NAMES, WorkbenchEpisode
from .workbench_geometry import depth_first_queries, depth_gap_returns, depth_points, stratified_queries


CAMERAS = ("workbench", "robot0_eye_in_hand")
# robosuite Lift places the Panda pedestal at table height; robot0_base has
# the fixed 0.112 m assembly offset encoded in the public robot XML.
BASE_POSITION = np.array([-.56, 0, .912])
LIDAR_POSITION = np.array([.7, -.65, 1.35])


def camera_rotation(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    backward = position - target
    backward = backward / np.linalg.norm(backward)
    right = np.cross([0, 0, 1.], backward)
    right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    return np.column_stack((right, up, backward))


@dataclass(frozen=True)
class WorkbenchConfig:
    seed: int = 8100
    variant: str = "push_drop"
    duration_s: float = 6.4
    frequency: int = 20
    history: int = 4
    horizon: int = 8
    queries: int = 384
    image_size: int = 160
    branch_at_s: float = 2.4
    camera_latency_s: float = .03
    varied: bool = False
    interaction_data: bool = False
    window_stride: int = 8
    support_points: int = 512
    clean_supervision: bool = False
    camera_period_s: float | None = None
    camera_min_depth_m: float = .05
    depth_first: bool = False
    moving_arm: bool = False
    motion_coverage: bool = False
    contact_diversity: bool = False
    fall_audit: bool = False
    # Fixed task workspace, expressed relative to the calibrated Panda base.
    # These are not object positions or a dangerous-region annotation.
    query_lower: tuple[float, float, float] = (.35, -.4, -.2)
    query_upper: tuple[float, float, float] = (1.15, .4, .9)

    def __post_init__(self):
        if self.variant not in ("push_drop", "brake_drop", "reverse_drop", "push_no_drop", "stationary_drop"):
            raise ValueError("unknown workbench variant")
        if (self.frequency != 20 or self.history < 2 or self.horizon < 1 or self.queries < 16
                or self.window_stride < 1 or self.horizon % self.window_stride or self.support_points < 16
                or self.image_size < 64 or not np.isfinite((self.duration_s, self.branch_at_s, self.camera_latency_s)).all()
                or self.camera_latency_s < 0 or self.duration_s < 4 or (self.clean_supervision and not self.interaction_data)
                or np.any(np.array(self.query_lower) >= np.array(self.query_upper))
                or (self.camera_period_s is not None and not .005<=self.camera_period_s<=.05)
                or not .05<=self.camera_min_depth_m<=.5
                or (self.depth_first and (not self.clean_supervision or self.camera_period_s is None))
                or (self.moving_arm and (not self.depth_first or self.variant != "push_drop"))
                or (self.motion_coverage and (not self.moving_arm or not self.varied))
                or (self.contact_diversity and not self.motion_coverage)
                or (self.fall_audit and not self.contact_diversity)
                or not np.isclose(self.branch_at_s * self.frequency / self.horizon,
                                  round(self.branch_at_s * self.frequency / self.horizon))):
            raise ValueError("invalid workbench timing or dimensions")


def make_environment(config: WorkbenchConfig):
    # Imported lazily so data/model tests do not require rendering or robosuite.
    from robosuite.environments.manipulation.lift import Lift
    from robosuite.controllers import load_controller_config
    from robosuite.utils.placement_samplers import UniformRandomSampler

    random = np.random.default_rng(config.seed)
    scene = dict(cube_y=float(random.uniform(-.008, .008)), cube_friction=float(random.uniform(.3, .7)),
                 release_at_s=float(random.uniform(2.9, 3.15)), fan_x=float(random.uniform(.015, .075)),
                 fan_y=float(random.uniform(-.025, .025)), fan_mass=float(random.uniform(.12, .22)))
    scene.update(push_command=.28, target_y=0., push_height=.825, fan_height=1.48, fan_scale=1., cube_mass=.08)
    if config.varied:
        scene.update(cube_y=float(random.uniform(-.025, .025)), cube_friction=float(random.uniform(.2, .8)),
                     release_at_s=float(random.uniform(1.9, 4.5)), fan_x=float(random.uniform(-.05, .18)),
                     fan_y=float(random.uniform(-.1, .1)), fan_mass=float(random.uniform(.1, .4)),
                     push_command=float(random.uniform(.18, .42)), target_y=float(random.uniform(-.018, .018)),
                     push_height=float(random.uniform(.822, .832)), fan_height=float(random.uniform(1.4, 1.7)),
                     fan_scale=float(random.uniform(.8, 1.2)), cube_mass=float(random.uniform(.04, .14)))
    if config.interaction_data:
        scene.update(release_at_s=float(random.uniform(2.3, 3.9)), fan_height=float(random.uniform(1.45, 1.76)),
                     fan_y=float(random.uniform(-.22, .22)), fan_scale=float(random.uniform(.75, 1.25)),
                     release_velocity=random.uniform([-.25, -.2, -.65], [.25, .2, 0]).tolist(),
                     release_angular_velocity=random.uniform(-2., 2., 3).tolist(),
                     fan_rotation=random.uniform([-.35, -.35, -1.5], [.35, .35, 1.5]).tolist())
    if config.motion_coverage:
        chunk_period = config.horizon / config.frequency
        anchor = random.integers(6, 10) * chunk_period
        scene.update(release_at_s=float(anchor - random.uniform(.115, .19) if config.seed % 3 else anchor + random.uniform(.02, .22)),
                     arm_period_s=float(random.uniform(1.35, 2.1)), arm_phase=float(random.uniform(-.7, .7)),
                     arm_direction=int(random.choice([-1, 1])),
                     fan_height=float(random.uniform(1.43, 1.77)))
    if config.contact_diversity:
        scene.update(release_at_s=float(anchor - random.uniform(.13, .19)),
                     fan_height=float(random.uniform(1.52, 1.75)),
                     fan_y=float(random.choice([-1, 1]) * random.uniform(.14, .24) if config.seed % 4
                                 else random.uniform(-.08, .08)),
                     release_velocity=random.uniform([-.32, -.34, -.85], [.32, .34, -.05]).tolist(),
                     release_angular_velocity=random.uniform(-3., 3., 3).tolist(),
                     fan_friction=float(random.uniform(.24, .65)))
    if config.fall_audit:
        scene.update(release_at_s=float(anchor - random.uniform(.16, .185)),
                     fan_height=float(random.uniform(1.57, 1.75)),
                     fan_x=float(random.uniform(-.03, .11)),
                     fan_y=float(random.choice([-1, 1]) * random.uniform(.12, .22)),
                     release_velocity=random.uniform([-.36, -.32, -.6], [.36, .32, -.11]).tolist())

    class PandaWorkbench(Lift):
        def _load_model(self):
            super()._load_model()
            if config.clean_supervision:
                visual = self.model.root.find('visual')
                if visual is None:
                    visual = ET.SubElement(self.model.root, 'visual')
                quality = visual.find('quality')
                if quality is None:
                    quality = ET.SubElement(visual, 'quality')
                quality.set('offsamples', '0')
            # Randomize parameters actually used in contact dynamics (table
            # friction alone can be overridden by a higher-priority cube geom).
            for geom in self.model.worldbody.iter("geom"):
                if geom.get("name") == "cube_g0":
                    geom.set("friction", f"{scene['cube_friction']} .005 .0001")
                    geom.set("mass", str(scene["cube_mass"]))
            rotation = camera_rotation(np.array([.8, -1.1, 1.65]), np.array([0, 0, 1.05]))
            quat = Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
            ET.SubElement(self.model.worldbody, "camera", name="workbench", pos=".8 -1.1 1.65",
                          quat=" ".join(map(str, quat)), fovy="60")
            body = ET.SubElement(self.model.worldbody, "body", name="falling_body",
                                 pos=f"{scene['fan_x']} {scene['fan_y']} {scene['fan_height']}")
            if config.interaction_data:
                quat = Rotation.from_euler("xyz", scene["fan_rotation"]).as_quat()[[3, 0, 1, 2]]
                body.set("quat", " ".join(map(str, quat)))
            ET.SubElement(body, "freejoint", name="falling_joint")
            for size, fraction in ((".04 .04 .035", .6), (".14 .02 .012", .2), (".02 .14 .012", .2)):
                size = " ".join(str(float(value) * scene["fan_scale"]) for value in size.split())
                ET.SubElement(body, "geom", type="box", size=size, mass=str(scene["fan_mass"] * fraction),
                              rgba=".4 .55 .7 1", friction=f"{scene.get('fan_friction', .4)} .005 .0001", group="0")
                # robosuite computes inertia from group 0, but normally renders
                # group 1 only. Match its collision/visual geometry convention.
                ET.SubElement(body, "geom", type="box", size=size, mass="0", contype="0", conaffinity="0",
                              rgba=".4 .55 .7 1", group="1")
            ET.SubElement(self.model.equality, "weld", name="release_mount", body1="falling_body", solref=".005 1")
            ET.SubElement(self.model.worldbody, "body", name="lidar_mount", pos=" ".join(map(str, LIDAR_POSITION)))

        def _pre_action(self, action, policy_step=False):
            hook = getattr(self, "physics_hook", None)
            if hook is not None:
                hook(self)
            super()._pre_action(action, policy_step)

    placement = UniformRandomSampler(name="WorkbenchPlacement", x_range=[-.004, .004],
                                      y_range=[scene["cube_y"] - .002, scene["cube_y"] + .002], rotation=[0, 0],
                                      ensure_object_boundary_in_range=False, ensure_valid_placement=True,
                                      reference_pos=[0, 0, .8], z_offset=.001)
    environment = PandaWorkbench(robots="Panda", controller_configs=load_controller_config(default_controller="OSC_POSE"),
                                 initialization_noise=None, table_friction=(scene["cube_friction"], .005, .0001),
                                 placement_initializer=placement, use_camera_obs=False, use_object_obs=False,
                                 has_renderer=False, has_offscreen_renderer=True, camera_names=list(CAMERAS),
                                 camera_heights=config.image_size, camera_widths=config.image_size,
                                 camera_depths=True, control_freq=config.frequency, hard_reset=False,
                                 ignore_done=True, horizon=10000)
    return environment, scene


def collect_workbench(config: WorkbenchConfig, output: Path) -> WorkbenchEpisode:
    import mujoco
    from robosuite.utils.camera_utils import get_real_depth_map

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    numpy_state = np.random.get_state()
    np.random.seed(config.seed)
    env = None
    try:
        env, scene = make_environment(config)
        env.reset()
        env.sim.forward()
        model, data = env.sim.model._model, env.sim.data._data
        if config.clean_supervision and model.vis.quality.offsamples != 0:
            raise ValueError('categorical supervision must not use multisample color interpolation')
        q_indices = np.r_[env.robots[0]._ref_joint_pos_indexes, env.robots[0]._ref_gripper_joint_pos_indexes]
        v_indices = np.r_[env.robots[0]._ref_joint_vel_indexes, env.robots[0]._ref_gripper_joint_vel_indexes]
        if not np.allclose(data.xpos[model.body("robot0_base").id], BASE_POSITION, atol=1e-8):
            raise ValueError("Panda base calibration differs from scene specification")
        cube_body = env.cube_body_id
        fan_body = model.body("falling_body").id
        mount_body = model.body("lidar_mount").id
        release_id = model.equality("release_mount").id
        fan_dof = int(model.jnt_dofadr[model.joint("falling_joint").id])
        # A fixed external LiDAR observes the full articulated robot as an
        # occluder. No robot body is removed from mj_ray's scene.
        lidar_rotation = camera_rotation(LIDAR_POSITION, np.array([0, 0, 1.])) @ np.diag([1, -1, -1])
        rig_quaternion = Rotation.from_matrix(lidar_rotation).as_quat()[[3, 0, 1, 2]]
        model.body_quat[mount_body] = rig_quaternion
        mujoco.mj_forward(model, data)
        lidar_config = LidarConfig(mounting_roll_deg=0, mount_height_m=0)
        correspondences = {}

        def offline_label(stamp, geom, hit):
            body = int(model.geom_bodyid[geom])
            correspondences[stamp] = (body, data.xmat[body].reshape(3, 3).T @ (hit - data.xpos[body]))

        lidar = RollingLidar(lidar_config, seed=config.seed + 91000, labels_only_callback=offline_label)
        random = np.random.default_rng(config.seed + 92000)
        depth_random = np.random.default_rng(config.seed + 93000)
        q_sigma = np.r_[np.full(7, .0002), np.full(2, .00005)]
        v_sigma = np.r_[np.full(7, .002), np.full(2, .0005)]
        encoder_bias = random.normal(0, q_sigma * .5)
        last_encoder = None
        scans, clouds, encoder_records, dense_truth = [], [], [], []
        robot_bodies = {i for i in range(model.nbody) if model.body(i).name.startswith(("robot0_", "gripper0_"))}
        contacts = []
        support_contacts = []
        release_enabled = config.variant != "push_no_drop"
        released = False

        def physics_hook(_):
            nonlocal last_encoder, released
            now = float(data.time)
            if release_enabled and not released and now >= scene["release_at_s"]:
                model.eq_active[release_id] = 0
                if config.interaction_data:
                    data.qvel[fan_dof:fan_dof+3] = scene["release_velocity"]
                    data.qvel[fan_dof+3:fan_dof+6] = scene["release_angular_velocity"]
                released = True
            measured = np.r_[data.qpos[q_indices] + encoder_bias + random.normal(0, q_sigma),
                             data.qvel[v_indices] + random.normal(0, v_sigma)]
            last_encoder = (now, measured)
            encoder_records.append(np.r_[now, now + .002, measured])
            dense_truth.append(np.r_[now, data.qpos[q_indices], data.qvel[v_indices],
                                     data.xpos[cube_body], data.xpos[fan_body]])
            # Offline collision scoring uses the physics rate, not only 20 Hz
            # snapshots, where short impacts could otherwise disappear.
            for contact in data.contact[:data.ncon]:
                pair = {int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])}
                if fan_body in pair and pair.intersection(robot_bodies):
                    contacts.append(now)
                if config.motion_coverage and fan_body in pair and pair - {fan_body} - robot_bodies:
                    support_contacts.append(now)
            for scan in lidar.advance(model, data, mount_body):
                scans.append(scan)
                points = scan.points_sensor @ lidar_rotation.T + LIDAR_POSITION - BASE_POSITION
                clouds.append(PointCloud(points, scan.point_times, scan.intensity, scan.capture_start, scan.capture_end, scan.available_at))
            if config.camera_period_s is not None and (not all_camera_times or now-all_camera_times[-1][0]>=config.camera_period_s-1e-8):
                capture_camera()

        env.physics_hook = physics_hook
        fk_data = mujoco.MjData(model)
        # This store is confined to ray-to-material supervision. Sensor query
        # creation below never reads it or object identities.
        offline_camera_states = {}
        offline_camera_materials = {}
        fused_clouds = []
        fused_materials = []
        fused_references = []
        camera_pending, delivered_camera = [], None
        observed, actual_joints, physical_poses, sampled_times, issued_chunks = [], [], [], [], {}
        controls = []
        point_materials = []
        physical_velocities = []
        physical_qpos, physical_qvel = [], []
        all_rgb, all_depth, all_camera_times = [], [], []
        camera_poses = []
        max_kinematic_error = 0.

        def capture_camera():
            nonlocal delivered_camera
            now = float(data.time)
            mujoco.mj_forward(model, data)
            if last_encoder is None:
                measured = np.r_[data.qpos[q_indices] + encoder_bias + random.normal(0, q_sigma),
                                 data.qvel[v_indices] + random.normal(0, v_sigma)]
                captured = now
            else:
                captured, measured = last_encoder
                if config.moving_arm and captured + .002 > now + 1e-8 and len(encoder_records) >= 2:
                    captured, measured = encoder_records[-2][0], encoder_records[-2][2:]
                measured = measured.copy()
                measured[:9] += measured[9:] * (now - captured)
            fk_data.qpos[:] = model.qpos0
            fk_data.qpos[q_indices] = measured[:9]
            mujoco.mj_forward(model, fk_data)
            rgb_list, depth_list, poses, intrinsics = [], [], [], []
            offline_views = []
            for camera in CAMERAS:
                image, normalized_depth = env.sim.render(config.image_size, config.image_size, camera_name=camera, depth=True)
                rgb_list.append(image[::-1].copy())
                metric = get_real_depth_map(env.sim, normalized_depth[::-1])
                noisy = np.round((metric + depth_random.normal(0, .002, metric.shape)) * 1000) / 1000
                valid = (metric > config.camera_min_depth_m) & (metric < 3.) & (depth_random.random(metric.shape) > .01)
                depth_list.append(np.where(valid, np.clip(noisy, .05, 3), 0).astype(np.float32))
                camera_id = model.camera(camera).id
                # Strictly offline supervision: the exact visual geometry that
                # produced this pixel, not a ray into simplified collision meshes.
                segmentation = env.sim.render(config.image_size, config.image_size, camera_name=camera,
                                               segmentation=True)[::-1].copy()
                true_pose = np.eye(4)
                true_pose[:3, :3] = data.cam_xmat[camera_id].reshape(3,3) @ np.diag([1,-1,-1])
                true_pose[:3, 3] = data.cam_xpos[camera_id]
                offline_views.append((segmentation, metric, true_pose, data.xpos.copy(), data.xmat.reshape(-1,3,3).copy()))
                if camera == "workbench":
                    pose = np.eye(4)
                    pose[:3, :3] = camera_rotation(np.array([.8, -1.1, 1.65]), np.array([0, 0, 1.05])) @ np.diag([1, -1, -1])
                    pose[:3, 3] = np.array([.8, -1.1, 1.65]) - BASE_POSITION
                else:
                    pose = np.eye(4)
                    pose[:3, :3] = fk_data.cam_xmat[camera_id].reshape(3, 3) @ np.diag([1, -1, -1])
                    pose[:3, 3] = fk_data.cam_xpos[camera_id] - BASE_POSITION
                focal = .5 * config.image_size / np.tan(np.deg2rad(model.cam_fovy[camera_id]) / 2)
                intrinsics.append([[focal, 0, (config.image_size - 1) / 2],
                                   [0, focal, (config.image_size - 1) / 2], [0, 0, 1]])
                poses.append(pose)
            camera_pending.append(dict(rgb=np.array(rgb_list), depth=np.array(depth_list), camera_pose=np.array(poses),
                                       camera_intrinsic=np.array(intrinsics), captured_at=now, available_at=now + config.camera_latency_s,
                                       frame=len(all_rgb)))
            offline_camera_states[len(all_rgb)] = data.qpos.copy()
            offline_camera_materials[len(all_rgb)] = offline_views
            all_rgb.append(np.array(rgb_list))
            all_depth.append(np.array(depth_list))
            all_camera_times.append([now, now + config.camera_latency_s])
            if config.moving_arm:
                camera_poses.append(np.array(poses))
            return captured, measured

        def deliver_camera(now):
            nonlocal delivered_camera
            while camera_pending and camera_pending[0]["available_at"] <= now + 1e-8:
                delivered_camera = camera_pending.pop(0)
                dense, refs = depth_points(delivered_camera["depth"], delivered_camera["camera_pose"],
                                           delivered_camera["camera_intrinsic"], delivered_camera["frame"])
                # Retain enough background for temporal nearest-neighbor
                # context; selection is entirely based on measured geometry.
                in_workspace = np.all((dense >= config.query_lower) & (dense <= config.query_upper), axis=1)
                dense, refs = dense[in_workspace], refs[in_workspace]
                stamps = np.full(len(dense), delivered_camera["captured_at"])
                if clouds:
                    scan = clouds[-1]
                    rows = np.arange(len(scan.point_times))
                    if config.depth_first:
                        rows = rows[depth_gap_returns(scan.points_world, scan.point_times, delivered_camera, now)]
                    dense = np.concatenate((dense, scan.points_world[rows]))
                    refs = np.concatenate((refs, np.column_stack((np.full(len(rows), -1),
                        np.full(len(rows), len(clouds)-1), rows, np.zeros(len(rows))))))
                    stamps = np.r_[stamps, scan.point_times[rows]]
                fused_clouds.append(PointCloud(dense, stamps, np.ones(len(dense)),
                                               float(stamps.min(initial=now)), float(stamps.max(initial=0.)), now))
                fused_references.append(refs.astype(int))

        def sample_surface(count):
            points = fused_clouds[-1].points_world
            previous = fused_clouds[-3].points_world if len(fused_clouds) >= 3 else None
            if config.depth_first:
                return depth_first_queries(points, fused_references[-1], config.query_lower, config.query_upper, count, previous)
            return stratified_queries(points, config.query_lower, config.query_upper, count, previous)

        def observe():
            nonlocal delivered_camera, max_kinematic_error
            now = float(data.time)
            mujoco.mj_forward(model,data)
            if config.camera_period_s is None or not all_camera_times:
                captured, measured = capture_camera()
            else:
                captured, measured = last_encoder
                measured = measured.copy()
                measured[:9] += measured[9:]*(now-captured)
            fk_data.qpos[:] = model.qpos0
            fk_data.qpos[q_indices] = measured[:9]
            mujoco.mj_forward(model,fk_data)
            deliver_camera(now)
            current = dict(joint_state=measured, encoder_captured_at=captured, encoder_age=now-captured,
                           fk_eef=fk_data.site_xpos[env.robots[0].eef_site_id].copy())
            if delivered_camera is not None and clouds:
                cloud = fused_clouds[-1]
                if ((cloud.points_world >= config.query_lower) & (cloud.points_world <= config.query_upper)).all(axis=1).any():
                    indices, valid = sample_surface(config.queries)
                    current.update(queries=cloud.points_world[indices], query_age=now - cloud.point_times[indices], point_valid=valid,
                                   neighborhoods=neighborhood_features(fused_clouds[-config.history:], cloud.points_world[indices], now=now),
                                   query_reference=fused_references[-1][indices])
                    if config.interaction_data:
                        support_index, support_valid = sample_surface(config.support_points)
                        support_ref = fused_references[-1][support_index]
                        color = np.zeros((config.support_points, 3))
                        color_valid = support_ref[:, 0] >= 0
                        for j in np.flatnonzero(color_valid):
                            view, frame, row, column = support_ref[j]
                            color[j] = all_rgb[frame][view, row, column] / 255.
                        current["temporal_support"] = np.column_stack((cloud.points_world[support_index], color,
                            now - cloud.point_times[support_index], support_valid, color_valid))
                    # Short history at initialization is not a training window.
                    if current["neighborhoods"].shape[0] != config.history:
                        current.pop("queries")
                    current.update({key: delivered_camera[key] for key in ("rgb", "depth", "camera_pose", "camera_intrinsic")})
                    current["camera_age"] = np.full(2, now - delivered_camera["captured_at"])
                    current["camera_valid"] = np.ones(2, dtype=bool)
                    material = []
                    for ref in current["query_reference"]:
                        view, frame, row, column = ref
                        if view < 0:
                            material.append(correspondences[float(clouds[frame].point_times[row])])
                            continue
                        segmentation, metric, true_pose, body_position, body_rotation = offline_camera_materials[frame][view]
                        object_type, geom_id = segmentation[row,column]
                        optical = np.linalg.solve(delivered_camera["camera_intrinsic"][view], [column, row, 1.])
                        if object_type != int(mujoco.mjtObj.mjOBJ_GEOM) or geom_id < 0:
                            # No material correspondence -> no geometric label.
                            material.append((-1, np.zeros(3)))
                        else:
                            body = int(model.geom_bodyid[geom_id])
                            point = true_pose[:3,:3] @ (optical * metric[row,column]) + true_pose[:3,3]
                            local = body_rotation[body].T @ (point - body_position[body])
                            material.append((body, local))
                    point_materials.append(material)
                else:
                    point_materials.append(None)
            else:
                point_materials.append(None)
            observed.append(current)
            actual_joints.append(np.r_[data.qpos[q_indices].copy(), data.qvel[v_indices].copy()])
            physical_poses.append((data.xpos.copy(), data.xmat.reshape(-1, 3, 3).copy()))
            if config.clean_supervision:
                physical_qpos.append(data.qpos.copy())
                physical_qvel.append(data.qvel.copy())
            if config.interaction_data:
                velocity = np.zeros((model.nbody, 6))
                for body in range(model.nbody):
                    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity[body], 0)
                physical_velocities.append(velocity)
            sampled_times.append(now)
            q_check = mujoco.MjData(model)
            q_check.qpos[:] = data.qpos
            mujoco.mj_forward(model, q_check)
            max_kinematic_error = max(max_kinematic_error, float(np.max(np.abs(q_check.xpos - data.xpos))))

        observe()
        step_count = int(round(config.duration_s * config.frequency))
        for step in range(step_count):
            if step % config.horizon == 0:
                # Issue the full chunk using only this moment's proprioception.
                # Never reconstruct a "plan" from future feedback-dependent commands.
                now = step / config.frequency
                actions = np.zeros((config.horizon, 7))
                actions[:, -1] = 1
                for k in range(config.horizon):
                    future = now + (k + 1) / config.frequency
                    if future < 1.6:
                        goal = np.array([-.10, scene["target_y"], scene["push_height"]])
                        actions[k, :3] = np.clip((goal - observed[-1]["fk_eef"]) / (.025 * config.horizon), -.65, .65)
                    else:
                        actions[k, 0] = scene["push_command"] if future < 4.4 else 0
                        actions[k, 2] = np.clip((scene["push_height"] - observed[-1]["fk_eef"][2]) / (.025 * config.horizon), -.3, .3)
                    if config.moving_arm and 1.8 <= future < 4.65:
                        phase = (future - 1.8) * 2 * np.pi / scene.get("arm_period_s", 1.6) + scene.get("arm_phase", 0.)
                        actions[k, :3] = [.24 * np.cos(phase), scene.get("arm_direction", 1) * .19 * np.sin(phase), .16 * np.cos(phase)]
                    if now >= config.branch_at_s - 1e-8:
                        if config.variant == "brake_drop":
                            actions[k, :3] = 0
                        elif config.variant == "reverse_drop":
                            actions[k, :3] = [-scene["push_command"], 0, 0]
                    if config.variant == "stationary_drop":
                        actions[k, :6] = 0
                issued_chunks[step] = actions.copy()
            action = issued_chunks[step - step % config.horizon][step % config.horizon]
            controls.append(action.copy())
            env.step(action)
            observe()
        names = INTERACTION_INPUT_NAMES if config.interaction_data else INPUT_NAMES
        inputs = {name: [] for name in names}
        targets_joint, targets_points, targets_velocity, masks, labels, decisions, chunks = [], [], [], [], [], [], []
        current_points, current_velocities, endpoint_velocities, current_masks, horizon_valid = [], [], [], [], []
        skipped = []
        steps = range(0, step_count, config.window_stride) if config.interaction_data else issued_chunks
        for step in steps:
            issued_step = step - step % config.horizon
            remaining = config.horizon - step % config.horizon
            if issued_step + config.horizon > step_count:
                continue
            actions = np.zeros((config.horizon, 7))
            actions[:remaining] = issued_chunks[issued_step][step - issued_step:]
            history = observed[max(0, step - config.history + 1):step + 1]
            if len(history) != config.history or any("queries" not in item for item in history):
                skipped.append(dict(step=step, reason="sensor history not yet delivered"))
                continue
            for key in ("joint_state", "encoder_age", "rgb", "depth", "camera_pose", "camera_intrinsic", "camera_age", "camera_valid"):
                inputs[key].append(np.array([item[key] for item in history]))
            inputs["past_actions"].append(np.array(controls[step - config.history + 1:step]))
            if config.interaction_data:
                inputs["temporal_support"].append(np.array([item["temporal_support"] for item in history]))
            for key in ("queries", "query_age", "neighborhoods", "point_valid"):
                inputs[key].append(observed[step][key])
            material = point_materials[step]
            bodies = np.array([body for body, _ in material])
            label_valid = bodies >= 0
            bodies = np.maximum(bodies, 0)
            local = np.array([point for _, point in material])
            trajectory = []
            future_indices = np.minimum(np.arange(step, step + config.horizon + 1), step + remaining)
            instant_velocity = []
            for future in future_indices:
                xyz, rotation = physical_poses[future]
                offset = np.einsum("nij,nj->ni", rotation[bodies], local)
                trajectory.append(xyz[bodies] - BASE_POSITION + offset)
                if config.interaction_data:
                    body_velocity = physical_velocities[future][bodies]
                    instant_velocity.append(body_velocity[:, 3:] + np.cross(body_velocity[:, :3], offset))
            trajectory = np.array(trajectory)
            targets_points.append(trajectory[1:])
            targets_velocity.append(np.diff(trajectory, axis=0) * config.frequency)
            targets_joint.append(np.array(actual_joints)[future_indices[1:]])
            mask = np.ones((config.horizon, config.queries))
            mask[:, ~label_valid] = 0
            time = sampled_times[step]
            if release_enabled and time < scene["release_at_s"] + .12:
                future_times = time + np.arange(1, config.horizon + 1) / config.frequency
                mask[:, bodies == fan_body] = (future_times < scene["release_at_s"])[:, None]
            if config.interaction_data:
                known = label_valid.copy()
                observed_release = time - observed[step]["query_age"] > scene["release_at_s"] + .08
                if release_enabled:
                    known[bodies == fan_body] &= (observed_release | (time < scene["release_at_s"]))[bodies == fan_body]
                    mask[:, bodies == fan_body] = ((time + np.arange(1, config.horizon + 1) / config.frequency < scene["release_at_s"])[:, None]
                                                  | observed_release[bodies == fan_body][None]) * label_valid[bodies == fan_body]
                valid_steps = np.arange(config.horizon) < remaining
                mask *= valid_steps[:, None]
                current_points.append(trajectory[0])
                current_velocities.append(instant_velocity[0])
                endpoint_velocities.append(instant_velocity[1:])
                current_masks.append(known.astype(float))
                horizon_valid.append(valid_steps.astype(float))
            masks.append(mask)
            labels.append(np.where(bodies == fan_body, 2, np.where(bodies == cube_body, 1,
                                   np.where(np.isin(bodies, list(robot_bodies)), 3, 0))))
            decisions.append(time)
            chunks.append(actions)
        protocol = CLEAN_INTERACTION_PROTOCOL if config.clean_supervision else INTERACTION_PROTOCOL if config.interaction_data else PROTOCOL
        if config.clean_supervision and config.camera_period_s is not None:
            protocol = HIGH_RATE_PROTOCOL
            if config.camera_min_depth_m>.05:
                protocol = RANGE_CAMERA_PROTOCOL
        if config.depth_first:
            protocol = DEPTH_FIRST_PROTOCOL
        if config.moving_arm:
            protocol = MOVING_DEPTH_PROTOCOL
        if config.motion_coverage:
            protocol = MOTION_COVERAGE_PROTOCOL
        if config.contact_diversity:
            protocol = CONTACT_DIVERSITY_PROTOCOL
        if config.fall_audit:
            protocol = FALL_AUDIT_PROTOCOL
        metadata = dict(protocol=protocol, family_id=f"panda-family-{config.seed}", config=asdict(config), scene_offline=scene,
                        source="scripted issued OSC chunks; not pi0.5", robot="robosuite Panda with Panda gripper",
                        cameras=list(CAMERAS), camera_orientation="top-left RGB and aligned metric depth; no segmentation input",
                        robot_state="9 encoder positions and 9 measured velocities; noise assumptions, 2 ms delivery",
                        frame="fixed calibrated robot base; wrist pose from noisy encoder FK, not simulator camera truth",
                        lidar=asdict(lidar_config), skipped_decisions=skipped, contact_times_s=sorted(set(contacts)),
                        label_clock_max_error_m=max_kinematic_error, control_scale_translation_m=.05,
                        control_scale_rotation_rad=.5, drop_enabled=release_enabled,
                        self_occlusion="all Panda robot geometries participate in LiDAR first-return and camera rendering",
                        target_velocity="material displacement divided by interval; interval-average velocity",
                        supervision_render_offsamples=int(model.vis.quality.offsamples),
                        limitations=["scripted action source; VLA has not been run", "approximate rolling scan and synthetic sensor noise",
                                     "camera physics does not model rolling shutter or photometric sensor calibration"])
        if config.motion_coverage:
            metadata['environment_contact_times_offline_s'] = sorted(set(support_contacts))
        extra = {}
        if config.interaction_data:
            extra = dict(current_points=np.array(current_points, dtype=np.float32), current_velocity=np.array(current_velocities, dtype=np.float32),
                         endpoint_velocity=np.array(endpoint_velocities, dtype=np.float32), current_mask=np.array(current_masks, dtype=np.float32),
                         horizon_valid=np.array(horizon_valid, dtype=np.float32))
        episode = WorkbenchEpisode({name: np.array(value, dtype=np.uint8 if name == "rgb" else np.float32) if config.interaction_data
                                   else np.array(value) for name, value in inputs.items()}, np.array(chunks),
                                   np.array(targets_joint), np.array(targets_points), np.array(targets_velocity),
                                   np.array(masks), np.array(labels), np.array(decisions), metadata, **extra)
        episode.save(output / "episode.npz")
        (output / "scene.xml").write_text(env.sim.model.get_xml(), encoding="utf-8")
        if config.clean_supervision:
            mujoco.mj_saveModel(model, str(output/'scene.mjb'), None)
        extra_sensor = dict(camera_pose=np.array(camera_poses)) if config.moving_arm else {}
        np.savez_compressed(output / "sensors.npz", rgb=np.array(all_rgb), depth=np.array(all_depth),
                            camera_times=np.array(all_camera_times), encoders=np.array(encoder_records),
                            points_sensor=np.concatenate([scan.points_sensor for scan in scans]),
                            point_times=np.concatenate([scan.point_times for scan in scans]),
                            intensity=np.concatenate([scan.intensity for scan in scans]),
                            scan_lengths=np.array([len(scan.point_times) for scan in scans]),
                            scan_times=np.array([[scan.capture_start, scan.capture_end, scan.available_at] for scan in scans]),
                            **extra_sensor)
        offline_extra = dict(qpos=np.array(physical_qpos), qvel=np.array(physical_qvel),
                             body_velocity=np.array(physical_velocities)) if config.clean_supervision else {}
        if config.camera_period_s is not None:
            offline_extra['camera_qpos'] = np.array([offline_camera_states[frame] for frame in range(len(all_rgb))])
        np.savez_compressed(output / "offline_truth.npz", **offline_extra, joints=np.array(actual_joints), times=np.array(sampled_times),
                            query_references=np.array([observed[int(round(time*config.frequency))]["query_reference"] for time in decisions]),
                            dense_state=np.array(dense_truth), body_names=np.array([model.body(i).name for i in range(model.nbody)]),
                            body_positions=np.array([pose[0] for pose in physical_poses]), body_rotations=np.array([pose[1] for pose in physical_poses]),
                            controls=np.array(controls), issued_steps=np.array(list(issued_chunks)), issued_chunks=np.array(list(issued_chunks.values())))
        return episode
    finally:
        if env is not None:
            env.close()
        np.random.set_state(numpy_state)
