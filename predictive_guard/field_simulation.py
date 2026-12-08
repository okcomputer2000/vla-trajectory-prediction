"""Contact-rich 3D episodes with separate sensor and offline supervision paths."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .field_data import FieldEpisode, PROTOCOL, neighborhood_features, select_queries
from .perception import ImuSample, InertialNoise, LidarInertialEstimator
from .radar import LidarConfig, RollingLidar


@dataclass(frozen=True)
class PushDropConfig:
    seed: int
    offset: bool = False
    duration_s: float = 3.4
    period_s: float = 0.1
    history_steps: int = 4
    horizon: int = 7
    queries: int = 192
    density_fraction: float = 1.0
    branch_at_s: float | None = None
    continuation: str = "continue"
    enable_drop: bool = True
    stationary: bool = False

    def __post_init__(self) -> None:
        if (not np.isfinite((self.period_s, self.duration_s, self.density_fraction)).all()
                or self.period_s <= 0 or self.duration_s <= 0 or self.history_steps < 2
                or self.horizon < 1 or self.queries < 16 or not 0 < self.density_fraction <= 1):
            raise ValueError("invalid push/drop sampling configuration")
        if (self.duration_s < (self.history_steps + self.horizon + 1) * self.period_s
                or not np.isclose(self.period_s / .005, round(self.period_s / .005))
                or not np.isclose(self.duration_s / self.period_s, round(self.duration_s / self.period_s))):
            raise ValueError("duration must cover a full window and clocks must align with physics steps")
        if self.continuation not in ("continue", "brake", "reverse"):
            raise ValueError("unsupported action continuation")
        if self.branch_at_s is None:
            if self.continuation != "continue":
                raise ValueError("changed continuation requires a branch timestamp")
        elif (not np.isfinite(self.branch_at_s) or not 0.4 < self.branch_at_s < self.duration_s
              or not np.isclose(self.branch_at_s / self.period_s, round(self.branch_at_s / self.period_s))):
            raise ValueError("branch must lie on the control timeline after initial motion")
        if self.stationary and self.continuation != "continue":
            raise ValueError("stationary episodes cannot also request an action branch")


def push_drop_commands(config: PushDropConfig, speed: float) -> np.ndarray:
    """Control references, not executed poses; branches share their whole past."""
    commands = np.zeros((int(round(config.duration_s / config.period_s)), 2))
    if config.stationary:
        return commands
    for step in range(len(commands)):
        now = step * config.period_s
        if now >= 0.4:
            commands[step] = (speed * (1 + 0.10 * np.sin(step * 0.28)), 0.015 * np.sin(step * 0.19))
        if config.branch_at_s is not None and now >= config.branch_at_s - 1e-9:
            if config.continuation == "brake":
                commands[step] = 0
            elif config.continuation == "reverse":
                commands[step] = (-0.5 * speed, 0)
    return commands


ROBOT_BOXES = (
    ((0.0, 0.0, 0.0), (0.26, 0.24, 0.20)),
    ((-0.08, 0.0, 0.55), (0.10, 0.12, 0.55)),
    ((0.23, 0.0, 0.28), (0.21, 0.08, 0.035)),
    ((0.40, 0.0, 0.42), (0.04, 0.28, 0.15)),
)


def collect_push_drop(config: PushDropConfig, *, sensor_archive: str | Path | None = None) -> FieldEpisode:
    import mujoco

    random = np.random.default_rng(config.seed)
    mass = float(random.uniform(9, 13))
    table_mass = float(random.uniform(2.5, 5))
    friction = float(random.uniform(0.04, 0.10))
    speed = float(random.uniform(0.65, 0.9))
    release_at = float(random.uniform(1.45, 1.85))
    fan_x = float(random.uniform(0.95, 1.25))
    fan_y = float(random.uniform(0.85, 1.15) if config.offset else random.uniform(-0.10, 0.10))
    table_x = float(random.uniform(1.00, 1.08))
    robot_geoms = "".join(f'<geom name="robot_{index}" type="box" pos="{" ".join(map(str, center))}" size="{" ".join(map(str, half))}" mass="{mass / 4}" rgba="0.2 0.4 0.8 1"/>'
                          for index, (center, half) in enumerate(ROBOT_BOXES))
    legs = "".join(f'<geom type="box" pos="{side_x} {side_y} -0.39" size="0.035 0.035 0.33" mass="{table_mass / 8}"/>'
                   for side_x in (-0.32, 0.32) for side_y in (-0.34, 0.34))
    xml = f'''<mujoco model="push_table_falling_fan">
    <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
    <default><geom friction="{friction} 0.005 0.0001" rgba="0.65 0.65 0.65 1" solref="0.01 1"/><joint damping="0.2"/></default>
    <worldbody><geom type="plane" size="0 0 0.1"/>
      <geom type="box" pos="4.5 0 1.5" size="0.1 3 1.5"/>
      <geom type="box" pos="-2 0 1.5" size="0.1 3 1.5"/>
      <geom type="box" pos="1.2 2.4 1.5" size="3.4 0.1 1.5"/>
      <geom type="box" pos="1.2 -2.4 1.5" size="3.4 0.1 1.5"/>
      <body name="robot" pos="0 0 0.2">
        <joint name="rx" type="slide" axis="1 0 0"/><joint name="ry" type="slide" axis="0 1 0"/>
        <joint name="rz" type="slide" axis="0 0 1"/><joint name="ryaw" type="hinge" axis="0 0 1" damping="20"/>
        {robot_geoms}
      </body>
      <body name="table" pos="{table_x} 0 0.72"><freejoint/>
        <geom name="table_top" type="box" size="0.40 0.44 0.06" mass="{table_mass / 2}" rgba="0.7 0.5 0.3 1"/>{legs}
      </body>
      <body name="fan" pos="{fan_x} {fan_y} 2.45"><freejoint/>
        <geom type="box" size="0.12 0.12 0.08" mass="0.6" rgba="0.6 0.6 0.7 1"/>
        <geom type="box" size="0.43 0.07 0.025" mass="0.15" rgba="0.6 0.6 0.7 1"/>
        <geom type="box" size="0.07 0.43 0.025" mass="0.15" rgba="0.6 0.6 0.7 1"/>
      </body>
    </worldbody>
    <equality><weld name="ceiling_mount" body1="fan" solref="0.005 1"/></equality>
    <actuator><motor joint="rx"/><motor joint="ry"/></actuator></mujoco>'''
    model, data = mujoco.MjModel.from_xml_string(xml), None
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    robot_body, table_body, fan_body = (model.body(name).id for name in ("robot", "table", "fan"))
    lidar_config = LidarConfig(density_fraction=config.density_fraction, mounting_roll_deg=0,
                               mounting_pitch_deg=90, mount_height_m=1.15, mount_forward_m=0.12)
    estimator = LidarInertialEstimator(lidar_config, initial_body_height_m=0.2)
    labels_by_time: dict[float, tuple[int, np.ndarray]] = {}

    def labels_only_return(stamp: float, geom: int, hit: np.ndarray) -> None:
        body = int(model.geom_bodyid[geom])
        material = data.xmat[body].reshape(3, 3).T @ (hit - data.xpos[body])
        labels_by_time[stamp] = (body, material)

    lidar = RollingLidar(lidar_config, seed=config.seed + 50123, labels_only_callback=labels_only_return)
    noise = InertialNoise()
    inertial_random = np.random.default_rng(config.seed + 81231)
    acceleration_bias = inertial_random.normal(0, noise.acceleration_bias_std, 3)
    gyro_bias = inertial_random.normal(0, noise.gyro_bias_std, 3)
    imu_pending, scan_pending, scans, imu_records, clouds = [], [], [], [], []
    measured_robot, true_robot, body_poses, controls, frames, contacts, table_positions = [], [], [], [], [], [], []
    truth_times, kinematic_errors = [], []
    commands = push_drop_commands(config, speed)

    def observe() -> None:
        now = float(data.time)
        state, position_std, _, ego_valid = estimator.estimate(now)
        yaw = Rotation.from_matrix(estimator.rotation).as_euler("xyz")[2]
        measured_robot.append(np.r_[state, yaw, estimator.angular_velocity[2]])
        true_robot.append(np.r_[data.xpos[robot_body], data.qvel[:3], data.qpos[3], data.qvel[3]])
        truth_times.append(now)
        kinematic_errors.append(float(np.linalg.norm(data.xpos[robot_body] - (data.qpos[:3] + [0, 0, .2]))))
        body_poses.append((data.xpos.copy(), data.xmat.reshape(-1, 3, 3).copy()))
        table_positions.append(data.xpos[table_body].copy())
        if len(clouds) < config.history_steps or len(measured_robot) < config.history_steps:
            frames.append(None)
            return
        cloud = clouds[-1]
        if not len(cloud.point_times):
            frames.append(None)
            return
        indices, valid = select_queries(cloud, count=config.queries, reference_time=now)
        queries = cloud.points_world[indices]
        history = clouds[-config.history_steps:]
        sampled = np.linspace(0, len(cloud.points_world) - 1, min(512, len(cloud.points_world)), dtype=int)
        coverage = np.zeros((512, 3))
        coverage[:len(sampled)] = cloud.points_world[sampled]
        coverage_valid = np.arange(512) < len(sampled)
        origin = state[:3] + estimator.rotation @ np.array([0.12, 0, 1.15])
        observed = dict(times=now, robot=np.array(measured_robot[-config.history_steps:]),
                        past_actions=np.array(controls[-config.history_steps + 1:]), queries=queries,
                        query_age=now - cloud.point_times[indices],
                        neighborhoods=neighborhood_features(history, queries, now=now), valid=valid,
                        coverage_points=coverage, coverage_valid=coverage_valid, sensor_origin=origin,
                        ego_valid=ego_valid, position_std_m=float(max(position_std)), latest_scan_at=cloud.capture_end)
        material = [labels_by_time[float(stamp)] for stamp in cloud.point_times[indices]]
        frames.append((observed, material))

    observe()
    for step, command in enumerate(commands):
        controls.append(command)
        for substep in range(round(config.period_s / model.opt.timestep)):
            now = float(data.time)
            if config.enable_drop and now >= release_at:
                model.eq_active[0] = 0
            estimated_velocity = estimator.estimate(now)[0][3:5]
            data.ctrl[:] = np.clip(45 * (command - estimated_velocity), -55, 55)
            mujoco.mj_step(model, data)
            # mj_step integrates qpos/time after evaluating Cartesian quantities.
            # Refresh them before timestamped sensors, contacts and offline labels.
            mujoco.mj_forward(model, data)
            if any({int(model.geom_bodyid[data.contact[index].geom1]), int(model.geom_bodyid[data.contact[index].geom2])} == {robot_body, fan_body}
                   for index in range(data.ncon)):
                contacts.append(float(data.time))
            acceleration_bias += inertial_random.normal(0, noise.bias_walk_std * np.sqrt(model.opt.timestep), 3)
            orientation = data.xmat[robot_body].reshape(3, 3)
            sample = ImuSample(float(data.time), float(data.time + noise.latency_s),
                               orientation.T @ (data.qacc[:3] + np.array([0, 0, 9.81])) + acceleration_bias + inertial_random.normal(0, noise.acceleration_std, 3),
                               np.array([0, 0, data.qvel[3]]) + gyro_bias + inertial_random.normal(0, noise.gyro_std, 3))
            imu_pending.append(sample)
            imu_records.append(np.r_[sample.captured_at, sample.available_at, sample.specific_force, sample.angular_velocity])
            while imu_pending and imu_pending[0].available_at <= data.time + 1e-8:
                estimator.consume_imu(imu_pending.pop(0), now=float(data.time), stationary_initialization=data.time < 0.30)
            delivered = lidar.advance(model, data, robot_body)
            scans.extend(delivered)
            scan_pending.extend(delivered)
            while scan_pending and scan_pending[0].capture_end <= estimator.time + 1e-8:
                clouds.append(estimator.consume_scan(scan_pending.pop(0), now=float(data.time)))
        observe()
    observed_windows, actions, targets_robot, targets_points, targets_velocity, initial_velocity, materials, supervised = [], [], [], [], [], [], [], []
    for frame, payload in enumerate(frames):
        if payload is None or frame + config.horizon >= len(frames):
            continue
        observed, material = payload
        bodies = np.array([item[0] for item in material])
        local = np.array([item[1] for item in material])
        trajectory = []
        for future in range(frame, frame + config.horizon + 1):
            positions, rotations = body_poses[future]
            trajectory.append(positions[bodies] + np.einsum("nij,nj->ni", rotations[bodies], local))
        trajectory = np.array(trajectory)
        velocities = np.diff(trajectory, axis=0) / config.period_s
        observed_windows.append(observed)
        actions.append(commands[frame:frame + config.horizon])
        targets_robot.append(true_robot[frame + 1:frame + config.horizon + 1])
        targets_points.append(trajectory[1:])
        targets_velocity.append(velocities)
        previous_positions, previous_rotations = body_poses[frame - 1]
        previous = previous_positions[bodies] + np.einsum("nij,nj->ni", previous_rotations[bodies], local)
        initial_velocity.append((trajectory[0] - previous) / config.period_s)
        materials.append(np.where(bodies == fan_body, 2, np.where(bodies == table_body, 1, 0)))
        weight = np.ones((config.horizon, config.queries), dtype=np.float32)
        if config.enable_drop and observed["times"] < release_at + 0.12:
            future_times = observed["times"] + np.arange(1, config.horizon + 1) * config.period_s
            weight[:, bodies == fan_body] = (future_times < release_at)[:, None]
        supervised.append(weight)
    observations = {key: np.array([item[key] for item in observed_windows]) for key in observed_windows[0]}
    observations["supervision_mask"] = np.array(supervised)
    metadata = dict(protocol=PROTOCOL, config=asdict(config), lidar=asdict(lidar_config), table_displacement_m=float(np.linalg.norm(table_positions[-1] - table_positions[0])),
                    release_at=release_at, drop_enabled=config.enable_drop, fan_xyz=[fan_x, fan_y, 2.45], robot_mass=mass, table_mass=table_mass, friction=friction,
                    sensor_estimate_position_rmse_m=float(np.sqrt(np.mean((np.array(measured_robot)[:, :3] - np.array(true_robot)[:, :3]) ** 2))),
                    sensor_estimate_velocity_rmse_mps=float(np.sqrt(np.mean((np.array(measured_robot)[:, 3:6] - np.array(true_robot)[:, 3:6]) ** 2))),
                    action_source="scripted desired planar velocity; not pi0.5", geometry="rigid mobile box/pusher assembly, free table and fan; no articulated arm",
                    supervision="material correspondences and intervention censoring are offline-only; no body identity or release time in model inputs",
                    robot_boxes=ROBOT_BOXES, rays=lidar.emitted_rays,
                    table_positions=np.array(table_positions).tolist(), true_robot=np.array(true_robot).tolist(),
                    truth_sample_times_s=truth_times, label_clock_max_kinematic_error_m=max(kinematic_errors))
    if sensor_archive is not None:
        path = Path(sensor_archive)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, imu=np.array(imu_records),
                            points_sensor=np.concatenate([scan.points_sensor for scan in scans]),
                            point_times=np.concatenate([scan.point_times for scan in scans]),
                            intensity=np.concatenate([scan.intensity for scan in scans]),
                            scan_lengths=np.array([len(scan.point_times) for scan in scans]),
                            scan_times=np.array([[scan.capture_start, scan.capture_end, scan.available_at] for scan in scans]))
    return FieldEpisode(observations, np.array(actions), np.array(targets_robot), np.array(targets_points),
                        np.array(targets_velocity), np.array(initial_velocity), np.array(materials), np.unique(contacts),
                        f"push-drop-{config.seed}", metadata)
