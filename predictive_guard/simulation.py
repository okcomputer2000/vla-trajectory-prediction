"""MuJoCo planar mobile-robot/contact/pool testbed with real raycasting.

The robot and vehicle are simplified translating rigid spheres with force
controllers, contact and gravity. They are not a full car or Unitree robot.
The pool is a lowered floor; water fluid dynamics are not simulated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .data import Episode
from .radar import LidarConfig, PointCloudTracker, RollingLidar
from .perception import ImuSample, InertialNoise, LidarInertialEstimator, ObservedGroundMap


SCENARIOS = ("crossing", "braking", "impact", "pushing", "pool", "safe")
SOURCE = "mujoco/sensor-estimate-v2"
ACTION_IDENTITY = "mujoco/mobile/desired-world-velocity-mps/v1"
PERIOD = 0.05
ROBOT_INPUT_NAMES = ("x", "y", "z", "vx", "vy", "vz", "gravity_compensated_ax", "gravity_compensated_ay", "gravity_compensated_az",
                     "controller_force_command_x", "controller_force_command_y", *(f"lidar_sector_range_{index}" for index in range(12)),
                     *(f"lidar_sector_support_{index}" for index in range(12)), "lidar_age",
                     "position_std_x", "position_std_y", "position_std_z", "velocity_std_x", "velocity_std_y", "velocity_std_z",
                     "ego_estimate_valid", "ego_observation_age", "scan_registration_rank", "scan_registration_rmse")
OBJECT_INPUT_NAMES = ("x", "y", "z", "vx", "vy", "vz", "estimated_ax", "estimated_ay", "estimated_az",
                      "track_confidence", "track_age", "log_point_support")


@dataclass(frozen=True)
class SceneConfig:
    seed: int
    scenario: str
    steps: int = 100
    density_fraction: float = 1.0
    static_features: bool = True
    imu_noise: InertialNoise = field(default_factory=InertialNoise)


@dataclass
class SimulationRecord:
    episode: Episode
    metadata: dict
    clouds: list


def collect(config: SceneConfig) -> SimulationRecord:
    import mujoco

    if config.scenario not in SCENARIOS:
        raise ValueError("unknown simulation scenario")
    random = np.random.default_rng(config.seed)
    pool = config.scenario == "pool"
    pool_x = float(random.uniform(0.1, 0.6))
    floor = '<geom name="floor" type="plane" size="0 0 0.1"/>'
    if pool:
        floor = f'''<geom name="west" type="box" pos="{pool_x - 4} 0 -0.1" size="4 5 0.1"/>
        <geom name="east" type="box" pos="{pool_x + 5.8} 0 -0.1" size="4 5 0.1"/>
        <geom name="north" type="box" pos="{pool_x + 0.9} 3.0 -0.1" size="0.9 2.3 0.1"/>
        <geom name="south" type="box" pos="{pool_x + 0.9} -3.0 -0.1" size="0.9 2.3 0.1"/>
        <geom name="pool_bottom" type="box" pos="{pool_x + 0.9} 0 -0.9" size="0.9 0.7 0.1" rgba="0.1 0.3 0.6 1"/>'''
    mass = float(random.uniform(7, 15))
    cart_mass = float(random.uniform(2, 7))
    friction = float(random.uniform(0.01, 0.045))
    robot_y = float(random.uniform(-0.15, 0.15))
    cart_x, cart_y = float(random.uniform(-0.1, 0.4)), -1.2
    if config.scenario in {"braking", "impact", "pushing"}:
        cart_x, cart_y = float(random.uniform(-0.4, 0.1)), robot_y
    if config.scenario in {"pool", "safe"}:
        cart_x, cart_y = -0.3, 2.0
    structures = ""
    if config.static_features:
        west, east = float(random.uniform(-4.3, -3.6)), float(random.uniform(5.0, 7.0))
        south, north = float(random.uniform(-3.5, -2.6)), float(random.uniform(2.6, 3.5))
        structures = f'''<geom type="box" pos="{west} 0 0.8" size="0.1 4 0.8"/>
        <geom type="box" pos="{east} 0 0.8" size="0.1 4 0.8"/>
        <geom type="box" pos="0 {south} 0.8" size="8 0.1 0.8"/>
        <geom type="box" pos="0 {north} 0.8" size="8 0.1 0.8"/>'''
    xml = f'''<mujoco model="predictive_mobile_safety">
    <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
    <default><geom friction="{friction} 0.005 0.0001" rgba="0.65 0.65 0.65 1" solref="0.015 1"/>
    <joint damping="0.4"/></default>
    <worldbody>{floor}{structures}
      <body name="robot" pos="-1.8 {robot_y} 0.22">
        <joint name="rx" type="slide" axis="1 0 0"/><joint name="ry" type="slide" axis="0 1 0"/><joint name="rz" type="slide" axis="0 0 1"/>
        <geom name="robot_shape" type="sphere" size="0.22" mass="{mass}" rgba="0.2 0.4 0.8 1"/>
      </body>
      <body name="vehicle" pos="{cart_x} {cart_y} 0.24">
        <joint name="cx" type="slide" axis="1 0 0"/><joint name="cy" type="slide" axis="0 1 0"/><joint name="cz" type="slide" axis="0 0 1"/>
        <geom name="vehicle_shape" type="sphere" size="0.24" mass="{cart_mass}" rgba="0.8 0.6 0.4 1"/>
      </body>
    </worldbody>
    <actuator><motor joint="rx"/><motor joint="ry"/><motor joint="cx"/><motor joint="cy"/></actuator>
    </mujoco>'''
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    robot_body, vehicle_body = model.body("robot").id, model.body("vehicle").id
    robot_geom, cart_geom = model.geom("robot_shape").id, model.geom("vehicle_shape").id
    lidar_config = LidarConfig(density_fraction=config.density_fraction)
    lidar = RollingLidar(lidar_config, seed=config.seed + 50123)
    estimator = LidarInertialEstimator(lidar_config)
    terrain = ObservedGroundMap()
    tracker = PointCloudTracker()
    robot_states, object_states, truths_robot, truths_objects = [], [], [], []
    timestamps, observed, validity, applied = [], [], [], []
    physical_contact, fallen = [], []
    perception, raw_scans, imu_records, estimates = [], [], [], []
    imu_pending: list[ImuSample] = []
    scan_pending = []
    inertial_random = np.random.default_rng(config.seed + 81231)
    noise = config.imu_noise
    acceleration_bias = inertial_random.normal(0, noise.acceleration_bias_std, 3)
    gyro_bias = inertial_random.normal(0, noise.gyro_bias_std, 3)
    label_origin = np.array([-1.8, robot_y, 0.0])
    speed = float(random.uniform(0.8, 1.25))
    cart_speed = float(random.uniform(0.65, 1.0))
    disturbance_time = float(random.uniform(1.6, 2.6))
    impulse = float(random.uniform(45, 100))
    phase = float(random.uniform(-np.pi, np.pi))

    def actual_states() -> tuple[np.ndarray, np.ndarray]:
        robot = np.r_[data.xpos[robot_body] - label_origin, data.qvel[:3]]
        vehicle = np.r_[data.xpos[vehicle_body] - label_origin, data.qvel[3:6]]
        return robot, vehicle

    def observe() -> None:
        actual_robot, actual_vehicle = actual_states()
        estimated, position_std, velocity_std, ego_valid = estimator.estimate(float(data.time))
        sectors = estimator.sectors(estimated[:3], data.time)
        measured_robot = np.r_[estimated, estimator.acceleration, data.ctrl[:2], sectors,
                               position_std, velocity_std, float(ego_valid), data.time - estimator.time,
                               estimator.registration_rank, estimator.registration_rmse]
        tracked, valid, captured = tracker.observe(data.time)
        truth_object = tracked.copy()
        truth_object[:6] = actual_vehicle
        truth_robot = measured_robot.copy()
        truth_robot[:6] = actual_robot
        robot_states.append(measured_robot)
        object_states.append(tracked[None])
        truths_robot.append(truth_robot)
        truths_objects.append(truth_object[None])
        timestamps.append(float(data.time))
        observed.append([captured])
        validity.append([valid])
        perception.append(terrain.snapshot(now=float(data.time), position_std=position_std, velocity_std=velocity_std,
                                           ego_valid=ego_valid, ego_observed_at=estimator.time))
        estimates.append({"ego_valid": ego_valid, "position_std_m": position_std.tolist(),
                          "velocity_std_mps": velocity_std.tolist(), "registration_rank": estimator.registration_rank,
                          "terrain_cells": len(terrain.cells)})
        contact = any({data.contact[index].geom1, data.contact[index].geom2} == {robot_geom, cart_geom} for index in range(data.ncon))
        physical_contact.append(bool(contact))
        fallen.append(bool(actual_robot[2] < -0.05))

    observe()
    for step in range(config.steps):
        running_time = step * PERIOD
        command = np.array([speed, 0.09 * np.sin(running_time * 1.3 + phase)])
        if running_time < 0.4:
            command[:] = 0
        applied.append(command)
        for _ in range(10):
            now = float(data.time)
            desired_cart = np.array([0.0, cart_speed])
            if config.scenario == "braking":
                desired_cart = np.array([0.7 if now < disturbance_time else 0.0, 0.0])
            elif config.scenario in {"impact", "pushing", "pool", "safe"}:
                desired_cart = np.array([0.0, 0.0])
            estimated_velocity = estimator.estimate(float(data.time))[0][3:5]
            data.ctrl[:2] = np.clip(35 * (command - estimated_velocity), -45, 45)
            data.ctrl[2:] = np.clip(18 * (desired_cart - data.qvel[3:5]), -30, 30)
            if config.scenario == "pushing":
                data.ctrl[2:] = 0
            data.xfrc_applied[robot_body, :3] = 0
            if config.scenario == "impact" and disturbance_time <= now < disturbance_time + 0.1:
                data.xfrc_applied[robot_body, 0] = impulse
                data.xfrc_applied[robot_body, 1] = impulse * 0.2
            mujoco.mj_step(model, data)
            acceleration_bias[:] += inertial_random.normal(0, noise.bias_walk_std * np.sqrt(0.005), 3)
            gyro_bias[:] += inertial_random.normal(0, noise.bias_walk_std * 0.01 * np.sqrt(0.005), 3)
            if inertial_random.random() >= noise.dropout_probability:
                orientation = data.xmat[robot_body].reshape(3, 3)
                specific_force = orientation.T @ (data.qacc[:3] + np.array([0, 0, 9.81]))
                sample = ImuSample(float(data.time), float(data.time + noise.latency_s),
                                   specific_force + acceleration_bias + inertial_random.normal(0, noise.acceleration_std, 3),
                                   gyro_bias + inertial_random.normal(0, noise.gyro_std, 3))
                imu_pending.append(sample)
                imu_records.append({"captured_at": sample.captured_at, "available_at": sample.available_at,
                                    "specific_force": sample.specific_force.tolist(), "angular_velocity": sample.angular_velocity.tolist()})
            while imu_pending and imu_pending[0].available_at <= data.time + 1e-8:
                sample = imu_pending.pop(0)
                estimator.consume_imu(sample, now=float(data.time), stationary_initialization=sample.captured_at < 0.3)
            delivered = lidar.advance(model, data, robot_body)
            raw_scans.extend(delivered)
            scan_pending.extend(delivered)
            while scan_pending and scan_pending[0].capture_end <= estimator.time + 1e-8:
                raw = scan_pending.pop(0)
                cloud = estimator.consume_scan(raw, now=float(data.time))
                estimated, position_std, _, _ = estimator.estimate(float(data.time))
                tracker.consume(cloud, estimated[:3], position_std_m=float(max(position_std)))
                terrain.consume(cloud, estimated[:3], position_std_m=float(max(position_std)))
        observe()
    episode = Episode(np.array(timestamps), np.array(robot_states), np.array(object_states), np.array(applied), ("track_0",),
                      f"mujoco-{config.seed}", ACTION_IDENTITY, SOURCE, "local_start", np.array(truths_robot), np.array(truths_objects),
                      np.array(observed), np.array(validity), tuple(perception))
    metadata = {"config": asdict(config), "lidar": asdict(lidar_config), "robot_mass": mass, "vehicle_mass": cart_mass,
                "floor_friction": friction, "disturbance_time": disturbance_time, "impulse_force_n": impulse,
                "physical_contact": physical_contact, "fallen": fallen, "rays": lidar.emitted_rays,
                "pool_box": [(np.array([pool_x, -0.7, -1.0]) - label_origin).tolist(),
                             (np.array([pool_x + 1.8, 0.7, 1.0]) - label_origin).tolist()] if pool else None,
                "hazard_semantics": "online ground-drop evidence from LiDAR; pool identity and bounds are scoring-only",
                "state_estimation": "IMU propagation and translational scan-to-map ICP; no true world poses in frontend",
                "estimates": estimates, "imu_samples": imu_records,
                "sensor_assumptions": "mobile base with mounted LiDAR and IMU; noise is a benchmark assumption; no hardware binding",
                "action_source": "scripted velocity chunks; not a pi05 rollout"}
    metadata["input_schema"] = {"robot": ROBOT_INPUT_NAMES, "environment": OBJECT_INPUT_NAMES,
                                "labels_only": ["pool_box", "robot_mass", "vehicle_mass", "floor_friction", "disturbance_time", "impulse_force_n", "physics_truth"]}
    return SimulationRecord(episode, metadata, raw_scans)
