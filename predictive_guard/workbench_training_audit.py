"""Offline training-label audit; never a runtime state estimator."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .workbench_simulation import BASE_POSITION, CAMERAS


def statistics(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    if not len(values):
        return None
    return dict(n=len(values), mean=float(values.mean()), p50=float(np.median(values)),
                p95=float(np.percentile(values, 95)), maximum=float(values.max()))


def box_surface_distance(model, body, local):
    import mujoco
    geometries = [geometry for geometry in range(model.ngeom) if model.geom_bodyid[geometry] == body
                  and model.geom_group[geometry] == 1 and model.geom_type[geometry] == mujoco.mjtGeom.mjGEOM_BOX]
    if not geometries:
        raise ValueError('independent box check requires known fixed box geometry')
    distances = []
    for geometry in geometries:
        rotation = Rotation.from_quat(model.geom_quat[geometry][[1, 2, 3, 0]]).as_matrix()
        offset = np.abs((local-model.geom_pos[geometry]) @ rotation)-model.geom_size[geometry]
        distances.append(np.linalg.norm(np.maximum(offset, 0), axis=-1)+np.minimum(offset.max(-1), 0))
    return np.abs(np.min(distances, axis=0))


def load_description(directory):
    import mujoco
    binary = directory/'scene.mjb'
    return mujoco.MjModel.from_binary_path(str(binary)) if binary.exists() else mujoco.MjModel.from_xml_path(str(directory/'scene.xml'))


def restore(model, state, truth, frame):
    import mujoco
    if 'qpos' in truth and 'qvel' in truth:
        state.qpos[:] = truth['qpos'][frame]
        state.qvel[:] = truth['qvel'][frame]
        mujoco.mj_forward(model, state)
        return
    state.qpos[:] = model.qpos0
    state.qpos[:9] = truth['joints'][frame, :9]
    state.qvel[:] = 0
    state.qvel[:9] = truth['joints'][frame, 9:]
    for body in range(model.nbody):
        joint = int(model.body_jntadr[body])
        if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        address = int(model.jnt_qposadr[joint])
        state.qpos[address:address+3] = truth['body_positions'][frame, body]
        state.qpos[address+3:address+7] = Rotation.from_matrix(truth['body_rotations'][frame, body]).as_quat()[[3, 0, 1, 2]]
    mujoco.mj_forward(model, state)


def audit_camera_pose(directory):
    """Recompute each recorded wrist pose from delivered encoder readings."""
    import mujoco

    model = load_description(directory)
    state = mujoco.MjData(model)
    wrist = model.camera(CAMERAS[1]).id
    joint_names = [f'robot0_joint{index + 1}' for index in range(7)]
    joint_names += ['gripper0_finger_joint1', 'gripper0_finger_joint2']
    addresses = [model.joint(name).qposadr.item() for name in joint_names]
    with np.load(directory / 'sensors.npz', allow_pickle=False) as sensors:
        camera_times = sensors['camera_times']
        poses = sensors['camera_pose']
        encoders = sensors['encoders']
    observed = np.searchsorted(encoders[:, 1], camera_times[:, 0] + 1e-8, side='right') - 1
    maximum_error = 0.
    for frame in np.flatnonzero(observed >= 0):
        packet = encoders[observed[frame]]
        age = camera_times[frame, 0] - packet[0]
        state.qpos[:] = model.qpos0
        state.qpos[addresses] = packet[2:11] + age * packet[11:20]
        mujoco.mj_forward(model, state)
        expected = np.eye(4)
        expected[:3, :3] = state.cam_xmat[wrist].reshape(3, 3) @ np.diag([1, -1, -1])
        expected[:3, 3] = state.cam_xpos[wrist] - BASE_POSITION
        maximum_error = max(maximum_error, float(np.max(np.abs(expected - poses[frame, 1]))))
    if maximum_error > 1e-8 or (observed < 0).sum() > 1:
        raise ValueError(f'{directory.name}: wrist poses differ from causal encoder forward kinematics')
    return dict(checked_frames=int((observed >= 0).sum()), startup_frames=int((observed < 0).sum()),
                maximum_transform_entry_error=maximum_error)


def audit_recording(directory, render=False):
    import mujoco
    with np.load(directory/'episode.npz', allow_pickle=False) as archive:
        names = ('material_labels', 'times', 'truth_points', 'truth_velocity', 'truth_joint',
                 'current_points', 'current_velocity', 'endpoint_velocity', 'current_mask',
                 'supervision_mask', 'horizon_valid', 'input_queries', 'input_query_age',
                 'input_point_valid', 'input_camera_intrinsic', 'input_camera_pose',
                 'input_encoder_age', 'input_joint_state', 'input_temporal_support', 'actions')
        episode = {key: archive[key] for key in names}
        metadata = json.loads(str(archive['metadata'].item()))
    with np.load(directory/'offline_truth.npz', allow_pickle=False) as archive:
        truth = {key: archive[key] for key in archive.files}
    dt = 1/metadata['config']['frequency']
    model = load_description(directory)
    metrics = {}
    counts = {}
    def add(key, values):
        metrics.setdefault(key, []).extend(np.asarray(values).reshape(-1).tolist())
    for window, time in enumerate(episode['times']):
        step = int(round(time/dt))
        valid = episode['input_point_valid'][window] > .5
        current = episode['current_points'][window]
        future = episode['truth_points'][window]
        displacement = np.diff(np.concatenate((current[None], future)), axis=0)/dt
        eligible = episode['supervision_mask'][window] * valid[None] > .5
        add('stored_interval_velocity_vs_displacement_mps', np.linalg.norm(displacement-episode['truth_velocity'][window], axis=-1)[eligible])
        remaining = int(episode['horizon_valid'][window].sum())
        if not np.array_equal(episode['actions'][window, :remaining], truth['controls'][step:step+remaining]):
            raise ValueError('action alignment failed')
        if not np.array_equal(episode['truth_joint'][window, :remaining], truth['joints'][step+1:step+remaining+1]):
            raise ValueError('robot target alignment failed')
        for name, label, body_name in (('cube', 1, 'cube_main'), ('fan', 2, 'falling_body')):
            selected = valid & (episode['material_labels'][window] == label)
            body = truth['body_names'].tolist().index(body_name)
            local = (current[selected]+BASE_POSITION-truth['body_positions'][step, body]) @ truth['body_rotations'][step, body]
            surface_error = box_surface_distance(model, body, local)
            add(f'{name}_independent_surface_distance_m', surface_error)
            counts[f'{name}_off_surface_above_1cm'] = counts.get(f'{name}_off_surface_above_1cm', 0)+int((surface_error>.01).sum())
            if 'qpos' in truth and 'qvel' in truth:
                state = mujoco.MjData(model)
                for horizon in range(remaining+1):
                    restore(model, state, truth, step+horizon)
                    velocity = np.zeros(6)
                    mujoco.mj_objectVelocity(model, state, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0)
                    offset = local @ state.xmat[body].reshape(3, 3).T
                    expected_velocity = velocity[3:]+np.cross(velocity[:3], offset)
                    stored = episode['current_velocity'][window, selected] if horizon == 0 else episode['endpoint_velocity'][window, horizon-1, selected]
                    add(f'{name}_velocity_from_saved_generalized_state_error_mps', np.linalg.norm(expected_velocity-stored, axis=-1))
            for horizon in range(remaining):
                expected = local @ truth['body_rotations'][step+horizon+1, body].T + truth['body_positions'][step+horizon+1, body]-BASE_POSITION
                mask = eligible[horizon, selected]
                add(f'{name}_rigid_trajectory_closure_m', np.linalg.norm(expected-future[horizon, selected], axis=-1)[mask])
            current_mask = selected & (episode['current_mask'][window] > .5)
            moving = current_mask & (np.linalg.norm(episode['current_velocity'][window], axis=-1) > .2)
            counts[name] = counts.get(name, 0)+int(selected.sum())
            counts[f'{name}_moving_windows'] = counts.get(f'{name}_moving_windows', 0)+int(moving.any())
            counts[f'{name}_moving_full_chunk_windows'] = counts.get(f'{name}_moving_full_chunk_windows', 0)+int(moving.any() and remaining == len(future))
            references = truth['query_references'][window]
            for source, source_mask in (('camera', references[:, 0] >= 0), ('lidar', references[:, 0] < 0)):
                chosen = moving & source_mask
                add(f'{name}_{source}_age_s', episode['input_query_age'][window, chosen])
                add(f'{name}_{source}_raw_to_current_m', np.linalg.norm(episode['input_queries'][window]-current, axis=-1)[chosen])
            previous_velocity = np.concatenate((episode['current_velocity'][window][None], episode['endpoint_velocity'][window, :-1]))
            trapezoid = (previous_velocity+episode['endpoint_velocity'][window])/2
            add(f'{name}_endpoint_trapezoid_position_residual_m', np.linalg.norm((trapezoid-displacement)*dt, axis=-1)[eligible & selected[None]])
    report = dict(recording=directory.name, windows=len(episode['times']), counts=counts,
                  episode_sha256=hashlib.sha256((directory/'episode.npz').read_bytes()).hexdigest(),
                  metrics={key: statistics(value) for key, value in metrics.items()})
    if render:
        report['independent_render'] = audit_render(directory, episode, truth, metadata)
    return report, metrics


def audit_render(directory, episode, truth, metadata):
    import mujoco
    model = load_description(directory)
    original_offsamples = int(model.vis.quality.offsamples)
    model.vis.quality.offsamples = 0
    state = mujoco.MjData(model)
    size = metadata['config']['image_size']
    renderer = mujoco.Renderer(model, height=size, width=size)
    option = mujoco.MjvOption()
    option.geomgroup[:] = [0, 1, 0, 0, 0, 0]
    fan = model.body('falling_body').id
    label_body = {0: None, 1: model.body('cube_main').id, 2: fan, 3: None}
    arrays = {}
    counts = dict(points=0, material_disagreements=0, frames=0, original_offsamples=original_offsamples,
                  audit_offsamples=0)
    checked = set()
    dt = 1/metadata['config']['frequency']
    def add(key, values):
        arrays.setdefault(key, []).extend(np.asarray(values).reshape(-1).tolist())
    moving_windows = np.flatnonzero(((episode['material_labels'] == 2) &
        (np.linalg.norm(episode['current_velocity'], axis=-1) > .2) & (episode['current_mask'] > .5)).any(1))
    windows = sorted(set([0, len(episode['times'])-1, *moving_windows.tolist()]))
    if 'qpos' in truth:
        windows = list(range(len(episode['times'])))
    try:
        for window in windows:
            step = int(round(episode['times'][window]/dt))
            refs = truth['query_references'][window]
            for view in (0, 1):
                selected = np.flatnonzero((refs[:, 0] == view) & (episode['input_point_valid'][window] > .5))
                if not len(selected):
                    continue
                frame = int(refs[selected[0], 1])
                if 'camera_qpos' in truth:
                    state.qpos[:] = truth['camera_qpos'][frame]
                    state.qvel[:] = 0
                    mujoco.mj_forward(model,state)
                else:
                    restore(model, state, truth, frame)
                renderer.disable_segmentation_rendering()
                renderer.update_scene(state, camera=CAMERAS[view], scene_option=option)
                renderer.enable_depth_rendering()
                depth = renderer.render().copy()
                renderer.disable_depth_rendering()
                renderer.enable_segmentation_rendering()
                segmentation = renderer.render().copy()
                renderer.disable_segmentation_rendering()
                rows, columns = refs[selected, 2:].T
                geometry = segmentation[rows, columns, 0]
                good = (geometry >= 0) & (segmentation[rows, columns, 1] == mujoco.mjtObj.mjOBJ_GEOM)
                selected, rows, columns, geometry = selected[good], rows[good], columns[good], geometry[good]
                bodies = model.geom_bodyid[geometry]
                camera = model.camera(CAMERAS[view]).id
                rotation = state.cam_xmat[camera].reshape(3, 3) @ np.diag([1, -1, -1])
                intrinsic = episode['input_camera_intrinsic'][window, -1, view]
                optical = np.column_stack((columns, rows, np.ones(len(rows)))) @ np.linalg.inv(intrinsic).T
                world = optical*depth[rows, columns, None] @ rotation.T + state.cam_xpos[camera]
                local = np.einsum('nji,nj->ni',state.xmat.reshape(-1,3,3)[bodies],world-state.xpos[bodies])
                expected_labels = np.array([1 if body == label_body[1] else 2 if body == fan else
                    3 if model.body(body).name.startswith(('robot0_', 'gripper0_')) else 0 for body in bodies])
                counts['material_disagreements'] += int((expected_labels != episode['material_labels'][window, selected]).sum())
                counts['points'] += len(selected)
                counts['frames'] += 1
                corrected_fan_local = local[bodies == fan]
                add('corrected_fan_independent_surface_distance_m', box_surface_distance(model, fan, corrected_fan_local))
                for category, mask in (('all', np.ones(len(selected), dtype=bool)), ('fan', bodies == fan)):
                    current = np.einsum('nij,nj->ni', truth['body_rotations'][step, bodies], local)+truth['body_positions'][step, bodies]-BASE_POSITION
                    add(f'{category}_rendered_current_label_error_m', np.linalg.norm(current-episode['current_points'][window, selected], axis=-1)[mask])
                    add(f'{category}_capture_measurement_residual_m', np.linalg.norm(world-BASE_POSITION-episode['input_queries'][window, selected], axis=-1)[mask])
                    for horizon in range(int(episode['horizon_valid'][window].sum())):
                        future = step+horizon+1
                        target = np.einsum('nij,nj->ni', truth['body_rotations'][future, bodies], local)+truth['body_positions'][future, bodies]-BASE_POSITION
                        chosen = mask & (episode['supervision_mask'][window, horizon, selected] > .5)
                        add(f'{category}_rendered_future_label_error_m', np.linalg.norm(target-episode['truth_points'][window, horizon, selected], axis=-1)[chosen])
            if step in checked:
                continue
            checked.add(step)
            restore(model, state, truth, step)
            selected = np.flatnonzero((episode['material_labels'][window] == 2) & (episode['input_point_valid'][window] > .5))
            points = episode['current_points'][window, selected]+BASE_POSITION
            rotation_minus = truth['body_rotations'][max(step-1, 0), fan]
            rotation_plus = truth['body_rotations'][min(step+1, len(truth['times'])-1), fan]
            interval = truth['times'][min(step+1, len(truth['times'])-1)]-truth['times'][max(step-1, 0)]
            angular = Rotation.from_matrix(rotation_plus @ rotation_minus.T).as_rotvec()/interval
            linear = (truth['body_positions'][min(step+1, len(truth['times'])-1), fan]-truth['body_positions'][max(step-1, 0), fan])/interval
            address = int(model.jnt_dofadr[model.body_jntadr[fan]])
            state.qvel[address:address+3] = linear
            state.qvel[address+3:address+6] = state.xmat[fan].reshape(3, 3).T @ angular
            mujoco.mj_forward(model, state)
            body_velocity = np.zeros(6)
            mujoco.mj_objectVelocity(model, state, mujoco.mjtObj.mjOBJ_XBODY, fan, body_velocity, 0)
            for point in points[:32]:
                jacobian = np.zeros((3, model.nv))
                mujoco.mj_jac(model, state, jacobian, None, point, fan)
                actual = jacobian @ state.qvel
                formula = body_velocity[3:]+np.cross(body_velocity[:3], point-state.xpos[fan])
                add('velocity_api_formula_vs_jacobian_mps', np.linalg.norm(actual-formula))
    finally:
        renderer._mjr_context.free()
        renderer._gl_context.free()
    return dict(counts=counts, metrics={key: statistics(value) for key, value in arrays.items()},
                scope='offline rerender with MSAA disabled plus independent box surface check; velocity API checked against point Jacobian, not a full physical replay')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--data', type=Path)
    source.add_argument('--recording', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--render-families', type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.recording is not None:
        report, _ = audit_recording(args.recording, render=True)
        (args.output/'summary.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        return
    split = json.loads((args.data/'split.json').read_text())
    paths = [path.parent for family in split['families']['train'] for path in sorted(args.data.glob(f'{family}_*/episode.npz'))]
    if args.limit:
        paths = paths[:args.limit]
    render_families = set(split['families']['train'][:args.render_families])
    merged, reports = {}, []
    for path in paths:
        family = int(path.name.split('_')[0])
        report, metrics = audit_recording(path, render=family in render_families and path.name.endswith('_push_drop'))
        reports.append(report)
        for key, value in metrics.items():
            merged.setdefault(key, []).extend(value)
        (args.output/f'{path.name}.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(dict(recording=path.name, count=len(reports), render=report.get('independent_render'))), flush=True)
    summary = dict(recordings=len(reports), families=sorted({int(path.name.split('_')[0]) for path in paths}),
                   split='train only; validation and test unopened',
                   metrics={key: statistics(value) for key, value in merged.items()}, reports=reports,
                   limitations='label audit only; no training, no sensor substitution, no claim of prediction accuracy')
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(dict(recordings=len(reports), metrics=summary['metrics'])), flush=True)


if __name__ == '__main__':
    main()
