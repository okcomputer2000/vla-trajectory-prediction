"""Information-boundary and multimodal articulated-rollout regressions."""

import copy
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from predictive_guard.workbench_data import (WorkbenchEpisode, WorkbenchWindows, INPUT_NAMES, PROTOCOL,
                                             require_workbench_disjoint)
from predictive_guard.workbench_models import CoupledWorkbenchDynamics, WorkbenchModelConfig, project_queries, workbench_loss
from predictive_guard.workbench_data import INTERACTION_PROTOCOL
from predictive_guard.workbench_interactions import GeometricInteraction
from predictive_guard.workbench_learning import learning_loss
from predictive_guard.workbench_geometry import depth_first_queries, depth_gap_returns, depth_points, stratified_queries
from predictive_guard.workbench_motion import rgbd_motion


def episode():
    random = np.random.default_rng(17)
    b, t, n, h, pixels = 2, 4, 16, 8, 64
    queries = random.uniform(-.15, .15, (b, n, 3)).astype(np.float32)
    queries[..., 2] = 1
    neighborhoods = random.normal(0, .01, (b, t, n, 4, 5)).astype(np.float32)
    neighborhoods[..., 3] = .1
    neighborhoods[..., 4] = 1
    sensors = dict(joint_state=random.normal(0, .1, (b, t, 18)), encoder_age=np.full((b, t), .002),
                   past_actions=np.zeros((b, t - 1, 7)), queries=queries, query_age=np.full((b, n), .05),
                   point_valid=np.ones((b, n)), neighborhoods=neighborhoods,
                   rgb=random.integers(0, 256, (b, t, 2, pixels, pixels, 3), dtype=np.uint8),
                   depth=np.ones((b, t, 2, pixels, pixels)), camera_age=np.full((b, t, 2), .05),
                   camera_valid=np.ones((b, t, 2)), camera_pose=np.tile(np.eye(4), (b, t, 2, 1, 1)),
                   camera_intrinsic=np.tile(np.array([[40, 0, 31.5], [0, 40, 31.5], [0, 0, 1]]), (b, t, 2, 1, 1)))
    return WorkbenchEpisode(sensors, np.full((b, h, 7), .1), np.zeros((b, h, 18)),
                            np.tile(queries[:, None], (1, h, 1, 1)), np.zeros((b, h, n, 3)),
                            np.ones((b, h, n)), np.zeros((b, n)), np.array([.8, 1.2]),
                            dict(protocol=PROTOCOL, family_id="family-17", config=dict(history=t, horizon=h, queries=n, image_size=pixels)))


class WorkbenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(9)
        self.episode = episode()
        self.batch = next(iter(DataLoader(WorkbenchWindows([self.episode]), batch_size=2)))
        self.model = CoupledWorkbenchDynamics()

    def test_round_trip_and_input_allowlist(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "episode.npz"
            self.episode.save(path)
            restored = WorkbenchEpisode.load(path)
        for key in INPUT_NAMES:
            np.testing.assert_array_equal(restored.inputs[key], self.episode.inputs[key])
        before = WorkbenchWindows([self.episode])[0]
        self.episode.metadata["secret_release_time"] = -999
        self.episode.material_labels[:] = 123
        self.episode.truth_joint[:] = 123
        self.episode.truth_points[:] = 999
        after = WorkbenchWindows([self.episode])[0]
        for key in (*INPUT_NAMES, "actions"):
            torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)

    def test_future_observations_and_malformed_channels_are_rejected(self):
        for key in ("camera_age", "query_age", "encoder_age"):
            broken = copy.deepcopy(self.episode)
            broken.inputs[key].flat[0] = -.001
            with self.assertRaisesRegex(ValueError, "future"):
                broken.validate()
        self.episode.inputs["joint_state"] = self.episode.inputs["joint_state"][..., :17]
        with self.assertRaisesRegex(ValueError, "axes"):
            self.episode.validate()

    def test_source_family_split_is_strict(self):
        same_source = copy.deepcopy(self.episode)
        same_source.metadata["variant"] = "brake"
        with self.assertRaisesRegex(ValueError, "overlap"):
            require_workbench_disjoint([self.episode], [same_source])
        same_source.metadata["family_id"] = "family-18"
        require_workbench_disjoint([self.episode], [same_source])

    def test_projection_uses_optical_pose_and_positive_depth(self):
        points = torch.tensor([[[1., 0, 2.], [1., 0, -2.]]])
        pose = torch.eye(4)[None, None, None]
        pose[..., 0, 3] = 1
        intrinsic = torch.tensor([[40., 0, 31.5], [0, 40, 31.5], [0, 0, 1]])[None, None, None]
        grid, z, valid = project_queries(points, pose, intrinsic, 64, 64)
        torch.testing.assert_close(grid[0, 0, 0, 0], torch.zeros(2))
        self.assertEqual(valid.tolist(), [[[[True, False]]]])
        self.assertEqual(z[0, 0, 0, 0], 2)
        pose[..., :3, :3] = torch.tensor([[0., -1, 0], [1, 0, 0], [0, 0, 1]])
        grid, _, _ = project_queries(torch.tensor([[[1., .5, 2.]]]), pose, intrinsic, 64, 64)
        torch.testing.assert_close(grid[0, 0, 0, 0], torch.tensor([.3125, 0]))

    def test_rgb_changes_both_predictions_and_receives_gradients(self):
        original = self.model(self.batch)
        changed = dict(self.batch, rgb=torch.zeros_like(self.batch["rgb"]))
        other = self.model(changed)
        for key in ("joint", "points"):
            self.assertGreater(float((original[key] - other[key]).abs().max()), 1e-7)
            self.model.zero_grad(set_to_none=True)
            original[key].square().sum().backward(retain_graph=True)
            self.assertGreater(float(self.model.vision.network[0].weight.grad.abs().sum()), 0)

    def test_missing_cameras_cannot_supply_image_features(self):
        first = dict(self.batch, camera_valid=torch.zeros_like(self.batch["camera_valid"]))
        second = dict(first, rgb=torch.zeros_like(first["rgb"]))
        a, b = self.model(first), self.model(second)
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)

    def test_candidate_actions_affect_both_models(self):
        original = self.model(self.batch)
        altered = self.model(dict(self.batch, actions=-self.batch["actions"]))
        for key in ("joint", "points"):
            self.assertGreater(float((original[key] - altered[key]).abs().max()), 1e-7)

    def test_point_permutation_does_not_create_identity_dependence(self):
        first = self.model(self.batch)
        order = torch.randperm(16)
        changed = dict(self.batch)
        for key in ("queries", "point_valid", "query_age"):
            changed[key] = changed[key][:, order]
        changed["neighborhoods"] = changed["neighborhoods"][:, :, order]
        second = self.model(changed)
        torch.testing.assert_close(first["joint"], second["joint"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(first["points"][:, :, order], second["points"], atol=1e-6, rtol=1e-6)

    def test_rollout_velocity_matches_position_intervals_and_loss_is_finite(self):
        output = self.model(self.batch)
        initial = self.batch["queries"] + output["initial_velocity"] * self.batch["query_age"][..., None]
        previous = torch.cat((initial[:, None], output["points"][:, :-1]), dim=1)
        torch.testing.assert_close(output["points"] - previous, .05 * output["velocity"], atol=1e-7, rtol=1e-5)
        loss = workbench_loss(output, self.batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for part in (self.model.system, self.model.environment, self.model.vision):
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in part.parameters()))

    def test_offline_targets_do_not_change_forward(self):
        first = self.model(self.batch)
        changed = dict(self.batch)
        for key in ("target_joint", "target_points", "target_velocity", "supervision_mask"):
            changed[key] = torch.full_like(changed[key], 123)
        second = self.model(changed)
        for key in first:
            torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)

    def test_depth_backprojection_uses_only_measured_depth_and_calibration(self):
        depth=np.ones((2,4,4),dtype=np.float32)
        pose=np.tile(np.eye(4),(2,1,1));pose[:,0,3]=1
        intrinsic=np.tile(np.eye(3),(2,1,1))
        points,refs=depth_points(depth,pose,intrinsic,7,stride=1)
        np.testing.assert_array_equal(points[0],[1,0,1])
        np.testing.assert_array_equal(points[5],[2,1,1])
        np.testing.assert_array_equal(refs[5],[0,7,1,1])
        selected,valid=stratified_queries(points,[-1,-1,0],[5,5,2],16,points)
        self.assertEqual(len(selected),16)
        self.assertTrue(valid.any())

    def test_lidar_only_fills_fresh_depth_gaps(self):
        depth = np.zeros((2, 9, 9))
        depth[0, 4, 4] = 1.
        depth[1, 2, 2] = 3.
        camera = dict(depth=depth, camera_pose=np.tile(np.eye(4), (2, 1, 1)),
                      camera_intrinsic=np.tile(np.eye(3), (2, 1, 1)), available_at=.99)
        points = np.array([[4., 4., 1.], [2., 2., .5], [8., 8., 2.], [4., 4., 2.],
                           [6., 6., 1.], [20., 20., 1.], [20., 20., 1.], [20., 20., 1.]])
        times = np.array([.95] * 6 + [.89, 1.01])
        np.testing.assert_array_equal(depth_gap_returns(points, times, camera, 1.),
                                      [False, False, True, False, True, True, False, False])
        with self.assertRaises(ValueError):
            depth_gap_returns(points, times, camera, .98)

    def test_lidar_gaps_have_a_separate_sample_budget(self):
        points = np.column_stack((np.arange(40) * .02, np.zeros(40), np.full(40, .4)))
        references = np.zeros((40, 4), dtype=int)
        references[20:, 0] = -1
        indices, valid = depth_first_queries(points, references, [-1, -1, 0], [1, 1, 1], 16)
        self.assertEqual(valid.sum(), 16)
        self.assertEqual((references[indices, 0] < 0).sum(), 2)
        indices, valid = depth_first_queries(points[20:], references[20:], [-1, -1, 0], [1, 1, 1], 16)
        self.assertEqual(valid.sum(), 2)

    def test_loss_material_is_not_a_forward_input(self):
        first=self.model(self.batch)
        changed=dict(self.batch,loss_material=torch.full_like(self.batch['loss_material'],999))
        second=self.model(changed)
        for key in first:
            torch.testing.assert_close(first[key],second[key],rtol=0,atol=0)

    def test_rgbd_motion_recovers_metric_translation_and_rejects_missing_depth(self):
        rng = np.random.default_rng(1)
        rgb = np.zeros((2, 1, 80, 80, 3), np.uint8)
        patch = rng.integers(40, 255, (30, 30, 3), dtype=np.uint8)
        rgb[0, 0, 25:55, 20:50] = patch
        rgb[1, 0, 25:55, 22:52] = patch
        depth = np.full((2, 1, 80, 80), 2., np.float32)
        depth[0, 0, 25:55, 20:50] = 1
        depth[1, 0, 25:55, 22:52] = 1
        k = np.array([[80, 0, 39.5], [0, 80, 39.5], [0, 0, 1.]])
        queries = np.array([[(x-39.5)/80, (y-39.5)/80, 1.] for y in range(30, 50, 3) for x in range(27, 47, 3)])
        raw = dict(rgb=rgb, depth=depth, queries=queries, camera_pose=np.tile(np.eye(4), (2, 1, 1, 1)),
                   camera_intrinsic=np.tile(k, (2, 1, 1, 1)), camera_age=np.full((2, 1), .05), camera_valid=np.ones((2, 1)))
        motion = rgbd_motion(raw)
        np.testing.assert_allclose(np.median(motion[:, :3], 0), [.5, 0, 0], atol=.06)
        self.assertGreater(np.mean(motion[:, 3]), .8)
        raw["depth"][:] = 0
        self.assertTrue(np.all(rgbd_motion(raw)[:, 3] == 0))

    def test_motion_assisted_model_preserves_offline_information_boundary(self):
        model = CoupledWorkbenchDynamics(WorkbenchModelConfig(motion_features=True))
        batch = dict(self.batch, visual_motion=torch.randn(2, 16, 6)*.1)
        first = model(batch)
        changed = dict(batch)
        for key in ("target_points", "target_velocity", "target_joint", "supervision_mask", "loss_material"):
            changed[key] = torch.full_like(changed[key], 999)
        second = model(changed)
        for key in first:
            torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
        workbench_loss(first, batch).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.motion_encoder.parameters()))

    def interaction_episode(self):
        e = copy.deepcopy(self.episode)
        e.metadata["protocol"] = INTERACTION_PROTOCOL
        e.metadata["config"]["support_points"] = 16
        support = np.zeros((2, 4, 16, 9), np.float32)
        support[..., :3] = e.inputs["queries"][:, None]
        support[..., 3:6] = .5
        support[..., 6] = .05
        support[..., 7:] = 1
        e.inputs["temporal_support"] = support
        e.current_points = e.inputs["queries"].copy()
        e.current_velocity = np.zeros((2, 16, 3))
        e.endpoint_velocity = np.zeros((2, 8, 16, 3))
        e.current_mask = np.ones((2, 16))
        e.horizon_valid = np.ones((2, 8))
        e.horizon_valid[1, 4:] = 0
        e.supervision_mask[1, 4:] = 0
        e.actions[1, 4:] = 0
        e.validate()
        return e

    def test_interaction_roundtrip_and_supervised_suffix_is_rejected(self):
        e = self.interaction_episode()
        with tempfile.TemporaryDirectory() as root:
            e.save(Path(root) / "episode.npz")
            restored = WorkbenchEpisode.load(Path(root) / "episode.npz")
        np.testing.assert_array_equal(restored.current_velocity, e.current_velocity)
        e.supervision_mask[1, 5] = 1
        with self.assertRaisesRegex(ValueError, "prefix"):
            e.validate()

    def test_interaction_model_is_causal_and_independent_of_all_offline_labels(self):
        batch = next(iter(DataLoader(WorkbenchWindows([self.interaction_episode()]), batch_size=2)))
        model = CoupledWorkbenchDynamics(WorkbenchModelConfig(interaction_graph=True, protocol=INTERACTION_PROTOCOL))
        original = model(batch)
        changed = {k: (torch.full_like(v, 123) if k.startswith("target_") or k in ("loss_material", "supervision_mask") else v)
                   for k, v in batch.items()}
        altered = model(changed)
        for key in original:
            torch.testing.assert_close(original[key], altered[key], rtol=0, atol=0)
        changed = dict(batch, actions=batch["actions"].clone())
        changed["actions"][:, 4:] = 1
        altered = model(changed)
        torch.testing.assert_close(original["points"][:, :4], altered["points"][:, :4], rtol=0, atol=0)
        loss = learning_loss(original, batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for part in (model.temporal, model.interaction, model.system, model.environment, model.vision):
            gradients = [p.grad for p in part.parameters() if p.grad is not None]
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
            self.assertTrue(any(g.abs().sum() > 0 for g in gradients))
        # Padded joint targets must also be excluded, not just surface labels.
        changed = dict(batch, target_joint=batch["target_joint"].clone())
        changed["target_joint"][1, 4:] = 999
        torch.testing.assert_close(learning_loss(original, batch), learning_loss(original, changed), rtol=0, atol=0)

    def test_dynamic_graph_transmits_nearby_messages_and_masks_invalid_points(self):
        graph = GeometricInteraction(16)
        memory = torch.randn(1, 3, 16, requires_grad=True)
        points = torch.tensor([[[0., 0, 0], [.05, 0, 0], [1., 0, 0]]])
        valid = torch.ones(1, 3)
        result = graph(memory, points, torch.zeros_like(points), valid)
        result[0, 0, 0].backward()
        self.assertGreater(float(memory.grad[0, 1].abs().sum()), 0)
        self.assertEqual(float(memory.grad[0, 2].abs().sum()), 0)
        invalid = graph(memory.detach(), points, torch.zeros_like(points), torch.zeros_like(valid))
        self.assertTrue(torch.isfinite(invalid).all())
        self.assertEqual(float(invalid.abs().sum()), 0)

    def test_interaction_queries_are_permutation_equivariant(self):
        batch = next(iter(DataLoader(WorkbenchWindows([self.interaction_episode()]), batch_size=2)))
        model = CoupledWorkbenchDynamics(WorkbenchModelConfig(interaction_graph=True, protocol=INTERACTION_PROTOCOL))
        first = model(batch)
        order = torch.randperm(16)
        changed = dict(batch)
        for key in ("queries", "point_valid", "query_age"):
            changed[key] = batch[key][:, order]
        changed["neighborhoods"] = batch["neighborhoods"][:, :, order]
        second = model(changed)
        torch.testing.assert_close(first["points"][:, :, order], second["points"], atol=1e-6, rtol=1e-6)


@unittest.skipUnless(os.getenv("WORKBENCH_RECORDING"), "set WORKBENCH_RECORDING to audit a saved physical episode")
class RecordedWorkbenchTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(os.environ["WORKBENCH_RECORDING"])

    def test_known_fk_matches_physics_description_at_thirty_configurations(self):
        from predictive_guard.workbench_readiness import audit_kinematics
        report = audit_kinematics(self.path / "scene.xml")
        self.assertLess(report["maximum_position_difference_m"], 2e-7)

    def test_recorded_sensor_chain_and_action_chunks(self):
        from predictive_guard.workbench_readiness import audit_recording
        report = audit_recording(self.path)
        self.assertGreater(report["windows"], 0)
        self.assertGreater(len(report["checks"]), 10)

    def test_audit_rejects_shifted_future_joint_label_and_undelivered_image(self):
        from predictive_guard.workbench_readiness import audit_recording
        for mutation in ("joint", "camera"):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                for name in ("sensors.npz", "offline_truth.npz"):
                    (root / name).symlink_to((self.path / name).resolve())
                saved = WorkbenchEpisode.load(self.path / "episode.npz")
                if mutation == "joint":
                    saved.truth_joint[0, 0, 0] += .01
                else:
                    saved.inputs["camera_age"][0, 0] = 0
                saved.save(root / "episode.npz")
                with self.assertRaises(ValueError):
                    audit_recording(root)


if __name__ == "__main__":
    unittest.main()
