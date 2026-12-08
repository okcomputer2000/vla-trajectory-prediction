"""Training-readiness regressions: information, clocks and source families."""

from dataclasses import replace
import unittest

import numpy as np

from predictive_guard.field_data import FieldEpisode, FieldWindows, PROTOCOL
from predictive_guard.field_models import CoupledSurfaceDynamics, FieldConfig, train_fields
from predictive_guard.field_readiness import DATASET_PROTOCOL, audit_episode, compare_branches
from predictive_guard.field_simulation import PushDropConfig, push_drop_commands


def sample_episode() -> FieldEpisode:
    times = np.array([.2, .3, .4])
    count, history, horizon = 16, 2, 2
    truth = np.zeros((7, 8))
    truth[:, 0] = np.arange(7) * .1
    robot = np.zeros((3, history, 8))
    robot[:, :, 0] = 10  # Deliberately different from oracle state.
    robot[:, :, 3] = .1
    observed = dict(times=times, robot=robot, past_actions=np.full((3, history - 1, 2), .2),
                    queries=np.ones((3, count, 3)), query_age=np.full((3, count), .01),
                    neighborhoods=np.zeros((3, history, count, 2, 5)), valid=np.ones((3, count)),
                    coverage_points=np.zeros((3, count, 3)), coverage_valid=np.ones((3, count), dtype=bool),
                    sensor_origin=np.zeros((3, 3)), ego_valid=np.ones(3, dtype=bool),
                    position_std_m=np.full(3, .01), latest_scan_at=times - .02,
                    supervision_mask=np.ones((3, horizon, count)))
    future = np.array([truth[index + 1:index + horizon + 1] for index in (2, 3, 4)])
    return FieldEpisode(observed, np.full((3, horizon, 2), .2), future, np.ones((3, horizon, count, 3)),
                        np.zeros((3, horizon, count, 3)), np.zeros((3, count, 3)), np.ones((3, count), dtype=int),
                        np.empty(0), "family-1", dict(config=dict(period_s=.1, horizon=2), protocol=PROTOCOL,
                        dataset_protocol=DATASET_PROTOCOL, family_id="family-1", variant="sample",
                        true_robot=truth.tolist(), truth_sample_times_s=(np.arange(7)*.1).tolist(),
                        label_clock_max_kinematic_error_m=0, drop_enabled=False, release_at=1.6,
                        table_displacement_m=.2, sensor_estimate_position_rmse_m=.01,
                        sensor_estimate_velocity_rmse_mps=.02))


class ReadinessTests(unittest.TestCase):
    def test_counterfactual_commands_preserve_past_and_change_future(self):
        config = PushDropConfig(1, branch_at_s=1.2)
        original = push_drop_commands(config, .8)
        for continuation in ("brake", "reverse"):
            changed = push_drop_commands(replace(config, continuation=continuation), .8)
            np.testing.assert_array_equal(changed[:12], original[:12])
            self.assertGreater(np.max(np.abs(changed[12:] - original[12:])), .5)
        self.assertTrue(np.all(push_drop_commands(replace(config, stationary=True), .8) == 0))

    def test_misaligned_control_clocks_are_rejected(self):
        with self.assertRaises(ValueError):
            PushDropConfig(1, branch_at_s=1.25)
        with self.assertRaises(ValueError):
            PushDropConfig(1, period_s=.103)

    def test_future_labels_and_executed_control_history_are_checked(self):
        episode = sample_episode()
        audit_episode(episode)
        episode.truth_robot[0, 0, 0] += .005
        with self.assertRaisesRegex(ValueError, "aligned"):
            audit_episode(episode)
        episode = sample_episode()
        episode.observations["past_actions"][1, -1, 0] += .2
        with self.assertRaisesRegex(ValueError, "past controls"):
            audit_episode(episode)

    def test_stale_cartesian_labels_and_censored_no_drop_are_rejected(self):
        episode = sample_episode()
        episode.metadata["label_clock_max_kinematic_error_m"] = .005
        with self.assertRaisesRegex(ValueError, "clocks"):
            audit_episode(episode)
        episode = sample_episode()
        episode.observations["supervision_mask"][0, 1, 0] = 0
        with self.assertRaisesRegex(ValueError, "no-drop"):
            audit_episode(episode)

    def test_baseline_uses_estimated_position_and_not_oracle(self):
        report = audit_episode(sample_episode())
        self.assertGreater(report["robot_cv_error_by_horizon_m"][0], 9)

    def test_post_release_visibility_alone_is_not_a_moving_fan(self):
        episode = sample_episode()
        episode.metadata.update(drop_enabled=True, release_at=.05)
        episode.material_labels[:] = 2
        self.assertEqual(audit_episode(episode)["eligible_visible_falling_windows"], 0)
        episode.truth_initial_velocity[:, :, 2] = -1
        self.assertEqual(audit_episode(episode)["eligible_visible_falling_windows"], 3)

    def test_unobservable_release_can_have_different_future_without_changing_past(self):
        first, second = sample_episode(), sample_episode()
        first.material_labels[:] = second.material_labels[:] = 2
        second.truth_points[:, -1, :, 2] += .5
        pair = compare_branches(first, second, .3)
        self.assertEqual(pair["shared_history_max_difference"], 0)
        self.assertEqual(pair["action_difference"], 0)
        self.assertAlmostEqual(pair["fan_separation_by_horizon_m"][-1], .5)

    def test_offline_truth_and_identity_cannot_change_network_inputs(self):
        first = sample_episode()
        before = FieldWindows([first])[0][:7]
        first.truth_robot[:] = -100
        first.truth_points[:] = -200
        first.truth_initial_velocity[:] = 123
        first.material_labels[:] = 77
        first.metadata["release_at"] = -99
        after = FieldWindows([first])[0][:7]
        for left, right in zip(before, after):
            np.testing.assert_array_equal(left.numpy(), right.numpy())

    def test_modified_branch_past_is_rejected(self):
        first, second = sample_episode(), sample_episode()
        compare_branches(first, second, .3)
        second.observations["robot"][0, 0, 0] += .001
        with self.assertRaisesRegex(ValueError, "past observations"):
            compare_branches(first, second, .3)

    def test_family_overlap_is_rejected_before_fitting(self):
        # A different variant identifier must not bypass source-family isolation.
        first, second = sample_episode(), sample_episode()
        second.metadata["variant"] = "reverse"
        with self.assertRaisesRegex(ValueError, "overlap"):
            train_fields(CoupledSurfaceDynamics(FieldConfig()), [first], [second], epochs=1)

    def test_historical_protocol_is_rejected_before_fitting(self):
        first, second = sample_episode(), sample_episode()
        second.group = "independent-family"
        first.metadata["protocol"] = "lidar-surface-field/push-drop-v3"
        with self.assertRaisesRegex(ValueError, "protocol"):
            train_fields(CoupledSurfaceDynamics(FieldConfig()), [first], [second], epochs=1)


if __name__ == "__main__":
    unittest.main()
