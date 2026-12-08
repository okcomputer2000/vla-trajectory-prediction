import unittest

import numpy as np
import torch

from predictive_guard.markov_models import CoupledMarkovDynamics,MarkovConfig,MarkovEnvironment,initialize_compatible,patch_twist
from predictive_guard.markov_ballistic import support_ballistic
from predictive_guard.markov_motion_coverage import PositionMixture, SupportResidual, proposals
from predictive_guard.recurrent_contact import RecurrentContactDynamics
from predictive_guard.rgbd_rigid_motion import register_surface
from predictive_guard.rigid_contact import ContactProfile, ObservedSupport, contact_impulses, contact_patch_indices, rigid_rollout
from predictive_guard.forecast_motion_metrics import vector_overlap
from predictive_guard.fall_physics_audit import estimated_plane_filter, supported_footprint
from predictive_guard.markov_runtime import MarkovGuard, linear_sweep_separation
from predictive_guard.markov_contact_model import apply_contact, handoff_fraction
from predictive_guard.markov_five_cm import camera_velocity
from predictive_guard.markov_experiment import loss
from predictive_guard.markov_fast_observation import delivered_camera_history,fast_state
from predictive_guard.markov_support import estimate_support


class MarkovTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(4)
        self.batch = dict(observation=torch.randn(2,16,43)*.01,joint_state=torch.zeros(2,4,18),
                          actions=torch.randn(2,8,7)*.1,point_valid=torch.ones(2,16),past_actions=torch.zeros(2,3,7))
        self.batch['observation'][...,2] += .4
        self.model = CoupledMarkovDynamics()

    def test_label_and_future_action_isolation(self):
        prediction = self.model(self.batch)
        changed = dict(self.batch,target_points=torch.full((2,8,16,3),999.),loss_material=torch.ones(2,16))
        altered = self.model(changed)
        for name,value in prediction.items():
            torch.testing.assert_close(value,altered[name],rtol=0,atol=0)
        changed = dict(self.batch,actions=self.batch['actions'].clone())
        changed['actions'][:,4:] = 999.
        altered = self.model(changed)
        torch.testing.assert_close(prediction['points'][:,:4],altered['points'][:,:4],rtol=0,atol=0)

    def test_transition_restarts_from_markov_state(self):
        state = self.model.posterior(self.batch)
        direct = self.model.rollout(self.batch,**state)
        changed = dict(self.batch,observation=torch.full_like(self.batch['observation'],999.))
        replay = self.model.rollout(changed,**state)
        torch.testing.assert_close(direct['points'],replay['points'],rtol=0,atol=0)

    def test_rich_posterior_uses_measured_robot_context(self):
        model = CoupledMarkovDynamics(MarkovConfig(posterior_context=True,observation_features=155,controller_memory=True))
        batch = dict(self.batch,observation=torch.zeros(2,16,155))
        prediction = model(batch)
        changed = dict(batch,observed=torch.ones(2,16)*999,loss_material=torch.ones(2,16)*999)
        altered = model(changed)
        torch.testing.assert_close(prediction['points'],altered['points'],rtol=0,atol=0)
        self.assertEqual(model.observation_context(batch).shape,(2,16,29))

    def test_camera_history_rejects_future_delivery(self):
        intrinsic = np.array([[16.,0.,15.5],[0.,16.,15.5],[0.,0.,1.]])
        inputs = dict(rgb=np.full((4,2,32,32,3),128,dtype=np.uint8),depth=np.ones((4,2,32,32)),
            camera_pose=np.tile(np.eye(4),(4,2,1,1)),camera_intrinsic=np.tile(intrinsic,(4,2,1,1)),
            camera_age=np.full((4,2),.01),camera_valid=np.ones((4,2)),
            queries=np.array([[0.,0.,1.],[.01,.01,1.]]),query_age=np.array([.01,.02]))
        stamps = np.arange(16)*.016
        sensors = dict(rgb=np.full((16,2,32,32,3),128,dtype=np.uint8),depth=np.ones((16,2,32,32)),
                       camera_times=np.c_[stamps,stamps+.008],camera_pose=np.tile(np.eye(4),(16,2,1,1)))
        sensors['camera_pose'][:,1,0,3] = stamps
        before = delivered_camera_history(inputs,sensors,.2)
        changed = {name:value.copy() for name,value in sensors.items()}
        future = changed['camera_times'][:,1]>.2+1e-8
        changed['rgb'][future]=255
        changed['depth'][future]=100
        changed['camera_pose'][future, :, :3, 3] = 100
        after = delivered_camera_history(inputs,changed,.2)
        for name in ('rgb','depth','camera_pose','query_color_reference'):
            np.testing.assert_array_equal(before[name],after[name])
        np.testing.assert_array_equal(fast_state(before),fast_state(after))
        np.testing.assert_array_equal(before['camera_pose'][:, 1, 0, 3], stamps[~future][-4:])

    def test_missing_depth_frames_leave_finite_observation_features(self):
        intrinsic = np.array([[16., 0., 15.5], [0., 16., 15.5], [0., 0., 1.]])
        inputs = dict(rgb=np.full((4, 2, 32, 32, 3), 128, dtype=np.uint8), depth=np.zeros((4, 2, 32, 32)),
                      camera_pose=np.tile(np.eye(4), (4, 2, 1, 1)), camera_intrinsic=np.tile(intrinsic, (4, 2, 1, 1)),
                      camera_age=np.full((4, 2), .01), camera_valid=np.ones((4, 2)),
                      queries=np.array([[0., 0., 1.], [.01, .01, 1.]]), query_age=np.array([.01, .02]))
        stamps = np.arange(8) * .016
        sensors = dict(rgb=np.full((8, 2, 32, 32, 3), 128, dtype=np.uint8), depth=np.zeros((8, 2, 32, 32)),
                       camera_times=np.c_[stamps, stamps + .008], camera_pose=np.tile(np.eye(4), (8, 2, 1, 1)))
        history = delivered_camera_history(inputs, sensors, .12)
        state = fast_state(history)
        self.assertTrue(np.isfinite(state).all())
        np.testing.assert_array_equal(state[:, 12], 0.)
        np.testing.assert_array_equal(state[:, 3:9], 0.)
        np.testing.assert_allclose(state[:, :3], inputs['queries'])

    def test_linear_sweep_catches_crossing_between_old_sample_times(self):
        start = torch.tensor([[[-.125, 0., 0.], [.0, .5, 0.]]])
        end = torch.tensor([[[.875, 0., 0.], [1., .5, 0.]]])
        robot = torch.tensor([[[0., 0., 0.], [.0, 2., 0.]]])
        separation, samples = linear_sweep_separation(start, end, robot, robot)
        torch.testing.assert_close(separation, torch.tensor([[0., .5]]))
        torch.testing.assert_close(samples, torch.zeros((1, 2), dtype=torch.long))

    def test_markov_guard_reports_missing_depth_as_unknown(self):
        guard = object.__new__(MarkovGuard)
        guard.model = CoupledMarkovDynamics()
        inputs = dict(depth=np.ones((4, 2, 2, 2)), camera_valid=np.zeros((4, 2)))
        decision = guard.check(inputs, np.zeros((8, 7)))
        self.assertEqual(decision['status'], 'unknown')
        self.assertEqual(decision['safe_prefix'], 0)

    def test_falling_patch_does_not_land_on_an_unobserved_plane_extension(self):
        position = torch.tensor([[[.3, 0., .2], [.35, 0., .2], [.3, .05, .2], [.35, .05, .2]]])
        linear = torch.zeros_like(position)
        linear[..., 2] = -1.
        geometry = dict(position=position, center=position.mean(1, keepdim=True).expand_as(position),
                        linear=linear, spin=torch.zeros_like(position), normal=torch.tensor([[[0., 0., 1.]]]),
                        plane_offset=torch.zeros(1, 1), valid=torch.ones(1, 4), labels=torch.zeros(1, 4, dtype=torch.long),
                        support_xyz=torch.tensor([[[0., 0., 0.], [.01, 0., 0.]]]), support_valid=torch.ones(1, 2, dtype=torch.bool),
                        plane_known=torch.zeros(1, 4, dtype=torch.bool))
        model = RecurrentContactDynamics()
        expected = .2 - .4 - .5 * 9.81 * .4**2
        for support_filter in (supported_footprint, estimated_plane_filter):
            points, _, _ = model(geometry, 8, learned=False, support_filter=support_filter)
            torch.testing.assert_close(points[:, -1, :, 2], torch.full((1, 4), expected))
            short, _, _ = model(geometry, 4, learned=False, support_filter=support_filter)
            torch.testing.assert_close(points[:, :4], short)
        geometry['support_xyz'][..., 0] += .3
        points, _, _ = model(geometry, 8, learned=False, support_filter=supported_footprint)
        torch.testing.assert_close(points[:, -1, :, 2], torch.zeros(1, 4), atol=1e-6, rtol=0.)

    def test_delayed_state_residual_integrates_velocity_and_acceleration(self):
        base = CoupledMarkovDynamics(MarkovConfig(observation_features=155))
        candidate = CoupledMarkovDynamics(MarkovConfig(observation_features=155, delay_residual=True))
        initialize_compatible(candidate, base.state_dict())
        batch = dict(self.batch, observation=torch.zeros(2, 16, 155))
        batch['observation'][..., 13] = .04
        initial = base.posterior(batch)
        torch.testing.assert_close(candidate.posterior(batch)['position'], initial['position'])
        with torch.no_grad():
            candidate.environment.delay_residual[-1].bias[0] = torch.atanh(torch.tensor(.5))
            candidate.environment.delay_residual[-1].bias[3] = torch.atanh(torch.tensor(.5))
        corrected = candidate.posterior(batch)
        torch.testing.assert_close(corrected['position'][..., 0] - initial['position'][..., 0], torch.full((2, 16), .048))
        torch.testing.assert_close(corrected['velocity'][..., 0], torch.full((2, 16), 1.4))
        torch.testing.assert_close(corrected['acceleration'][..., 0], torch.full((2, 16), 10.))

    def test_ballistic_rollout_stops_at_observed_support(self):
        positions = torch.tensor([[[0., 0., .2], [.05, 0., .2], [0., .05, .2], [.05, .05, .2]]])
        velocities = torch.zeros_like(positions)
        velocities[..., 2] = -1.
        batch = dict(point_valid=torch.ones(1, 4), patch_labels=torch.zeros(1, 4, dtype=torch.long),
                     support_plane=torch.tensor([[0., 0., 1., 0., 1.]]))
        trajectory, active = support_ballistic(batch, positions, velocities, 8, .05)
        self.assertTrue(active.all())
        torch.testing.assert_close(trajectory[:, 0, :, 2], torch.full((1, 4), .2 - .05 - .5 * 9.81 * .05**2))
        torch.testing.assert_close(trajectory[:, -1, :, 2], torch.zeros((1, 4)), atol=1e-6, rtol=0.)
        batch['support_plane'][:, 4] = 0
        self.assertFalse(support_ballistic(batch, positions, velocities, 8, .05)[1].any())

    def test_position_mixture_is_causal_and_ignores_training_labels(self):
        model = CoupledMarkovDynamics(MarkovConfig(observation_features=155))
        observed = torch.zeros(2, 16, 155)
        observed[..., 2] = .35
        observed[..., 5] = -1.
        batch = dict(self.batch, observation=observed, patch_labels=torch.zeros(2, 16, dtype=torch.long),
                     support_plane=torch.tensor([[0., 0., 1., 0., 1.]]).repeat(2, 1))
        original = proposals(model, batch)
        head = PositionMixture(original['features'].shape[-1])
        changed = dict(batch, actions=batch['actions'].clone(), target_points=torch.full((2, 8, 16, 3), 999.),
                       loss_material=torch.full((2, 16), 2))
        changed['actions'][:, 4:] = 10.
        altered = proposals(model, changed)
        for name in ('features', 'alternatives', 'expert_valid', 'baseline'):
            torch.testing.assert_close(original[name][:, :4], altered[name][:, :4])
        correction = head(original['features'], original['alternatives'], original['expert_valid'])
        self.assertTrue(correction.isfinite().all())
        disabled = original['expert_valid'].clone()
        disabled[..., 1:] = False
        correction = head(original['features'], original['alternatives'], disabled)
        torch.testing.assert_close(correction, torch.zeros_like(correction))

    def test_support_residual_starts_at_physics_and_bounds_correction(self):
        model = SupportResidual(4, .02)
        features = torch.zeros(2, 4)
        alternatives = torch.ones(2, 3, 3)
        available = torch.tensor([[True, True, True], [True, True, False]])
        expected = torch.stack((alternatives[0, 2], torch.zeros(3)))
        torch.testing.assert_close(model(features, alternatives, available), expected)
        with torch.no_grad():
            model.head[-1].bias.fill_(100.)
        change = model(features, alternatives, available) - expected
        self.assertLessEqual(float(change[0].norm()), .020001)
        torch.testing.assert_close(change[1], torch.zeros(3))

    def test_recurrent_contact_preserves_patch_and_integrates_velocity(self):
        position = torch.tensor([[[0., 0., .25], [.05, 0., .25], [0., .05, .26], [.05, .05, .26]]])
        center = position.mean(dim=1, keepdim=True).expand_as(position)
        linear = torch.zeros_like(position)
        linear[..., 2] = -1.
        geometry = dict(position=position, center=center, linear=linear, spin=torch.zeros_like(position),
                        normal=torch.tensor([[[0., 0., 1.]]]), plane_offset=torch.zeros(1, 1),
                        valid=torch.ones(1, 4), labels=torch.zeros(1, 4, dtype=torch.long),
                        sequence=torch.zeros(1, 4, 4, 33), features=torch.zeros(1, 4, 29))
        model = RecurrentContactDynamics()
        points, speed, initial = model(geometry, 8)
        physical, _, _ = model(geometry, 8, learned=False)
        torch.testing.assert_close(points, physical)
        torch.testing.assert_close(initial + .05 * speed.cumsum(dim=1)[:, -1], points[:, -1])
        torch.testing.assert_close(points[:, -1, :, 2].amin(-1), torch.zeros(1), atol=1e-6, rtol=0.)
        torch.testing.assert_close(points[:, :, 1] - points[:, :, 0],
                                   torch.tensor([.05, 0., 0.]).expand(1, 8, 3))
        prefix, _, _ = model(geometry, 4)
        torch.testing.assert_close(prefix, points[:, :4])
        points.square().mean().backward()
        self.assertTrue(all(parameter.grad.isfinite().all() for parameter in model.parameters()))
        linear[..., 0] = .4
        continued, velocity, initial = model(geometry, 8, learned=False, continue_after_impact=True)
        stopped, _, _ = model(geometry, 8, learned=False)
        torch.testing.assert_close(continued[:, :2], stopped[:, :2])
        self.assertGreater(float((continued[:, -1] - stopped[:, -1])[..., 0].mean()), .015)
        torch.testing.assert_close(torch.cdist(continued[:, -1], continued[:, -1]), torch.cdist(initial, initial))
        torch.testing.assert_close(initial + .05 * velocity.sum(dim=1), continued[:, -1])
        friction, _, _ = model(geometry, 8, learned=False, continue_after_impact=True, kinetic_friction=.4)
        torch.testing.assert_close(friction[:, :2], continued[:, :2])
        self.assertLess(float(friction[:, -1, :, 0].mean()), float(continued[:, -1, :, 0].mean()))

    def test_motion_overlap_detects_wrong_direction_or_magnitude(self):
        vectors = torch.tensor([[[[0., 0., -.1]], [[0., 0., -.4]]]])
        valid = torch.ones(1, 2, 1, dtype=torch.bool)
        torch.testing.assert_close(vector_overlap(vectors, vectors, valid), torch.ones(1, 1))
        torch.testing.assert_close(vector_overlap(-vectors, vectors, valid), torch.zeros(1, 1))
        torch.testing.assert_close(vector_overlap(.5 * vectors, vectors, valid), torch.full((1, 1), .5))

    def test_rgbd_surface_registration_recovers_translation_and_rotation(self):
        from scipy.spatial.transform import Rotation

        random = np.random.default_rng(9)
        points = random.uniform(-1., 1., (120, 3)) * [.12, .07, .04]
        shift = np.array([.016, -.035, -.054])
        turn = np.array([.06, -.1, .03])
        target = Rotation.from_rotvec(turn).apply(points) + shift
        origin, translation, rotation = register_surface(points, target)
        np.testing.assert_allclose(rotation, turn, atol=.015)
        restored = Rotation.from_rotvec(rotation).apply(points - origin) + origin + translation
        np.testing.assert_allclose(restored, target, atol=.002)

    def test_rigid_contact_free_flight_is_independent_of_a_distant_plane(self):
        profile = ContactProfile()
        plane = [0., 0., 1., 0., 1.]
        support = ObservedSupport(plane, np.array([[3., 3., 0.], [3.01, 3., 0.]]), profile.coverage_radius_m)
        points = np.array([[-.04, 0., .15], [.04, 0., .15]])
        positions, velocities, contacts = rigid_rollout([0., 0., .15], points, [0., 0., -.5], [0., 0., 0.],
                                                        support, .05, 4, profile)
        self.assertFalse(contacts)
        np.testing.assert_allclose(positions[-1, :, 2], .15 - .5 * .2 - .5 * 9.81 * .2**2)
        np.testing.assert_allclose(velocities[-1, :, 2], -.5 - 9.81 * .2)

    def test_fractional_handoff_uses_the_free_prefix_of_a_step(self):
        origin = torch.tensor([[[.05, 0., 0.]]])
        velocity = torch.zeros_like(origin)
        base = dict(initial_points=origin, initial_velocity=velocity, points=origin[:, None],
                    endpoint_velocity=velocity[:, None], velocity=velocity[:, None], acceleration=velocity[:, None])
        shape = np.array([[.05, 0., 0.]])
        trajectory = -shape[None]
        robot = np.zeros((2, 1, 3))
        group = dict(indices=np.array([0]), robot=robot, velocity=np.zeros(3), spin=np.zeros(3), center=shape[0])
        prepared = (base, None, None, [group])
        profile = ContactProfile(fractional_handoff=True)
        options = dict(observed_rollouts=[(shape, trajectory, np.zeros_like(trajectory), [])])
        forecast = apply_contact(prepared, self.model.config, profile, **options)
        torch.testing.assert_close(forecast['points'][0, 0, 0, 0], torch.tensor(.025))
        self.assertAlmostEqual(handoff_fraction(np.concatenate((shape[None], trajectory)), robot, .025), .25)
        options['observed_rollouts'][0][-1].append(.015)
        contact_forecast = apply_contact(prepared, self.model.config, profile, **options)
        torch.testing.assert_close(contact_forecast['points'], base['points'])

    def test_first_impact_geometry_preserves_free_flight_until_contact(self):
        profile = ContactProfile()
        support = ObservedSupport([0., 0., 1., 0., 1.], np.array([[-.01, 0., 0.], [.01, 0., 0.]]), .055)
        points = np.array([[-.01, 0., .15], [.01, 0., .15]])
        measured = points - [0., 0., .02]
        arguments = ([0., 0., .15], points, [0., 0., -.5], [0., 0., 0.], support, .05, 4, profile)
        baseline, _, baseline_events = rigid_rollout(*arguments)
        candidate, _, candidate_events = rigid_rollout(*arguments, first_impact_points=measured)
        self.assertLess(candidate_events[0], baseline_events[0])
        np.testing.assert_array_equal(candidate[0], baseline[0])
        with self.assertRaisesRegex(ValueError, 'must correspond'):
            rigid_rollout(*arguments, first_impact_points=measured[:1])

    def test_contact_patch_covers_distinct_supported_points(self):
        offsets = np.array([[0., 0., 0.], [.001, 0., 0.], [.035, 0., .003],
                            [0., .035, .003], [.25, 0., 0.], [.025, .025, .03]])
        support = ObservedSupport([0., 0., 1., 0., 1.], offsets[:4], .055)
        selected = contact_patch_indices(offsets, np.zeros(3), support, np.array([0]), .008)
        np.testing.assert_array_equal(np.sort(selected), [0, 2, 3])

    def test_speculative_contact_allows_motion_inside_clearance(self):
        spin = np.zeros(3)
        normal = np.array([0., 0., 1.])
        for speed, expected in ((-.1, -.1), (-.4, -.2)):
            actual, angular = contact_impulses(normal * speed, spin, np.zeros((1, 3)), normal,
                                              np.eye(3), .5, .2, speculative_speed=np.array([-.2]))
            np.testing.assert_allclose(actual, normal * expected)
            np.testing.assert_allclose(angular, spin)

    def test_compliant_normal_impulse_matches_one_point_solution(self):
        normal = np.array([0., 0., 1.])
        for speed, expected in ((-3., -.6), (1., 1.)):
            actual, angular = contact_impulses(normal * speed, np.zeros(3), np.zeros((1, 3)), normal,
                                              np.eye(3), 0., 0., normal_compliance=.25)
            np.testing.assert_allclose(actual, normal * expected)
            np.testing.assert_allclose(angular, np.zeros(3))

    def test_rigid_contact_support_keeps_shape_and_reduces_slip(self):
        profile = ContactProfile()
        axis = np.arange(-.3, .31, .02)
        horizontal = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        support = ObservedSupport([0., 0., 1., 0., 1.], np.column_stack((horizontal, np.zeros(len(horizontal)))),
                                  profile.coverage_radius_m)
        points = np.array([[-.04, 0., .15], [.04, 0., .15], [0., .03, .15], [0., -.03, .15]])
        arguments = ([0., 0., .17], points, [.45, 0., -.5], [0., 0., 0.], support, .05)
        combined, _, contacts = rigid_rollout(*arguments, 6, profile)
        prefix, _, _ = rigid_rollout(*arguments, 3, profile)
        sliding, _, _ = rigid_rollout(*arguments, 6, ContactProfile(friction=0.))
        np.testing.assert_allclose(prefix, combined[:3])
        np.testing.assert_allclose(np.linalg.norm(combined[:, 0] - combined[:, 1], axis=-1), .08)
        self.assertGreater(len(contacts), 1)
        self.assertGreaterEqual(combined[..., 2].min(), -.003)
        self.assertLess(combined[-1, :, 0].mean(), sliding[-1, :, 0].mean())

    def test_time_aligned_velocity_uses_a_separate_offset_for_each_camera(self):
        observations = torch.zeros(1, 2, 155)
        time = torch.tensor([-.07, -.05, -.03, -.01])
        observations[..., 23:43].unflatten(-1, (4, 5))[..., 3] = time
        views = observations[..., 43:155].unflatten(-1, (4, 2, 14))
        velocity = torch.tensor([.2, -.3, -1.4])
        gravity = torch.tensor([0., 0., -9.81])
        offsets = torch.tensor([[.4, .1, .5], [.6, -.1, .7]])
        world = offsets[None] + time[:, None, None] * velocity + .5 * time[:, None, None].square() * gravity
        views[..., :3] = world / .3
        views[..., 12] = 1.
        measured, valid = camera_velocity(observations)
        self.assertTrue(valid.all())
        torch.testing.assert_close(measured, velocity.expand_as(measured), atol=2e-5, rtol=0.)
        views[..., 12] = 0.
        measured, valid = camera_velocity(observations)
        self.assertFalse(valid.any())
        self.assertTrue(measured.isfinite().all())

    def test_observed_support_and_extended_transfer(self):
        random=np.random.default_rng(8)
        plane=np.c_[random.uniform(-.5,.5,(200,2)),random.normal(.23,.001,200)]
        clutter=random.uniform(-.5,.8,(40,3))
        observed=np.r_[plane,clutter]
        estimate=estimate_support(observed,np.ones(len(observed)))
        self.assertGreater(estimate[4],.5)
        self.assertLess(abs(float(estimate[3])+.23),.003)
        self.assertEqual(estimate_support(observed[:5],np.ones(5))[4],0)
        previous=CoupledMarkovDynamics(MarkovConfig(posterior_context=True,observation_features=155,controller_memory=True))
        extended=CoupledMarkovDynamics(MarkovConfig(posterior_context=True,observation_features=155,controller_memory=True,support_context=True))
        initialize_compatible(extended,previous.state_dict())
        batch=dict(self.batch,observation=torch.zeros(2,16,155),support_plane=torch.tensor([[0.,0.,1.,-.23,1.]]).repeat(2,1))
        torch.testing.assert_close(previous(batch)['points'],extended(batch)['points'],atol=2e-6,rtol=1e-5)

    def test_rest_and_free_transition_have_correct_velocity_updates(self):
        environment=MarkovEnvironment(128,rest_transition=True)
        for parameter in environment.parameters():
            parameter.data.zero_()
        environment.gravity.data[:]=torch.tensor([0.,0.,-9.81])
        arguments=dict(position=torch.zeros(1,1,3),velocity=torch.ones(1,1,3),acceleration=torch.zeros(1,1,3),
            memory=torch.zeros(1,1,32),system=torch.zeros(1,18),next_system=torch.zeros(1,18),action=torch.zeros(1,7),
            relation=torch.zeros(1,1,8),neighbors=torch.zeros(1,1,6),dt=.05)
        environment.transition[-1].bias.data[9]=30
        position,velocity,*remaining=environment(**arguments)
        torch.testing.assert_close(position,torch.zeros_like(position),atol=1e-6,rtol=0)
        torch.testing.assert_close(velocity,torch.zeros_like(velocity),atol=1e-6,rtol=0)
        environment.transition[-1].bias.data[9]=0
        environment.transition[-1].bias.data[10]=30
        position,velocity,*remaining=environment(**arguments)
        torch.testing.assert_close(velocity[...,2],torch.tensor([[1.-.05*9.81]]),atol=1e-6,rtol=0)
        torch.testing.assert_close(position[...,2],torch.tensor([[.05-.5*9.81*.05**2]]),atol=1e-6,rtol=0)

    def test_sensor_patch_transform_preserves_shape_and_gradients(self):
        model=CoupledMarkovDynamics(MarkovConfig(rigid_patches=True,rest_transition=True))
        batch=dict(self.batch,patch_labels=torch.zeros(2,16,dtype=torch.long))
        prediction=model(batch)
        repeated=model(dict(batch,target_current_points=torch.full((2,16,3),999.)))
        for name,value in prediction.items():
            torch.testing.assert_close(value,repeated[name],atol=0,rtol=0)
        initial=torch.cdist(prediction['initial_points'],prediction['initial_points'])
        future=torch.cdist(prediction['points'][:,-1],prediction['points'][:,-1])
        torch.testing.assert_close(initial,future,atol=2e-6,rtol=1e-5)
        prediction['points'].square().sum().backward()
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None))

    def test_patch_twist_recovers_rotation_with_translation_and_padding(self):
        position=torch.randn(1,16,3)*.1
        position[:,14:]=100
        valid=torch.ones(1,16)
        valid[:,14:]=0
        labels=torch.zeros(1,16,dtype=torch.long)
        labels[:,14:]=-1
        center=position[:,:14].mean(1,keepdim=True)
        angular=torch.tensor([[[1.,-2.,3.]]])
        linear=torch.tensor([[[.3,.2,-.4]]])
        velocity=linear+torch.cross(angular.expand_as(position),position-center,dim=-1)
        actual_center,actual_linear,actual_angular=patch_twist(position,velocity,labels,valid)
        torch.testing.assert_close(actual_center[:,:14],center.expand(-1,14,-1),atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(actual_linear[:,:14],linear.expand(-1,14,-1),atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(actual_angular[:,:14],angular.expand(-1,14,-1),atol=.002,rtol=.002)

    def test_contact_geometry_uses_observed_extent_and_robot_motion(self):
        model=CoupledMarkovDynamics(MarkovConfig(support_context=True,rest_transition=True,rigid_patches=True,contact_geometry=True))
        batch=dict(self.batch,patch_labels=torch.zeros(2,16,dtype=torch.long),
            support_plane=torch.tensor([[0.,0.,1.,-.2,1.]]).repeat(2,1))
        prediction=model(batch)
        changed=dict(batch,target_points=torch.full((2,8,16,3),999.))
        torch.testing.assert_close(prediction['points'],model(changed)['points'],atol=0,rtol=0)
        posterior=model.posterior(batch)
        links,rotation=model.kinematics(posterior['system'][:,:9])
        robot=model.kinematics.surface(links,rotation)
        features=model.contact_features(batch,posterior['position'],posterior['velocity'],robot,robot+.01)
        self.assertEqual(features.shape,(2,16,18))
        expected=(posterior['position'][...,2]-.2).amin(-1)
        torch.testing.assert_close(features[...,9]*.1,expected[:,None].expand(-1,16))
        prediction['points'].square().sum().backward()
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None))

    def test_permutation_and_finite_training_gradients(self):
        prediction = self.model(self.batch)
        order = torch.randperm(16)
        changed = dict(self.batch,observation=self.batch['observation'][:,order],point_valid=self.batch['point_valid'][:,order])
        altered = self.model(changed)
        torch.testing.assert_close(prediction['points'][:,:,order],altered['points'],atol=2e-6,rtol=1e-5)
        batch = dict(self.batch,target_joint=torch.zeros(2,8,18),target_points=torch.zeros(2,8,16,3),
                     target_velocity=torch.zeros(2,8,16,3),target_current_points=torch.zeros(2,16,3),
                     target_current_velocity=torch.zeros(2,16,3),target_current_mask=torch.ones(2,16),
                     target_endpoint_velocity=torch.zeros(2,8,16,3),target_horizon_valid=torch.ones(2,8),
                     supervision_mask=torch.ones(2,8,16),loss_material=torch.zeros(2,16,dtype=torch.long))
        value = loss(prediction,batch)
        value.backward()
        self.assertTrue(torch.isfinite(value))
        for module in (self.model.system,self.model.environment):
            gradients = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
            self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
            self.assertGreater(sum(float(gradient.abs().sum()) for gradient in gradients),0.)


if __name__=='__main__':
    unittest.main()
