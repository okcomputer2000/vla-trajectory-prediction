import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from predictive_guard.markov_expansion import precontact_targets
from predictive_guard.markov_experiment import CachedWindows,geometry_gate
from predictive_guard.markov_models import CoupledMarkovDynamics,MarkovConfig,initialize_compatible
from predictive_guard.workbench_learning import validation_loss


class ExpansionTests(unittest.TestCase):
    def test_geometry_gate_distinguishes_unavailable_from_inaccurate_horizons(self):
        metrics={f'{name}_{horizon}':dict(p95_m=.01) for name in ('robot','cube') for horizon in (4,8)}
        metrics['observed_fall_1']=dict(p95_m=.07)
        report=geometry_gate(metrics,True)
        self.assertTrue(report['passed'])
        self.assertEqual(report['unavailable_precontact_horizons'],list(range(2,9)))
        metrics['observed_fall_1']['p95_m']=.09
        self.assertEqual(geometry_gate(metrics,True)['failures'],['observed_fall_1'])
        del metrics['observed_fall_1']
        self.assertFalse(geometry_gate(metrics,True)['passed'])
        self.assertEqual(geometry_gate(metrics)['failures'],['fan_4','fan_8'])

    def test_precontact_mask_keeps_environment_impacts_and_excludes_robot_aftermath(self):
        times=np.array([.1,.2,.3])
        materials=np.tile([0,1,2,3],(3,1))
        values=precontact_targets(times,materials,[.28,.31],.05,4,np.ones((3,4)),np.ones((3,4)),np.ones((3,4,4)))
        np.testing.assert_array_equal(values['supervision_mask'][0,:,2],[1,1,1,0])
        np.testing.assert_array_equal(values['supervision_mask'][1,:,2],[1,0,0,0])
        np.testing.assert_array_equal(values['supervision_mask'][2,:,2],0)
        np.testing.assert_array_equal(values['supervision_mask'][...,1],1)
        np.testing.assert_array_equal(values['target_robot_collision'],[1,1,0])
        np.testing.assert_array_equal(values['target_current_mask'][:,2],[1,1,0])
        clean=precontact_targets(times,materials,[],.05,4,np.ones((3,4)),np.ones((3,4)),np.ones((3,4,4)))
        np.testing.assert_array_equal(clean['supervision_mask'],1)

    def test_mapped_data_is_hashed_and_has_identical_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            directory=root/'arrays'/'9700_push_drop'
            directory.mkdir(parents=True)
            original=np.arange(24,dtype=np.float32).reshape(2,4,3)
            path=directory/'observation.npy'
            np.save(path,original)
            expected=hashlib.sha256(path.read_bytes()).hexdigest()
            (root/'complete.json').write_text(json.dumps(dict(recordings=[dict(recording='9700_push_drop',windows=2,channels=dict(observation=expected))])))
            dataset=CachedWindows(root,[9700])
            np.testing.assert_array_equal(dataset[1]['observation'].numpy(),original[1])
            self.assertIsInstance(dataset.records[0][1]['observation'],np.memmap)
            np.save(path,original+1)
            with self.assertRaisesRegex(ValueError,'changed'):
                CachedWindows(root,[9700])

    def test_message_migration_preserves_initial_outputs_and_causality(self):
        torch.set_num_threads(2)
        torch.manual_seed(11)
        model=CoupledMarkovDynamics(MarkovConfig())
        updated=CoupledMarkovDynamics(MarkovConfig(geometric_message=True))
        initialize_compatible(updated,model.state_dict())
        batch=dict(observation=torch.randn(1,16,43)*.01,point_valid=torch.ones(1,16),
            actions=torch.randn(1,8,7)*.1,joint_state=torch.zeros(1,4,18))
        before=model(batch)
        after=updated(batch)
        torch.testing.assert_close(before['points'],after['points'],atol=0,rtol=0)
        updated.environment.interaction_gate.data.fill_(.2)
        prediction=updated(batch)
        changed=dict(batch,actions=batch['actions'].clone(),target_robot_collision=torch.ones(1)*999)
        changed['actions'][:,4:]=999
        torch.testing.assert_close(prediction['points'][:,:4],updated(changed)['points'][:,:4],atol=0,rtol=0)
        prediction['points'].square().sum().backward()
        gradients=[parameter.grad for parameter in updated.environment.interaction.parameters() if parameter.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(value).all() for value in gradients))
        self.assertGreater(sum(float(value.abs().sum()) for value in gradients),0)

    def test_temporal_posterior_migration_and_sensor_order(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        model=CoupledMarkovDynamics(MarkovConfig(observation_features=155))
        updated=CoupledMarkovDynamics(MarkovConfig(observation_features=155,geometric_message=True))
        initialize_compatible(updated,model.state_dict())
        batch=dict(observation=torch.randn(1,16,155)*.01,point_valid=torch.ones(1,16),
            actions=torch.randn(1,8,7)*.1,joint_state=torch.zeros(1,4,18))
        torch.testing.assert_close(model(batch)['initial_points'],updated(batch)['initial_points'],atol=0,rtol=0)
        updated.environment.temporal_posterior_gate.data.fill_(.2)
        prediction=updated(batch)
        changed=dict(batch,observation=batch['observation'].clone())
        changed['observation'][...,43:155]=changed['observation'][...,43:155].unflatten(-1,(4,28)).flip(-2).flatten(-2)
        self.assertFalse(torch.equal(prediction['initial_points'],updated(changed)['initial_points']))
        prediction['initial_points'].square().sum().backward()
        gradients=[value.grad for value in updated.environment.temporal_posterior.parameters()]
        self.assertTrue(all(torch.isfinite(value).all() for value in gradients))
        self.assertGreater(sum(float(value.abs().sum()) for value in gradients),0)

    def test_history_decay_and_residual_state_are_causal_and_finite(self):
        torch.set_num_threads(2)
        torch.manual_seed(19)
        config=MarkovConfig(observation_features=155,posterior_context=True,
            support_context=True,rest_transition=True,rigid_patches=True,
            contact_geometry=True,geometric_message=True,history_half_life_s=.05,
            residual_state=True)
        model=CoupledMarkovDynamics(config)
        batch=dict(observation=torch.randn(1,16,155)*.01,point_valid=torch.ones(1,16),
            actions=torch.randn(1,8,7)*.1,joint_state=torch.zeros(1,4,18),
            past_actions=torch.zeros(1,3,7),patch_labels=torch.zeros(1,16,dtype=torch.long),
            support_plane=torch.tensor([[0.,0.,1.,-.2,1.]]))
        history = batch['observation'][...,23:43].unflatten(-1,(4,5))
        history[..., :3] = 1.
        history[..., 3] = torch.tensor([-.085,-.060,-.035,-.010])
        history[..., 4] = 1.
        history[:, 1, :, 4] = 0.
        weighted = model.environment.weight_history(batch['observation'])
        weighted_history = weighted[...,23:43].unflatten(-1,(4,5))
        torch.testing.assert_close(weighted_history[0,0,:,0], torch.tensor([2**-1.5,.5,2**-.5,1.]))
        torch.testing.assert_close(weighted_history[0,1,:,:3],torch.zeros(4,3))
        prediction=model(batch)
        self.assertTrue(torch.isfinite(prediction['initial_points']).all())
        self.assertTrue(torch.isfinite(prediction['points']).all())
        changed=dict(batch,actions=batch['actions'].clone(),target_current_points=torch.ones(1,16,3)*999)
        changed['actions'][:,1:]+=10.
        first=model(batch)['points'][:,0]
        altered=model(changed)['points'][:,0]
        torch.testing.assert_close(first,altered,atol=0,rtol=0)
        prediction['points'].square().sum().backward()
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()
                            if parameter.grad is not None))
        self.assertGreater(float(model.environment.state_residual[-1].weight.grad.abs().sum()),0.)

    def test_precontact_validation_reports_missing_long_horizons(self):
        torch.set_num_threads(2)
        model=CoupledMarkovDynamics()
        batch=dict(observation=torch.zeros(1,16,43),point_valid=torch.ones(1,16),actions=torch.zeros(1,8,7),
            joint_state=torch.zeros(1,4,18),past_actions=torch.zeros(1,3,7),
            target_joint=torch.zeros(1,8,18),target_points=torch.zeros(1,8,16,3),target_velocity=torch.ones(1,8,16,3)*.1,
            target_current_points=torch.zeros(1,16,3),target_current_velocity=torch.ones(1,16,3),
            target_current_mask=torch.ones(1,16),target_endpoint_velocity=torch.zeros(1,8,16,3),
            target_horizon_valid=torch.ones(1,8),supervision_mask=torch.ones(1,8,16),
            loss_material=torch.tensor([[1]*8+[2]*8]),observed=torch.ones(1,16))
        batch['supervision_mask'][:,2:,8:]=0
        value,score,metrics=validation_loss(model,[batch],'cpu',details=True,observed_cohort=True,precontact_objective=True)
        self.assertTrue(np.isfinite(value))
        self.assertTrue(np.isfinite(score))
        self.assertIsNone(metrics['precontact_7'])
        self.assertIsNotNone(metrics['precontact_1'])
        self.assertIsNone(metrics['observed_fall_7'])


if __name__=='__main__':
    unittest.main()
