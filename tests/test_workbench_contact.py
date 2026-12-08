"""Collision-time motion, temporal gaps and batch-independent validation."""

import unittest

import torch
from torch.utils.data import DataLoader

import test_workbench as original
from predictive_guard.workbench_data import WorkbenchWindows, CLEAN_INTERACTION_PROTOCOL
from predictive_guard.workbench_models import CoupledWorkbenchDynamics, WorkbenchModelConfig
from predictive_guard.workbench_interactions import AlignedSurfaceMotion
from predictive_guard.workbench_learning import learning_loss, validation_loss


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.helper = original.WorkbenchTests()
        self.helper.setUp()
        self.episode = self.helper.interaction_episode()
        self.dataset = WorkbenchWindows([self.episode])
        self.batch = next(iter(DataLoader(self.dataset,batch_size=2)))

    def test_midstep_impact_can_match_displacement_and_endpoint_velocity(self):
        model = CoupledWorkbenchDynamics(WorkbenchModelConfig(protocol=CLEAN_INTERACTION_PROTOCOL,
            interaction_graph=True, contact_integration=True))
        for parameter in model.parameters():
            parameter.data.zero_()
        model.environment.acceleration[-1].bias.data[2] = 4
        model.environment.interval_velocity[-1].bias.data[2] = .2
        model.system.acceleration[-1].bias.data[0] = 40
        model.system.interval_velocity[-1].bias.data[0] = .2
        initial = dict(point_memory=torch.zeros(2,16,64), system_memory=torch.zeros(2,64),
            state=torch.zeros(2,18), points=self.batch['queries'].clone(), velocity=torch.zeros(2,16,3))
        initial['velocity'][...,2] = -1
        initial['state'][:,9] = -1
        prediction = model.rollout(self.batch, **initial)
        torch.testing.assert_close(prediction['endpoint_velocity'][:,0,:,2],torch.ones(2,16))
        torch.testing.assert_close(prediction['joint'][:,0,9],torch.ones(2))
        torch.testing.assert_close(prediction['joint'][:,0,0],torch.full((2,),.01))
        torch.testing.assert_close(prediction['points'][:,0,:,2]-initial['points'][...,2],torch.full((2,16),.01),atol=1e-7,rtol=0)
        points = torch.cat((initial['points'][:,None],prediction['points']),dim=1)
        torch.testing.assert_close(torch.diff(points,dim=1)/.05,prediction['velocity'],atol=2e-6,rtol=1e-6)
        model.zero_grad()
        prediction['points'].square().mean().backward()
        self.assertGreater(float(model.environment.interval_velocity[-1].bias.grad.abs().sum()),0)

    def test_complete_clean_profile_preserves_labels_and_suffix_causality(self):
        model = CoupledWorkbenchDynamics(WorkbenchModelConfig(protocol=CLEAN_INTERACTION_PROTOCOL,
            interaction_graph=True, robot_surface=True, aligned_history=True, aligned_sequence=True,
            time_aware_motion=True, contact_integration=True))
        prediction = model(self.batch)
        altered_batch = {key:torch.full_like(value,123) if key.startswith('target_') or key in ('loss_material','supervision_mask') else value for key,value in self.batch.items()}
        altered = model(altered_batch)
        for key in prediction:
            torch.testing.assert_close(prediction[key],altered[key],rtol=0,atol=0)
        altered_batch = dict(self.batch,actions=self.batch['actions'].clone())
        altered_batch['actions'][:,4:]=1
        altered=model(altered_batch)
        torch.testing.assert_close(prediction['points'][:,:4],altered['points'][:,:4],rtol=0,atol=0)
        order=torch.randperm(16)
        shuffled=dict(self.batch)
        for key in ('queries','query_age','point_valid'):
            shuffled[key]=self.batch[key][:,order]
        shuffled['neighborhoods']=self.batch['neighborhoods'][:,:,order]
        reordered=model(shuffled)
        torch.testing.assert_close(prediction['points'][:,:,order],reordered['points'],atol=2e-6,rtol=1e-5)
        prediction['points'].square().mean().backward()
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None))

    def test_validation_does_not_depend_on_batch_partition(self):
        model=CoupledWorkbenchDynamics(WorkbenchModelConfig(protocol=CLEAN_INTERACTION_PROTOCOL,interaction_graph=True,contact_integration=True)).eval()
        first=validation_loss(model,DataLoader(self.dataset,batch_size=1),'cpu')
        second=validation_loss(model,DataLoader(self.dataset,batch_size=2),'cpu')
        self.assertAlmostEqual(first,second,places=5)
        prediction=model(self.batch)
        terms=learning_loss(prediction,self.batch,return_terms=True)
        expected=sum(scale*numerator/denominator.clamp(min=1) for numerator,denominator,scale in terms.values())
        torch.testing.assert_close(expected,learning_loss(prediction,self.batch))

    def test_irregular_acquisition_times_preserve_acceleration(self):
        support=torch.zeros(1,4,8,9)
        ages=torch.tensor([.22,.17,.08,.05])
        for frame in range(4):
            elapsed=.3-ages[frame]
            support[0,frame,:,:3]=torch.tensor([.6,0.,.8-4*elapsed*elapsed])
            support[0,frame,:,3:6]=torch.tensor([.2,.4,.7])
            support[0,frame,:,6]=ages[frame]-(3-frame)*.05
            support[0,frame,:,7:]=1
        query=support[:,-1,:1,:3]
        motion=AlignedSurfaceMotion(.05,sequence=True,time_aware=True)
        result=motion(query,torch.tensor([[.05]]),support,torch.ones(1,1))
        torch.testing.assert_close(result[0,0,5],torch.tensor(-8.),atol=.02,rtol=0)
        support[...,7:]=0
        self.assertTrue(torch.isfinite(motion(query,torch.tensor([[.05]]),support,torch.ones(1,1))).all())

    def test_unissued_padded_targets_do_not_change_training_loss(self):
        model=CoupledWorkbenchDynamics(WorkbenchModelConfig(protocol=CLEAN_INTERACTION_PROTOCOL,interaction_graph=True,contact_integration=True))
        prediction=model(self.batch)
        changed={key:value.clone() for key,value in self.batch.items()}
        for key in ('target_joint','target_points','target_velocity','target_endpoint_velocity'):
            changed[key][1,4:]=999
        torch.testing.assert_close(learning_loss(prediction,self.batch),learning_loss(prediction,changed),rtol=0,atol=0)


if __name__=='__main__':
    unittest.main()
