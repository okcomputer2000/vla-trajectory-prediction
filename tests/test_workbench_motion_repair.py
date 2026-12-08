"""Causal motion features, geometry equivariance and runtime label isolation."""
import unittest
import torch
from predictive_guard.workbench_interactions import AlignedSurfaceMotion
from predictive_guard.workbench_kinematics import PandaKinematics
from predictive_guard.workbench_models import CoupledWorkbenchDynamics, WorkbenchModelConfig
from predictive_guard.workbench_data import INTERACTION_PROTOCOL, WorkbenchWindows
from torch.utils.data import DataLoader
import test_workbench as original_workbench


class MotionRepairTests(unittest.TestCase):
    def test_repaired_forward_is_causal_label_independent_and_differentiable(self):
        helper=original_workbench.WorkbenchTests(); helper.setUp()
        batch=next(iter(DataLoader(WorkbenchWindows([helper.interaction_episode()]),batch_size=2)))
        model=CoupledWorkbenchDynamics(WorkbenchModelConfig(protocol=INTERACTION_PROTOCOL,
          interaction_graph=True,aligned_history=True,robot_surface=True,aligned_sequence=True))
        prediction=model(batch)
        changed={k:torch.full_like(v,999.) if k.startswith('target_') or k in ('supervision_mask','loss_material') else v for k,v in batch.items()}
        altered=model(changed)
        for k in prediction: torch.testing.assert_close(prediction[k],altered[k],rtol=0,atol=0)
        changed=dict(batch,actions=batch['actions'].clone()); changed['actions'][:,4:]=1
        altered=model(changed)
        torch.testing.assert_close(prediction['points'][:,:4],altered['points'][:,:4],rtol=0,atol=0)
        (prediction['points'].square().mean()+prediction['initial_velocity'].square().mean()).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.aligned_state.parameters() if p.grad is not None),0)
        order=torch.randperm(16)
        changed=dict(batch)
        for k in ('queries','query_age','point_valid'): changed[k]=batch[k][:,order]
        changed['neighborhoods']=batch['neighborhoods'][:,:,order]
        altered=model(changed)
        torch.testing.assert_close(prediction['points'][:,:,order],altered['points'],rtol=1e-5,atol=1e-6)

    def test_timestamped_translation_and_missing_returns(self):
        torch.set_num_threads(2)
        motion=AlignedSurfaceMotion(.05)
        support=torch.zeros(1,4,8,9)
        offsets=torch.linspace(-.005,.005,8)
        velocity=torch.tensor([.3,-.1,-1.])
        for t in range(4):
            age=(3-t)*.05+.05
            support[0,t,:,:3]=torch.tensor([.6,0.,.4])-velocity*(age-.05)
            support[0,t,:,0]+=offsets
            support[0,t,:,3:6]=torch.tensor([.2,.4,.7])
            support[0,t,:,6]=.05; support[0,t,:,7:]=1
        queries=torch.tensor([[[.6,0.,.4]]])
        result=motion(queries,torch.tensor([[.05]]),support,torch.ones(1,1))
        torch.testing.assert_close(result[0,0,:3],velocity,atol=.02,rtol=0)
        self.assertTrue(torch.isfinite(result).all())
        support[...,7:]=0
        result=motion(queries,torch.tensor([[.05]]),support,torch.ones(1,1))
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(float(result[...,6]),0.)

    def test_robot_geometry_follows_rigid_base_transform(self):
        k=PandaKinematics(surface_geometry=True)
        positions,rotations=k(torch.zeros(2,9))
        surface=k.surface(positions,rotations)
        translation=torch.tensor([1.,-.4,.2])
        torch.testing.assert_close(k.surface(positions+translation,rotations),surface+translation)
        self.assertEqual(surface.shape,(2,512,3))
        self.assertTrue(torch.isfinite(surface).all())

    def test_accelerating_history_retains_sequence_instead_of_claiming_mean_is_instantaneous(self):
        motion=AlignedSurfaceMotion(.05,sequence=True)
        support=torch.zeros(1,4,8,9)
        for t in range(4):
            elapsed=.10+.05*t
            support[0,t,:,:3]=torch.tensor([.6,0.,.8-4*elapsed*elapsed])
            support[0,t,:,3:6]=torch.tensor([.2,.4,.7])
            support[0,t,:,6]=.05; support[0,t,:,7:]=1
        query=support[:,-1,:1,:3]
        result=motion(query,torch.tensor([[.05]]),support,torch.ones(1,1))
        self.assertEqual(result.shape,(1,1,44))
        torch.testing.assert_close(result[0,0,5],torch.tensor(-8.),atol=.01,rtol=0)
        self.assertGreater(abs(float(result[0,0,2])-(-8*.25)),.3)
        # Positions and acquisition times stay available for the learned
        # decision-time correction, rather than being thrown away after fitting.
        sequence=result[...,12:].reshape(1,1,4,8)
        torch.testing.assert_close(sequence[0,0,:,3],torch.tensor([.2,.15,.1,.05]),atol=1e-6,rtol=0)

if __name__=='__main__': unittest.main()
