"""Kaggle-only tensor tests for the prospective loss; not performance results."""
import unittest
from unittest.mock import patch
import torch
from src.window_event_loss import joint_window_nll,native_pair_masks


class WindowEventLossTests(unittest.TestCase):
    def test_local_fitting_entrypoint_rejected_before_data_or_model(self):
        from scripts.maintenance.train_window_event_heads import run
        with patch.dict('os.environ',{'KAGGLE_KERNEL_RUN_TYPE':''}),self.assertRaisesRegex(RuntimeError,'KAGGLE_ONLY_TRAINING'):run(None)
    def masks(self,rows=1):
        return torch.tensor([[False,True,True,True]]*rows),torch.tensor([[False,True,False,False]]*rows)
    def test_confirmed_pair_beats_an_isolated_spike(self):
        valid,allowed=self.masks();positive=torch.tensor([True])
        sustained=joint_window_nll(torch.tensor([[3.,3.,-3.,-3.]]),valid,allowed,positive)
        isolated=joint_window_nll(torch.tensor([[-3.,3.,-3.,-3.]]),valid,allowed,positive)
        self.assertLess(float(sustained),float(isolated))
    def test_normal_penalty_requires_two_observations(self):
        valid,_=self.masks();allowed=torch.zeros_like(valid);positive=torch.tensor([False])
        sustained=joint_window_nll(torch.tensor([[3.,3.,-3.,-3.]]),valid,allowed,positive)
        isolated=joint_window_nll(torch.tensor([[-3.,3.,-3.,-3.]]),valid,allowed,positive)
        self.assertGreater(float(sustained),float(isolated))
    def test_normal_and_padding_gradients_are_finite(self):
        x=torch.tensor([[3.,3.,999.,999.]],requires_grad=True);valid=torch.tensor([[False,True,False,False]]);allowed=torch.zeros_like(valid)
        loss=joint_window_nll(x,valid,allowed,torch.tensor([False]));loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all());self.assertTrue(torch.equal(x.grad[:,2:],torch.zeros_like(x.grad[:,2:])))
        expected=joint_window_nll(x.detach()[:,:2],valid[:,:2],allowed[:,:2],torch.tensor([False]))
        self.assertTrue(torch.equal(loss,expected))
    def test_one_observation_normal_is_finite_and_positive_is_censored(self):
        x=torch.tensor([[8.]],requires_grad=True);mask=torch.tensor([[False]])
        loss=joint_window_nll(x,mask,mask,torch.tensor([False]));loss.backward();self.assertEqual(float(loss),0.);self.assertTrue(torch.isfinite(x.grad).all())
        with self.assertRaisesRegex(ValueError,'CENSORED_POSITIVE'):joint_window_nll(x,mask,mask,torch.tensor([True]))
    def test_native_masks_keep_the_original_window_and_elapsed_gate(self):
        r=dict(frame_indices=[0,1,2,3,4],native_pts_s=[0.,.01,.125,.5,.625],timestamps_s=[0.,.01,.125,.5,.625])
        valid,allowed=native_pair_masks(r,0.)
        self.assertEqual(valid,[False,False,True,True,True]);self.assertEqual(allowed,[False,False,True,True,False])
        self.assertEqual(native_pair_masks(r,None)[1],[False]*5)
    def test_class_balance_does_not_depend_on_normal_duplication(self):
        x=torch.tensor([[3.,3.,-3.,-3.],[-2.,-2.,-2.,-2.]]);valid,allowed=self.masks(2);allowed[1]=False;positive=torch.tensor([True,False])
        first=joint_window_nll(x,valid,allowed,positive,'balanced')
        ids=[0,1,1,1];second=joint_window_nll(x[ids],valid[ids],allowed[ids],positive[ids],'balanced')
        self.assertTrue(torch.allclose(first,second))


if __name__=='__main__':unittest.main()
