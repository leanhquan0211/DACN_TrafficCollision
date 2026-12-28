import unittest
from unittest.mock import patch
import torch
from src.scene_visual_model import make_model,null_point_loss,CausalSceneEpisodes,CausalPeakOnsets,episodes_on_native_clock,DIMENSIONS


class VisualModelTests(unittest.TestCase):
    def test_full_prefix_models_are_causal(self):
        torch.manual_seed(7);x=torch.randn(2,8,DIMENSIONS*2)
        for mode in ['visual_frame','visual_gru','visual_delta_gru','clock_gru']:
            model=make_model(mode).eval()
            with torch.inference_mode():self.assertTrue(torch.allclose(model(x)[:,:4],model(x[:,:4]),atol=1e-6))
    def test_null_and_point_targets_mask_padding(self):
        a=null_point_loss(torch.tensor([[1.,2.,999.],[-2.,-3.,999.]]),torch.tensor([2,2]),torch.tensor([1,-1]))
        b=null_point_loss(torch.tensor([[1.,2.],[-2.,-3.]]),torch.tensor([2,2]),torch.tensor([1,-1]))
        self.assertTrue(torch.equal(a,b))
    def test_scene_requires_unique_observations_and_elapsed_then_rearms(self):
        tracker=CausalSceneEpisodes(.5)
        self.assertFalse(tracker.step(0,0.,.8));self.assertFalse(tracker.step(1,.01,.8));self.assertTrue(tracker.step(2,.05,.8))
        tracker.step(3,.2,0.);tracker.step(4,.4,0.)
        self.assertFalse(tracker.step(5,.6,.8));self.assertTrue(tracker.step(6,.8,.8));self.assertEqual(len(tracker.events),2)
    def test_hold_does_not_count_as_another_observation(self):
        record=dict(frame_indices=[0,5],timestamps_s=[0.,.2]);pts=[i*.04 for i in range(10)]
        result=episodes_on_native_clock(record,[.8,.8],pts,.5)
        self.assertEqual(len(result['events']),1);self.assertEqual(result['events'][0]['frame_index'],5)
        self.assertFalse(any(result['active_flags'][:5]));self.assertTrue(all(result['active_flags'][5:]))
    def test_local_training_rejected_before_io(self):
        from pathlib import Path
        from scripts.maintenance.train_scene_visual_heads import run
        with patch.dict('os.environ',{'KAGGLE_KERNEL_RUN_TYPE':''}):
            with self.assertRaisesRegex(RuntimeError,'KAGGLE_ONLY_TRAINING'):run(Path('missing-data'),Path('missing-config'),Path('forbidden-output'))
    def test_peak_confirmation_never_backdates_or_uses_future(self):
        detector=CausalPeakOnsets(.5)
        self.assertFalse(detector.step(10,1.,.9));self.assertEqual(detector.events,[])
        self.assertFalse(detector.step(11,1.01,.8))
        self.assertTrue(detector.step(12,1.125,.7))
        self.assertEqual(detector.events[0]['frame_index'],12);self.assertEqual(detector.events[0]['source_peak_frame'],10)
        self.assertEqual(detector.events[0]['timestamp_s'],1.125)


if __name__=='__main__':unittest.main()
