import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import torch
from src.scene_point_probe import causal_features,sample_sequence,point_target,make_model,point_loss,FEATURE_NAMES


def row(i,x=0.,candidates=None):
    return dict(frame_index=i,timestamp_s=i*.1,b2_details=dict(tracks=[dict(track_id=7,observed=True,
        center_norm=[x,.5],bbox_norm=[x,.4,x+.1,.6],class_name='car',confidence=.8)],candidates=candidates or []))


class ScenePointTests(unittest.TestCase):
    def test_causal_velocity_no_candidate_gate(self):
        _,old=causal_features(row(0),{});values,_=causal_features(row(1,.1),old)
        self.assertEqual(len(values),len(FEATURE_NAMES));self.assertAlmostEqual(values[15],1.)
        changed=row(1,.1,[dict(rule_score=100)]);self.assertEqual(values,causal_features(changed,old)[0])
    def test_missing_frame_breaks_derivative(self):
        _,old=causal_features(row(0),{});values,_=causal_features(row(2,.1),old);self.assertEqual(values[14],0.)
    def test_uniform_sampling_does_not_depend_on_point(self):
        result=sample_sequence([row(i,i*.01) for i in range(10)])
        self.assertEqual(result['frame_indices'],[0,3,5,8,9]);self.assertEqual(point_target(result['timestamps_s'],.31),2)
        with self.assertRaises(ValueError):point_target(result['timestamps_s'],1.)
    def test_prefix_invariance_and_clock_control(self):
        torch.manual_seed(2);x=torch.randn(2,9,len(FEATURE_NAMES))
        for mode in ['scene_frame_mlp','scene_causal_gru','causal_clock_gru']:
            model=make_model(mode,len(FEATURE_NAMES)).eval()
            with torch.inference_mode():
                self.assertTrue(torch.allclose(model(x)[:,:4],model(x[:,:4]),atol=1e-7))
                if mode=='causal_clock_gru':self.assertTrue(torch.equal(model(x),model(x*99)))
    def test_padding_not_a_background_target(self):
        a=point_loss(torch.tensor([[1.,2.,1000.]]),torch.tensor([2]),torch.tensor([1]))
        b=point_loss(torch.tensor([[1.,2.]]),torch.tensor([2]),torch.tensor([1]));self.assertTrue(torch.equal(a,b))
    def test_local_training_rejected_before_mutation(self):
        from scripts.maintenance.train_scene_point_probe import run
        with tempfile.TemporaryDirectory() as stage:
            out=Path(stage)/'out'
            with self.assertRaisesRegex(RuntimeError,'KAGGLE_ONLY_TRAINING'):run(Path('missing'),Path('missing'),out)
            self.assertFalse(out.exists())


if __name__=='__main__':unittest.main()
