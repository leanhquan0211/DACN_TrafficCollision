import unittest
import numpy as np
from src.causal_score_contrast import contrast_scores,gated_scores
from src.scene_visual_model import CausalSceneEpisodes


class CausalContrastTests(unittest.TestCase):
    def test_constant_offset_invariance(self):
        z=[2.,2.1,5.,4.,1.,3.];t=[i*.125 for i in range(len(z))]
        self.assertTrue(np.allclose(contrast_scores(z,t,1.),contrast_scores([x+7. for x in z],t,1.),atol=1e-12,rtol=0))
    def test_constant_high_score_never_becomes_an_alert(self):
        self.assertEqual(contrast_scores([20.]*10,[i*.125 for i in range(10)],1.),[0.]*10)
    def test_prefix_is_causal(self):
        z=[0.,0.,3.,3.,0.,9.];t=[i*.125 for i in range(len(z))]
        self.assertEqual(contrast_scores(z,t,1.)[:4],contrast_scores(z[:4],t[:4],1.))
    def test_pulse_confirms_now_without_backdating(self):
        z=[0.,0.,3.,3.,0.];t=[i*.125 for i in range(len(z))];s=contrast_scores(z,t,1.);tracker=CausalSceneEpisodes(.5)
        emissions=[tracker.step(i,time,score) for i,(time,score) in enumerate(zip(t,s))]
        self.assertFalse(any(emissions[:3]));self.assertTrue(emissions[3]);self.assertEqual(tracker.events[0]['frame_index'],3)
    def test_time_and_gate_guards(self):
        with self.assertRaises(ValueError):contrast_scores([1.,2.],[0.,0.],1.)
        self.assertEqual(gated_scores([.8,.9],[.01,.10],.03),[0.,.9])


if __name__=='__main__':unittest.main()
