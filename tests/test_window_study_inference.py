import unittest
from unittest.mock import patch
import numpy as np
from src.window_study_inference import study_ensembles,select_rate_secondary


class WindowStudyInferenceTests(unittest.TestCase):
    def test_equal_seed_and_architecture_weights_preserve_phase_scope(self):
        predictions={};modes=['fusion_delta_gru','fusion_phase_gru'];seeds=[1,2,3]
        for mode in modes:
            for seed in seeds:
                probability=.1*seed+(.6 if mode=='fusion_phase_gru' else 0.)
                predictions[('joint_window',mode,seed)]={'v':dict(probabilities=[probability]*2,phase_s=[.25,.5] if mode=='fusion_phase_gru' else None)}
        bank,definitions=study_ensembles(predictions,['joint_window'],modes,seeds,{}, {})
        self.assertTrue(np.allclose(bank['joint_window__fusion_delta_gru']['v']['probabilities'],[.2,.2]))
        self.assertTrue(np.allclose(bank['joint_window__equal_mix']['v']['probabilities'],[.5,.5]))
        self.assertEqual(bank['joint_window__equal_mix']['v']['phase_s'],[.25,.5]);self.assertEqual(len(definitions['joint_window__equal_mix']),6)
    def test_secondary_prioritizes_normal_rate_without_choosing_clock(self):
        grid={'a/p0.10/c0.0/phase0/causal_peak':dict(recall=.6,precision=.62,f1=.61,false_alerts_per_hour=1208.),'b/p0.90/c1.5/phase0/level':dict(recall=.4,precision=.95,f1=.56,false_alerts_per_hour=0.),'clock_gru/p0.50/c0.0/phase0/level':dict(recall=.9,precision=1.,f1=.95,false_alerts_per_hour=0.)}
        chosen=select_rate_secondary({},grid,.4)
        self.assertEqual(chosen['secondary']['ensemble'],'b');self.assertEqual(chosen['secondary']['decision'],'level')
    def test_recall_floor_is_not_silently_relaxed(self):
        grid={'a/p0.90/c1.5/phase0/level':dict(recall=.39,precision=1.,f1=.56,false_alerts_per_hour=0.)}
        with self.assertRaisesRegex(ValueError,'Recall floor'):select_rate_secondary({},grid,.4)
    def test_local_study_rejected_before_model_and_input_access(self):
        from scripts.maintenance.kaggle_window_objective_study import run
        with patch.dict('os.environ',{'KAGGLE_KERNEL_RUN_TYPE':''}),self.assertRaisesRegex(RuntimeError,'KAGGLE_ONLY_COMPUTE'):run(None)


if __name__=='__main__':unittest.main()
