import math
import unittest


class LocalSalienceTests(unittest.TestCase):
    def test_member_bank_and_startup_control(self):
        from src.causal_local_salience import salience_bank,local_salience
        t=[i/8 for i in range(24)];p={('a',mode,seed):{'v':dict(logits=[float(i%3) for i in range(24)])} for mode in ['generic_gru','yolo_frame'] for seed in [1,2,3]}
        bank,definitions=salience_bank(p,['a'],['generic_gru','yolo_frame'],[1,2,3],{'v':dict(timestamps_s=t)})
        self.assertEqual(len(bank),24);self.assertEqual(len(definitions['a__equal_mix__salience2.0_m18']['members']),6)
        self.assertEqual(local_salience([-100.],[0.],1.,0),[1.])
        self.assertEqual(bank['a__equal_mix__salience2.0_m18']['v']['probabilities'][:17],[0.]*17)

    def test_prefix_and_offset_invariance(self):
        from src.causal_local_salience import local_salience
        z=[float(i%7)/4 for i in range(40)];t=[i/8 for i in range(40)]
        full=local_salience(z,t,2.,18)
        self.assertEqual(local_salience(z[:25],t[:25],2.,18),full[:25])
        shifted=local_salience([v+1000 for v in z],t,2.,18)
        for a,b in zip(full,shifted):self.assertAlmostEqual(a,b,places=12)

    def test_constant_scores_and_maturity(self):
        from src.causal_local_salience import local_salience
        t=[i/8 for i in range(40)];p=local_salience([1000.]*40,t,2.,18)
        self.assertEqual(p[:17],[0.]*17)
        for value in p[17:]:self.assertAlmostEqual(value,1/17,places=12)
        self.assertEqual(local_salience([3.]*4,[0.,.1,.2,.3],8.,18),[0.]*4)

    def test_numerical_stability_and_invalid_inputs(self):
        from src.causal_local_salience import local_salience
        p=local_salience([10000.,-10000.,10000.],[0.,.1,.2],1.,0)
        self.assertTrue(all(math.isfinite(v) and 0<=v<=1 for v in p))
        for z,t in [([0.,1.],[0.,0.]),([float('nan')],[0.])]:
            with self.assertRaises(ValueError):local_salience(z,t,1.,0)

    def test_two_events_recover_after_finite_history(self):
        from src.causal_local_salience import local_salience
        from src.scene_visual_model import episodes_on_native_clock
        t=[i/8 for i in range(144)];z=[-5.]*len(t)
        for i in [32,33,96,97]:z[i]=5.
        p=local_salience(z,t,2.,18);record=dict(frame_indices=list(range(len(t))),timestamps_s=t)
        result=episodes_on_native_clock(record,p,t,.3,.5,'causal_peak')
        self.assertEqual(len(result['events']),2)


if __name__=='__main__':unittest.main()
