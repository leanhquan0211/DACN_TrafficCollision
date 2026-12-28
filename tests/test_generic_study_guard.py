import unittest


class GenericGuardTests(unittest.TestCase):
    def test_partition_does_not_change_arms_or_admit_partial_final(self):
        from src.generic_study_guard import training_partition
        self.assertEqual(training_partition('joint_window',True),['joint_window'])
        for text,flag in [('unknown',True),('point_common,point_common',True),('joint_window',False)]:
            with self.assertRaises(ValueError):training_partition(text,flag)

    def test_precise_camera_exclusion(self):
        from src.generic_study_guard import validate_corrected_development
        a={'video_id':'positive','role':'training','source':['ACCIDENT','a']};b={'video_id':'20220620_acci-bg41','role':'training','source':['TAD','20220620_acci-bg41']};c={'video_id':'val','role':'validation','source':['TAD','val']}
        self.assertFalse(validate_corrected_development([a,b,c],[a,c])['global_camera_independence_certified'])
        with self.assertRaises(ValueError):validate_corrected_development([a,b,c],[a,b,c])
        with self.assertRaises(ValueError):validate_corrected_development([a,b,c],[a])

    def test_no_expert_architectures(self):
        from src.generic_study_guard import validate_generic_modes
        validate_generic_modes(['generic_gru','video_gru'])
        for modes in [['expert_frame'],['fusion_delta_gru'],['clock_gru'],['generic_gru','generic_gru']]:
            with self.assertRaises(ValueError):validate_generic_modes(modes)

    def test_expert_columns_have_no_output_or_gradient_influence(self):
        import torch
        from src.multimodal_temporal_heads import make_head,INPUT_DIMS
        from src.generic_study_guard import ALLOWED_MODES
        torch.manual_seed(42)
        for mode in ALLOWED_MODES:
            model=make_head(mode,8).eval();x=torch.randn(2,6,INPUT_DIMS,requires_grad=True);y=x.detach().clone();y[:,:,2816:3841]=12345;y[:,:,6660:]=12345
            a,_=model(x);b,_=model(y);self.assertTrue(torch.equal(a,b),mode)
            a.sum().backward();self.assertEqual(float(x.grad[:,:,2816:3841].abs().max()),0.,mode);self.assertEqual(float(x.grad[:,:,6660:].abs().max()),0.,mode)

    def test_bank_uses_causal_logits_without_expert_gate(self):
        from src.generic_study_guard import study_bank
        p={('arm','generic_gru',s):{'v':dict(probabilities=[.5,.7,.9],logits=[0.,1.,2.],timestamps_s=[0.,.1,.2])} for s in [1,2,3]};clock={'v':dict(probabilities=[0.,0.,0.],phase_s=None)}
        b,d=study_bank(p,['arm'],['generic_gru'],[1,2,3],clock)
        for name,definition in d.items():self.assertFalse(definition['clean_B0_gate'])
        prefix={k:{'v':{name:values[:2] for name,values in v['v'].items()}} for k,v in p.items()};short_clock={'v':dict(probabilities=[0.,0.],phase_s=None)}
        a,_=study_bank(prefix,['arm'],['generic_gru'],[1,2,3],short_clock)
        self.assertEqual(a['arm__generic_gru__contrast1.0']['v']['probabilities'],b['arm__generic_gru__contrast1.0']['v']['probabilities'][:2])


if __name__=='__main__':unittest.main()
