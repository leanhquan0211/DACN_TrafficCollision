"""Cloud-only inference boundary and eligibility tests for v101."""
import unittest
from src.training_platform_guard import require_kaggle_compute


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):require_kaggle_compute()

    def test_operator_bank_causal_and_nonvisual_never_eligible(self):
        from src.masked_motion_inference import score_bank
        records={'x':dict(timestamps_s=[i*.125 for i in range(40)])};z=[float(i%7)/5 for i in range(40)]
        predictions={(c,s):{'x':dict(logits=z,probabilities=[.5]*40,phase_s=None)} for c in ['a_bg0','a_bg1','ad_bg0','ad_bg1','time_only'] for s in [42,123,2026]}
        bank,definitions=score_bank(predictions,records,[42,123,2026]);self.assertEqual(len(bank),54)
        self.assertEqual(sum(d['eligible_primary'] for d in definitions.values()),45)
        for name,d in definitions.items():
            self.assertEqual(d['eligible_primary'],not name.startswith('time_only'));self.assertEqual(d['eligible_primary'],d['eligible_secondary']);self.assertFalse(d['B0_inputs_or_gate'])
        shortened={key:{'x':{field:(value[:24] if isinstance(value,list) else value) for field,value in rows['x'].items()}} for key,rows in predictions.items()};prefix,_=score_bank(shortened,{'x':dict(timestamps_s=records['x']['timestamps_s'][:24])},[42,123,2026])
        for name in bank:self.assertEqual(bank[name]['x']['probabilities'][:24],prefix[name]['x']['probabilities'])
        self.assertEqual(len(definitions['equal_visual_mix__raw']['members']),12)

    def test_batch_inference_state_and_declared_mask(self):
        import base64
        import numpy as np
        import torch
        from src.masked_generic_event import make_head
        from src.masked_motion_inference import predict_records
        from src.research_state_codec import encode
        torch.set_num_threads(2);m=make_head('appearance');r=dict(schema='kaggle_multimodal_cleanexpert_f16_v3',timestamps_s=[0.,.125,.25],source_timestamps_s=[0.,.125,.25],features_f16_b64=base64.b64encode(np.zeros((3,3844),dtype='<f2').tobytes()).decode())
        c=dict(schema='masked_generic_head_v1',condition='a_bg0',seed=42,mask='appearance',state=encode(m.state_dict()),scaler_mean_b64=base64.b64encode(np.zeros(5632,dtype='<f8').tobytes()).decode(),scaler_scale_b64=base64.b64encode(np.ones(5632,dtype='<f8').tobytes()).decode())
        a=predict_records({'a':r,'b':r},[c],1);b=predict_records({'a':r,'b':r},[c],32)
        np.testing.assert_allclose(a[('a_bg0',42)]['a']['probabilities'],b[('a_bg0',42)]['a']['probabilities'],atol=1e-5,rtol=0)
        c['mask']='combined'
        with self.assertRaises(ValueError):predict_records({'a':r},[c])

    def test_selector_excludes_better_nonvisual_from_both_profiles(self):
        from unittest.mock import patch
        from scripts.maintenance.kaggle_masked_motion_final import choose
        bank={name:{'v':dict(probabilities=[value])} for name,value in [('visual',.6),('time_diagnostic',.99)]}
        definitions={name:dict(eligible_primary=name=='visual',eligible_secondary=name=='visual',operator='raw') for name in bank}
        bg=dict(records=[dict(role='validation',video_id='v',cache_observation_index=0) for _ in range(30)])
        def score(item,record,prob,*args,**kwargs):return dict(value=prob[0]),None
        def metric(rows):return dict(f1=rows[0]['value'],precision=.7,recall=.5,false_alerts_per_hour=1.)
        with patch('src.cloud_scene_evaluation.score_record',side_effect=score),patch('src.cloud_scene_evaluation.metrics',side_effect=metric):
            selection,profiles,grid,probes=choose([dict(role='validation',video_id='v')],{'v':{}},bank,definitions,bg)
        self.assertEqual(selection['primary']['ensemble'],'visual');self.assertEqual(selection['secondary']['ensemble'],'visual');self.assertEqual(selection['nonvisual_best_validation']['metrics']['f1'],.99)
        with self.assertRaises(ValueError):choose([dict(role='protected_final')],{},bank,definitions,bg)


if __name__=='__main__':unittest.main()
