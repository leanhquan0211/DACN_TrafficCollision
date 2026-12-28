import unittest
from unittest.mock import patch
import numpy as np
import torch
import base64
from src.multimodal_temporal_heads import MODES,INPUT_DIMS,DIMS,features,make_head,losses,pack_tensor,unpack_state,target


class MultimodalHeadTests(unittest.TestCase):
    def test_all_heads_causal_prefix_and_serializable(self):
        torch.manual_seed(7);x=torch.randn(1,5,INPUT_DIMS)
        for mode in MODES:
            model=make_head(mode).eval()
            with torch.inference_mode():
                full,phase=model(x);prefix,pp=model(x[:,:3])
                self.assertTrue(torch.allclose(full[:,:3],prefix,atol=1e-6),mode)
                if phase is not None:self.assertTrue(torch.allclose(phase[:,:3],pp,atol=1e-6))
            state={k:pack_tensor(v) for k,v in model.state_dict().items()};restored=unpack_state(state)
            for name,value in model.state_dict().items():self.assertTrue(torch.equal(value,restored[name]))
    def test_phase_is_not_a_normal_background_label(self):
        scores=torch.zeros(2,4);phase=torch.ones(2,4);lengths=torch.tensor([4,4]);labels=torch.tensor([-1,-1]);relative=torch.ones(2,4)*999
        total,event,aux=losses(scores,phase,lengths,labels,relative)
        self.assertEqual(float(aux),0.);self.assertEqual(float(total),float(event))
    def test_censored_positive_never_becomes_normal(self):
        record=dict(status='accepted_point',point_timestamp_s=2.,timestamps_s=[0.,1.])
        self.assertIsNone(target(record))
        self.assertEqual(target(dict(status='accepted_author_normal_clip')),-1)
    def test_local_fit_rejected_before_tensor_or_file_io(self):
        from argparse import Namespace
        from scripts.maintenance.train_multimodal_heads import run
        with patch.dict('os.environ',{'KAGGLE_KERNEL_RUN_TYPE':''}):
            with self.assertRaisesRegex(RuntimeError,'KAGGLE_ONLY_TRAINING'):run(Namespace())
    def test_input_features_do_not_depend_on_gt_point_or_filename(self):
        array=np.arange(3*DIMS,dtype=np.float32).reshape(3,DIMS)*.0001
        record=dict(features_f16_b64=base64.b64encode(array.astype('<f2').tobytes()).decode('ascii'),timestamps_s=[0.,.125,.25],source_timestamps_s=[0.,.125,.25],video_id='a',point_timestamp_s=.125)
        other={**record,'video_id':'completely_different','point_timestamp_s':999.}
        self.assertTrue(np.array_equal(features(record),features(other)))


if __name__=='__main__':unittest.main()
