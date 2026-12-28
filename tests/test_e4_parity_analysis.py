import copy
import unittest
import numpy as np
from scripts.maintenance.kaggle_e4_parity_probe import encode_array
from scripts.maintenance.analyze_e4_parity_probe import compare,restored


class ParityAnalysis(unittest.TestCase):
    def record(self,array):
        return dict(video_id='fixture',frame_index=53,source='reference_tensor',device='cpu',
            pixel_sha256='pixel',tensor_sha256='tensor',tensor_shape=[1,3,2,2],
            max_confidence=.3,boxes=[],dense=encode_array(array))

    def test_coordinates_do_not_pollute_confidence_error(self):
        a=np.zeros((1,5,2),dtype=np.float32);b=a.copy();b[:,0,:]=100.
        result=compare(self.record(a),self.record(b))
        self.assertEqual(result['dense_confidence_max_absolute_delta'],0.)
        self.assertEqual(result['dense_coordinates_max_absolute_delta'],100.)

    def test_causal_restoration_requires_both_cpu_and_T4_observations(self):
        cpu=dict(b_device='cpu',absolute_max_confidence_delta=1e-6,dense_confidence_max_absolute_delta=1e-6)
        gpu=dict(cpu,b_device='0')
        self.assertFalse(restored([]));self.assertFalse(restored([cpu]));self.assertTrue(restored([cpu,gpu]))
        gpu['dense_confidence_max_absolute_delta']=.01;self.assertFalse(restored([cpu,gpu]))


if __name__=='__main__':unittest.main()
