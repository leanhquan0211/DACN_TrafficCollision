import unittest
from unittest.mock import patch


class DensityTests(unittest.TestCase):
    def test_local_fit_guard(self):
        from src.latent_density_gate import fit_density
        with patch('src.training_platform_guard.require_kaggle_training',side_effect=RuntimeError('blocked')):
            with self.assertRaises(RuntimeError):fit_density([],[])

    def test_shared_covariance_and_clip_weight(self):
        import numpy as np
        from src.latent_density_gate import fit_density,density_distances
        p=[[2.,0.],[3.,1.],[4.,0.]];clips=[np.array([[-2.,0.],[-3.,1.]]),np.array([[-4.,0.]])]
        with patch('src.training_platform_guard.require_kaggle_training'):
            m=fit_density(p,clips);n=fit_density(p,[np.repeat(clips[0],3,axis=0),clips[1]])
        np.testing.assert_allclose(m['precision'],n['precision'],rtol=1e-12,atol=1e-12)
        self.assertTrue(np.linalg.eigvalsh(m['precision']).min()>0)
        _,margin=density_distances([[3.,0.],[-3.,0.]],m);self.assertGreater(margin[0],0);self.assertLess(margin[1],0)

    def test_gate_and_prefix_invariance(self):
        from src.latent_density_gate import gate_scores
        p=[.3,.8,.9];d=[1.,4.,2.];m=[2.,3.,-1.]
        self.assertEqual(gate_scores(p,d,m,2.5,0.),[.3,0.,0.])
        self.assertEqual(gate_scores(p[:2],d[:2],m[:2],2.5,0.),gate_scores(p,d,m,2.5,0.)[:2])
        with self.assertRaises(ValueError):gate_scores([.5],[float('nan')],[0.])

    def test_prediction_guard(self):
        from src.latent_density_gate import predict_hidden
        with patch('src.training_platform_guard.require_kaggle_compute',side_effect=RuntimeError('blocked')):
            with self.assertRaises(RuntimeError):predict_hidden({},[])


if __name__=='__main__':unittest.main()
