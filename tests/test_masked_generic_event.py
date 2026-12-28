"""Cloud-only information-boundary, sparse-label and exact recovery checks."""
import base64
import copy
import random
import unittest
from src.training_platform_guard import require_kaggle_compute


class MaskedStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_kaggle_compute()
        import torch
        torch.set_num_threads(2)

    def record(self):
        import numpy as np
        a=np.arange(4*3844,dtype=np.float32).reshape(4,3844)/10000
        return dict(schema='kaggle_multimodal_cleanexpert_f16_v3',timestamps_s=[0.,.125,.375,.5],source_timestamps_s=[1.,1.125,1.375,1.5],features_f16_b64=base64.b64encode(a.astype('<f2').tobytes()).decode())

    def test_causal_exact_clock_generic_only(self):
        import numpy as np
        from src.masked_generic_event import features
        r=self.record();x=features(r);self.assertEqual(x.shape,(4,5632));self.assertTrue((x[0,2816:]==0).all())
        np.testing.assert_array_equal(x[2,2816:],(x[2,:2816]-x[1,:2816])/.25)
        p=copy.deepcopy(r);p['timestamps_s']=p['timestamps_s'][:2];p['source_timestamps_s']=p['source_timestamps_s'][:2];p['features_f16_b64']=base64.b64encode(base64.b64decode(r['features_f16_b64'])[:2*3844*2]).decode();np.testing.assert_array_equal(features(p),x[:2])
        a=np.frombuffer(base64.b64decode(r['features_f16_b64']),dtype='<f2').copy().reshape(4,3844);a[:,2816:]=np.nan;r['features_f16_b64']=base64.b64encode(a.tobytes()).decode();r['point_timestamp_s']=-999;r['status']='unknown';r['role']='different';np.testing.assert_array_equal(features(r),x)

    def test_invalid_clock_rejected(self):
        from src.masked_generic_event import features
        r=self.record();r['source_timestamps_s'][2]=r['source_timestamps_s'][1]
        with self.assertRaises(ValueError):features(r)

    def test_fixed_capacity_mask_and_initialization(self):
        import torch
        from src.masked_generic_event import make_head
        models=[]
        for mask in ['appearance','combined','none']:
            torch.manual_seed(42);m=make_head(mask);m.eval();self.assertEqual(sum(p.numel() for p in m.parameters()),385665);models.append(m)
        for a,b in zip(models[0].parameters(),models[1].parameters()):self.assertTrue(torch.equal(a,b))
        x=torch.randn(2,6,5632,requires_grad=True);z=models[0](x);z.sum().backward();self.assertTrue((x.grad[:,:,2816:]==0).all())
        y=x.detach().clone();y[:,:,2816:]+=1000;self.assertTrue(torch.equal(z,models[0](y)))
        self.assertTrue(torch.equal(models[2](x),models[2](torch.randn_like(x))))

    def test_only_exact_sparse_labels_receive_gradient(self):
        import torch
        from src.masked_generic_event import confidence_losses
        z=torch.zeros(2,6,requires_grad=True);labels=torch.tensor([4,-1]);bg=torch.zeros_like(z,dtype=torch.bool);bg[0,1]=True
        p,b=confidence_losses(z,labels,bg);(p+b).backward();self.assertLess(float(z.grad[0,4]),0);self.assertGreater(float(z.grad[0,1]),0);self.assertEqual(int((z.grad!=0).sum()),2)
        with self.assertRaises(ValueError):confidence_losses(z,labels,bg.float())

    def test_bind_exact_native_label_and_reject_mismatch(self):
        from src.masked_generic_event import bind_background
        r=dict(video_id='x',status='accepted_point',frame_indices=[0,1,2],native_pts_s=[0.,1.,2.,3.,4.]);i=dict(video_id='x',role='training',source=['s','x'],declared_media_sha256='media',point_frame=4)
        a=dict(video_id='x',role='training',source=['s','x'],media_sha256='media',model_cache_gzip_sha256='cache',label=0,label_provenance='assistant_visual_review_exact_observation',human_gold=False,cache_observation_index=1,native_frame_index=1,timestamp_s=1.)
        self.assertEqual(bind_background(r,i,[a],'cache'),[1])
        for k,v in [('role','validation'),('label',None),('native_frame_index',2),('human_gold',True),('model_cache_gzip_sha256','wrong'),('timestamp_s',3.)]:
            bad={**a,k:v}
            with self.assertRaises(ValueError):bind_background(r,i,[bad],'cache')
        with self.assertRaises(ValueError):bind_background(r,i,[a,a],'cache')

    def test_recovery_rng_optimizer_stopper_roundtrip(self):
        import numpy as np
        import torch
        from src.research_state_codec import encode,decode
        from src.masked_generic_event import make_head
        random.seed(1);np.random.seed(1);torch.manual_seed(1);m=make_head('appearance');o=torch.optim.AdamW(m.parameters());x=torch.randn(1,3,5632)
        def step(model,opt):
            opt.zero_grad();loss=model(x).square().mean();loss.backward();opt.step();return loss.detach().clone()
        step(m,o);state=decode(encode(dict(model=m.state_dict(),optimizer=o.state_dict(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),best_epoch=1,stale=3)))
        expected=step(m,o);expected_weights={k:v.clone() for k,v in m.state_dict().items()}
        restored=make_head('appearance');opt=torch.optim.AdamW(restored.parameters());restored.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'])
        self.assertEqual(state['torch_rng'].dtype,torch.uint8);self.assertEqual(state['stale'],3);self.assertTrue(torch.equal(expected,step(restored,opt)))
        for k,v in restored.state_dict().items():self.assertTrue(torch.equal(v,expected_weights[k]))


if __name__=='__main__':unittest.main()
