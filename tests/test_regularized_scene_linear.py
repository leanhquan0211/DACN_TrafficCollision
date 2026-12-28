"""Meaningful Kaggle-only class/source weight, absence and optimization tests."""
import unittest
from src.training_platform_guard import require_kaggle_compute


class LinearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_kaggle_compute()
        import torch
        torch.set_num_threads(2)

    def test_equal_clip_and_fixed_class_mass(self):
        import torch
        from src.regularized_scene_linear import balanced_weights
        groups=['positive','positive','normal','normal','normal','background','background'];videos=['p1','p2','n1','n2','n2','b1','b1']
        for q in [0.,.5]:
            w=balanced_weights(groups,videos,q);self.assertAlmostEqual(float(w[:2].sum()),.5);self.assertAlmostEqual(float(w[2:5].sum()),.5*(1-q));self.assertAlmostEqual(float(w[5:].sum()),.5*q);self.assertAlmostEqual(float(w[2]),float(w[3:5].sum()))
        with self.assertRaises(ValueError):balanced_weights(['unknown'],['x'],.5)

    def test_no_recurrent_position_counter_and_channel_mask(self):
        import torch
        from src.regularized_scene_linear import make_head
        for mask in ['appearance','combined','none']:
            torch.manual_seed(42);m=make_head(mask);self.assertEqual(sum(p.numel() for p in m.parameters()),5633);x=torch.randn(2,7,5632);permutation=torch.tensor([6,2,0,1,4,3,5]);a=m(x);b=m(x[:,permutation]);self.assertTrue(torch.allclose(a[:,permutation],b,atol=1e-6,rtol=0));self.assertTrue(torch.allclose(a[:,:3],m(x[:,:3]),atol=1e-6,rtol=0))
            if mask=='appearance':
                changed=x.clone();changed[:,:,2816:]+=100.;self.assertTrue(torch.equal(a,m(changed)))
            if mask=='none':self.assertTrue(torch.equal(a,m(torch.randn_like(x))))

    def test_loss_gradients_only_supervised_rows_and_l2_excludes_bias(self):
        import torch
        from src.regularized_scene_linear import make_head,binary_objective,balanced_weights
        m=make_head('appearance');x=torch.randn(3,5632,requires_grad=True);y=torch.tensor([1.,0.,0.]);weights=balanced_weights(['positive','normal','background'],['p','n','b'],0.);loss=binary_objective(m,x,y,weights,.1);loss.backward();self.assertTrue((x.grad[2]==0).all());self.assertTrue((x.grad[:,2816:]==0).all());penalty=m.penalty().item()
        with torch.no_grad():m.linear.bias.add_(100.)
        self.assertEqual(penalty,m.penalty().item())

    def test_strong_wolfe_optimizer_state_roundtrip(self):
        import torch
        from src.regularized_scene_linear import make_head,binary_objective,balanced_weights
        from src.research_state_codec import encode,decode
        torch.manual_seed(1);m=make_head('combined');x=torch.randn(6,5632);y=torch.tensor([1.,1.,0.,0.,0.,0.]);w=balanced_weights(['positive']*2+['normal']*2+['background']*2,['p1','p2','n','n','b','b'],.5)
        def optimizer(model):return torch.optim.LBFGS(model.parameters(),lr=1,max_iter=1,max_eval=10,history_size=10,line_search_fn='strong_wolfe')
        def step(model,opt):
            def closure():
                opt.zero_grad();loss=binary_objective(model,x,y,w,.1);loss.backward();return loss
            opt.step(closure)
        opt=optimizer(m);initial=float(binary_objective(m,x,y,w,.1).detach());step(m,opt);saved=decode(encode(dict(model=m.state_dict(),optimizer=opt.state_dict())));step(m,opt);expected={k:v.clone() for k,v in m.state_dict().items()};self.assertLess(float(binary_objective(m,x,y,w,.1).detach()),initial)
        restored=make_head('combined');newopt=optimizer(restored);restored.load_state_dict(saved['model']);newopt.load_state_dict(saved['optimizer']);step(restored,newopt)
        for k,v in restored.state_dict().items():self.assertTrue(torch.equal(v,expected[k]))

    def test_vectorized_heads_and_bias_eligibility(self):
        import base64
        import numpy as np
        import torch
        from src.regularized_scene_linear import make_head,predict,ensembles
        from src.research_state_codec import encode
        r=dict(schema='kaggle_multimodal_cleanexpert_f16_v3',timestamps_s=[0.,.125,.25],source_timestamps_s=[0.,.125,.25],features_f16_b64=base64.b64encode(np.zeros((3,3844),dtype='<f2').tobytes()).decode());scaler=dict(scaler_mean_b64=base64.b64encode(np.zeros(5632,dtype='<f8').tobytes()).decode(),scaler_scale_b64=base64.b64encode(np.ones(5632,dtype='<f8').tobytes()).decode());checkpoints=[];conditions=[dict(id='a',mask='appearance'),dict(id='ad',mask='combined'),dict(id='bias_only',mask='none')]
        for condition in conditions:
            for seed in [42,123,2026]:
                m=make_head(condition['mask']);checkpoints.append(dict(condition=condition['id'],mask=condition['mask'],seed=seed,state=encode(m.state_dict()),**scaler))
        predictions=predict({'v':r},checkpoints);bank,definitions=ensembles(predictions,conditions,[42,123,2026]);self.assertFalse(definitions['bias_only']['eligible_primary']);self.assertFalse(definitions['bias_only']['eligible_secondary']);self.assertEqual(len(definitions['equal_visual_mix']['members']),6)
        for c in checkpoints:
            single=predict({'v':r},[c])[(c['condition'],c['seed'])]['v']['probabilities'];np.testing.assert_allclose(single,predictions[(c['condition'],c['seed'])]['v']['probabilities'],atol=1e-5,rtol=0)


if __name__=='__main__':unittest.main()
