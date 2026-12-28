import unittest
from src.training_platform_guard import require_kaggle_compute


class SpatialProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_kaggle_compute()
        import torch
        torch.set_num_threads(2)

    def test_region_cells_and_unknown_positive_outside_zero_gradient(self):
        import torch
        from src.spatial_scene_probe import roi_mask,regional_mil_loss
        mask=roi_mask([.25,.25,.75,.75],8,8);self.assertEqual(int(mask.sum()),16);tiny=roi_mask([.751,.19,.7511,.1901],80,80);self.assertGreaterEqual(int(tiny.sum()),1)
        z=torch.zeros(2,8,8,requires_grad=True);masks=torch.stack([mask,torch.zeros_like(mask)]);loss=regional_mil_loss(z,torch.tensor([True,False]),masks);loss.backward();self.assertTrue((z.grad[0][~mask]==0).all());self.assertTrue(torch.isfinite(z.grad).all())

    def test_only_past_actual_dt_and_history18(self):
        import torch
        from src.spatial_scene_probe import CausalMapState
        a=CausalMapState();first,valid=a.step(torch.ones(64,8,8),0.);self.assertFalse(valid);self.assertTrue((first[64:]==0).all());second,valid=a.step(torch.ones(64,8,8)*2,.125);self.assertTrue(valid);self.assertTrue((second[64:]==8).all())
        for i in range(2,30):a.step(torch.ones(64,8,8)*i,i*.125)
        self.assertEqual(len(a.history),18);reset,valid=a.step(torch.zeros(64,8,8),10.);self.assertFalse(valid)
        with self.assertRaises(ValueError):a.step(torch.zeros(64,8,8),9.)

    def test_same_capacity_seed_and_information_destroying_control(self):
        import torch
        from src.spatial_scene_probe import make_head,spatial_input
        torch.manual_seed(42);a=make_head('local');torch.manual_seed(42);b=make_head('pooled2x2');self.assertEqual(sum(p.numel() for p in a.parameters()),41633)
        for x,y in zip(a.parameters(),b.parameters()):self.assertTrue(torch.equal(x,y))
        x=torch.zeros(1,128,8,8);y=x.clone();x[:,:,0,0]=1.;y[:,:,1,1]=1.;self.assertTrue(torch.equal(spatial_input(x,'pooled2x2'),spatial_input(y,'pooled2x2')));self.assertFalse(torch.equal(spatial_input(x,'local'),spatial_input(y,'local')))

    def test_spatial_state_serialization_and_batch_probability(self):
        import torch
        from src.spatial_scene_probe import make_head
        from src.research_state_codec import encode,decode
        torch.manual_seed(7);m=make_head('local').eval();x=torch.randn(2,128,16,16)
        with torch.inference_mode():a=torch.sigmoid(m(x));b=torch.cat([torch.sigmoid(m(row[None])) for row in x])
        self.assertLessEqual(float((a-b).abs().max()),1e-5);state=decode(encode(m.state_dict()));self.assertTrue(all(torch.equal(v,state[k]) for k,v in m.state_dict().items()))


if __name__=='__main__':unittest.main()
