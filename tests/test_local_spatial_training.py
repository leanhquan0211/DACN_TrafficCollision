import unittest
from src.training_platform_guard import require_kaggle_compute


class LocalSpatialTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_kaggle_compute()
        import torch
        torch.set_num_threads(2)

    def test_pair_cache_is_exact_streaming_derivative_and_gap(self):
        import torch
        from src.spatial_scene_probe import CausalMapState
        from src.local_spatial_training import pair_map
        state=CausalMapState();previous=None;pt=None
        for i,t in enumerate([0.,.125,.25,1.]):
            current=torch.ones(64,8,8)*i;streamed,_=state.step(current,t);direct=pair_map(current,previous,t,pt);self.assertTrue(torch.equal(streamed.half(),direct));previous=current;pt=t

    def test_group_mass_equal_video_and_partial_labels(self):
        import torch
        from src.local_spatial_training import group_weights,weighted_mil_loss
        rows=[dict(group=g,video_id=v) for g,v in [('positive','p'),('author_normal','n'),('author_normal','n'),('reviewed_background','b1'),('reviewed_background','b2'),('reviewed_background','b2')]];weights=group_weights(rows);self.assertAlmostEqual(sum(weights[:1]),.5);self.assertAlmostEqual(sum(weights[1:3]),.25);self.assertAlmostEqual(weights[3],sum(weights[4:]));z=torch.zeros(3,4,4,requires_grad=True);labels=torch.tensor([True,False,False]);masks=torch.zeros_like(z,dtype=torch.bool);masks[0,1,1]=True;loss=weighted_mil_loss(z,labels,masks,torch.tensor([.5,.25,.25]));loss.backward();self.assertEqual(int((z.grad[0]!=0).sum()),1);self.assertTrue(torch.isfinite(z.grad).all())


if __name__=='__main__':unittest.main()
