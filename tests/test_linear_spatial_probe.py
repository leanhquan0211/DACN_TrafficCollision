import unittest


class LinearSpatialTests(unittest.TestCase):
    def test_capacity_linearity_and_serialization(self):
        import torch
        from src.linear_spatial_probe import make_head
        from src.research_state_codec import encode, decode
        torch.manual_seed(42)
        model = make_head('local').eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 129)
        x = torch.randn(4, 128, 8, 8)
        y = torch.randn_like(x)
        with torch.inference_mode():
            self.assertTrue(torch.allclose(model((x + y) / 2), (model(x) + model(y)) / 2, atol=1e-6, rtol=1e-6))
            single = torch.cat([model(v[None]) for v in x])
            self.assertLessEqual(float((single - model(x)).abs().max()), 1e-5)
        restored = make_head('local')
        restored.load_state_dict(decode(encode(model.state_dict())))
        self.assertTrue(all(torch.equal(v, restored.state_dict()[k]) for k, v in model.state_dict().items()))

    def test_weak_roi_unknown_has_zero_positive_gradient(self):
        import torch
        from src.linear_spatial_probe import make_head
        from src.local_spatial_training import weighted_mil_loss
        model = make_head('local')
        x = torch.randn(2, 128, 5, 5, requires_grad=True)
        masks = torch.zeros(2, 5, 5, dtype=torch.bool)
        masks[0, 2, 2] = True
        masks[1] = True
        weighted_mil_loss(model(x), torch.tensor([True, False]), masks, torch.tensor([.5, .5])).backward()
        outside = x.grad[0].clone()
        outside[:, 2, 2] = 0
        self.assertEqual(float(outside.abs().sum()), 0.)
        self.assertGreater(float(x.grad[0, :, 2, 2].abs().sum()), 0.)


if __name__ == '__main__':
    unittest.main()
