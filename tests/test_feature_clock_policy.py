import unittest
from src.feature_clock_policy import frozen_feature_time


class FeatureClockTests(unittest.TestCase):
    def test_pair_stream_matches_frozen_cache_on_nonterminating_pts(self):
        import torch
        from src.local_spatial_training import pair_map
        from src.spatial_scene_probe import CausalMapState
        previous = torch.tensor([[[.1234, .5678]]])
        current = previous + torch.tensor([[[.0471, .1133]]])
        native_previous, native_current = 3.75, 47 / 12
        state = CausalMapState()
        state.step(previous, frozen_feature_time(native_previous))
        actual, _ = state.step(current, frozen_feature_time(native_current))
        expected = pair_map(current, previous, 3.916667, 3.75)
        self.assertTrue(torch.equal(actual.to(torch.float16), expected))
        self.assertEqual(native_current, 47 / 12)
        self.assertNotEqual(native_current, frozen_feature_time(native_current))

    def test_native_clock_is_not_modified_and_nonfinite_rejected(self):
        native = [i / 30 for i in range(12)]
        saved = list(native)
        features = [frozen_feature_time(t) for t in native]
        self.assertEqual(native, saved)
        self.assertTrue(all(b > a for a, b in zip(features, features[1:])))
        with self.assertRaises(ValueError):
            frozen_feature_time(float('nan'))


if __name__ == '__main__':
    unittest.main()
