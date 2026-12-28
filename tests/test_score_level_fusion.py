"""Run on Kaggle with the complete inference bundle before actual source smoke."""
import copy
import unittest
from src.score_level_fusion import fusion_bank


class ScoreFusionTests(unittest.TestCase):
    def test_complete_bundle_validation_selector_api(self):
        import inspect
        from scripts.maintenance.kaggle_masked_motion_final import choose
        inspect.signature(choose).bind([], {}, {}, {}, {'records': []}, [.01, .97])

    def inputs(self):
        records = {'v': {'timestamps_s': [0., .125, .25]}}
        spatial = {'v': {'probabilities': [.2, .8, .5]}}
        context = {'context_primary': {'v': {'probabilities': [.8, .1, .5]}}, 'context_secondary': {'v': {'probabilities': [.4, .6, .5]}}}
        return spatial, context, records

    def test_fixed_candidates_and_arithmetic(self):
        spatial, context, records = self.inputs()
        before = copy.deepcopy((spatial, context, records))
        bank, definitions = fusion_bank(spatial, context, records)
        self.assertEqual(len(bank), 12)
        self.assertEqual(sum(x['eligible_primary'] for x in definitions.values()), 11)
        self.assertFalse(definitions['constant_reference']['eligible_secondary'])
        self.assertEqual(bank['spatial_minimum_context_primary']['v']['probabilities'], [.2, .1, .5])
        for actual, expected in zip(bank['spatial_mean25_context_primary']['v']['probabilities'], [.65, .275, .5]):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual((spatial, context, records), before)

    def test_prefix_causality(self):
        spatial, context, records = self.inputs()
        full, _ = fusion_bank(spatial, context, records)
        for length in [1, 2]:
            s = {'v': {'probabilities': spatial['v']['probabilities'][:length]}}
            c = {n: {'v': {'probabilities': v['v']['probabilities'][:length]}} for n, v in context.items()}
            partial, _ = fusion_bank(s, c, {'v': {'timestamps_s': records['v']['timestamps_s'][:length]}})
            for n in full:
                self.assertEqual(partial[n]['v']['probabilities'], full[n]['v']['probabilities'][:length])

    def test_reject_misalignment_and_invalid_probability(self):
        for invalid in [float('nan'), float('inf'), -.001, 1.001]:
            spatial, context, records = self.inputs()
            spatial['v']['probabilities'][0] = invalid
            with self.assertRaises(ValueError):
                fusion_bank(spatial, context, records)
        spatial, context, records = self.inputs()
        context['context_primary']['v']['probabilities'].pop()
        with self.assertRaises(ValueError):
            fusion_bank(spatial, context, records)


if __name__ == '__main__':
    unittest.main()
