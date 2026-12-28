import unittest
from src.linear_temporal_calibration import temporal_bank


class LinearTemporalCalibrationTests(unittest.TestCase):
    def inputs(self):
        times = [0., .125, .25, .375, .5]
        p = [.2, .2, .25, .8, .4]
        record = {'timestamps_s': times, 'frame_indices': list(range(5))}
        rows = [dict(frame_index=i, timestamp_s=t, seed_probabilities=[v] * 3, mean_probability=v) for i, (t, v) in enumerate(zip(times, p))]
        return {'v': record}, {'v': rows}

    def test_raw_identity_candidates_and_nonvisual_exclusion(self):
        records, streams = self.inputs()
        bank, definitions, proof = temporal_bank(records, streams)
        self.assertEqual(bank['raw']['v']['probabilities'], [.2, .2, .25, .8, .4])
        self.assertEqual(sum(v['eligible_primary'] for v in definitions.values()), 5)
        self.assertFalse(definitions['constant_reference']['eligible_secondary'])
        self.assertLessEqual(proof['max_probability_roundtrip_delta'], 1e-7)
        self.assertEqual(bank['contrast1.0']['v']['probabilities'][0], 0.)

    def test_full_prefix_causality_and_no_maturation_blindness(self):
        records, streams = self.inputs()
        full, _, _ = temporal_bank(records, streams)
        for length in range(1, 6):
            partial_records = {'v': {k: v[:length] for k, v in records['v'].items()}}
            partial, _, _ = temporal_bank(partial_records, {'v': streams['v'][:length]})
            for name in full:
                self.assertEqual(partial[name]['v']['probabilities'], full[name]['v']['probabilities'][:length])
        self.assertGreater(full['contrast1.0']['v']['probabilities'][2], 0.)

    def test_reject_bad_clock_or_seed_scores(self):
        records, streams = self.inputs()
        streams['v'][1]['timestamp_s'] = .5
        with self.assertRaises(ValueError):
            temporal_bank(records, streams)
        records, streams = self.inputs()
        streams['v'][0]['seed_probabilities'][0] = float('nan')
        with self.assertRaises(ValueError):
            temporal_bank(records, streams)


if __name__ == '__main__':
    unittest.main()
