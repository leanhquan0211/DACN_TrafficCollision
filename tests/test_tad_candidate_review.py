import unittest
from unittest.mock import patch
from types import SimpleNamespace


class ReviewPlanTests(unittest.TestCase):
    def plan(self):return dict(status='CANDIDATES_NOT_REVIEWED_NOT_ADMITTED',excluded_ids=['held'],candidates=[dict(member='TAD-benchmark/train/normal/new.mp4',compressed_bytes=100)])
    def test_source_and_byte_boundaries(self):
        from scripts.maintenance.kaggle_tad_candidate_review import validate_plan
        p=self.plan();self.assertEqual(validate_plan(p),['new'])
        for member in ['TAD-benchmark/test/normal/new.mp4','TAD-benchmark/train/accident/new.mp4','TAD-benchmark/train/normal/held.mp4']:
            p=self.plan();p['candidates'][0]['member']=member
            with self.assertRaises(ValueError):validate_plan(p)
        p=self.plan();p['candidates'][0]['compressed_bytes']=300_000_001
        with self.assertRaises(ValueError):validate_plan(p)

    def test_local_decode_guard(self):
        from scripts.maintenance.kaggle_tad_candidate_review import run
        with patch('src.training_platform_guard.require_kaggle_compute',side_effect=RuntimeError('blocked')):
            with self.assertRaises(RuntimeError):run(SimpleNamespace())


if __name__=='__main__':unittest.main()
