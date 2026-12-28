import unittest
from unittest.mock import patch
from types import SimpleNamespace


class SparseReviewTests(unittest.TestCase):
    def fixture(self):
        c=dict(video_id='a',role='training',source=['ACCIDENT','a'],declared_media_sha256='sha',proposed_start_s=0.,proposed_end_s=4.,point_timestamp_s=6.)
        return dict(status='CANDIDATE_OBSERVATIONS_NOT_LABELS_NOT_ADMITTED',candidates=[c]),[dict(c)],[]

    def test_role_and_future_point_do_not_admit_labels(self):
        from scripts.maintenance.kaggle_sparse_background_review import validate_candidates
        p,d,h=self.fixture();self.assertIn('a',validate_candidates(p,d,h))
        with self.assertRaises(ValueError):validate_candidates(p,d,[dict(source=['ACCIDENT','a'])])
        p,d,h=self.fixture();p['candidates'][0]['proposed_end_s']=5.
        with self.assertRaises(ValueError):validate_candidates(p,d,h)
        p,d,h=self.fixture();p['candidates'][0]['role']='validation'
        with self.assertRaises(ValueError):validate_candidates(p,d,h)

    def test_local_decoder_guard(self):
        from scripts.maintenance.kaggle_sparse_background_review import run
        with patch('src.training_platform_guard.require_kaggle_compute',side_effect=RuntimeError('blocked')):
            with self.assertRaises(RuntimeError):run(SimpleNamespace())


if __name__=='__main__':unittest.main()
