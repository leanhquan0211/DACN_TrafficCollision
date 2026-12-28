import unittest
from scripts.maintenance.audit_scene_point_supervision import resolve_point


class ScenePointScope(unittest.TestCase):
    def test_public_point_requires_no_pseudo_pair_identity(self):
        result=resolve_point(41,'A',[])
        self.assertEqual(result['point_frame'],41)
        self.assertEqual(result['provenance'],'public_author_impact_point')

    def test_unbound_different_user_point_is_not_silently_discarded(self):
        result=resolve_point(41,'A',[dict(actual_impact_frame=28,video_sha256='')])
        self.assertIsNone(result['point_frame'])
        self.assertEqual(result['status'],'different_review_point_without_media_binding')

    def test_media_bound_user_correction_has_explicit_priority(self):
        result=resolve_point(160,'A',[dict(actual_impact_frame=146,video_sha256='A')])
        self.assertEqual(result['point_frame'],146)
        self.assertEqual(result['provenance'],'user_verified_point_bound_to_media_sha')

    def test_conflicting_or_stale_reviews_never_become_one_arbitrary_point(self):
        for rows,status in [([dict(actual_impact_frame=79,video_sha256=''),dict(actual_impact_frame=78,video_sha256='')],'multiple_review_points_require_adjudication'),
                            ([dict(actual_impact_frame=41,video_sha256='B')],'review_media_hash_conflict')]:
            with self.subTest(status=status):
                result=resolve_point(41,'A',rows);self.assertIsNone(result['point_frame']);self.assertEqual(result['status'],status)


if __name__=='__main__':unittest.main()
