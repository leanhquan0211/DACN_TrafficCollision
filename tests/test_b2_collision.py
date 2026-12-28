"""Kiểm tra B2 độc lập với detector và dữ liệu nhãn."""
import json
from pathlib import Path
import unittest

from src.b2_collision import CollisionVerifier, candidate_pairs


def tracks(a, b, ids=(1, 2), y=.2):
    return [dict(track_id=ident, confidence=.8, track_age=1,
                 bbox_norm=[x-.05, y, x+.05, y+.1]) for x, ident in zip((a,b), ids)]


class CollisionTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((Path(__file__).resolve().parents[1]/'configs/b2_collision_pts_v1.json')
                                 .read_text(encoding='utf-8'))

    def test_candidate_needs_near_observed_boxes_but_not_age(self):
        nearby = tracks(.40,.535)
        self.assertEqual(len(list(candidate_pairs(nearby, 1., self.config))), 1)
        nearby[1]['observed'] = False
        self.assertEqual(list(candidate_pairs(nearby, 1., self.config)), [])
        self.assertEqual(list(candidate_pairs(tracks(.2,.8), 1., self.config)), [])

    def test_irregular_pts_and_two_independent_pairs(self):
        verifier = CollisionVerifier(self.config, 1.)
        for frame, (t, a, b) in enumerate(((0,.40,.535),(.10,.437,.51),(.23,.40,.54))):
            candidates, emitted = verifier.step(frame,t,tracks(a,b)+tracks(a,b,(3,4),.7))
        self.assertEqual([e['track_ids'] for e in emitted], [[1,2],[3,4]])
        self.assertEqual([e['timestamp_s'] for e in emitted], [.23,.23])
        self.assertEqual(candidates[0]['features']['support_times'], [0,.10,.23])
        self.assertEqual(emitted[0]['score_kind'], 'motion_evidence_index')
        with self.assertRaisesRegex(ValueError, 'PTS'):
            verifier.step(3,.22,[])

    def test_missing_observation_does_not_create_fake_velocity(self):
        verifier = CollisionVerifier(self.config, 1.)
        verifier.step(0,.0,tracks(.40,.535))
        verifier.step(1,.1,tracks(.437,.51))
        verifier.step(2,.22,[])
        candidates, emitted = verifier.step(3,.42,tracks(.40,.54))
        self.assertEqual(candidates[0]['observation_count'], 1)
        self.assertEqual(candidates[0]['reason'], 'short_history')
        self.assertEqual(emitted, [])

    def test_common_translation_and_stopped_overlap_not_enough(self):
        verifier = CollisionVerifier(self.config, 1.)
        for frame, offset in enumerate((.0,.04,.075,.075)):
            candidates, emitted = verifier.step(frame,frame*.1,tracks(.4+offset,.47+offset))
            self.assertEqual(emitted, [])
        self.assertEqual(candidates[0]['reason'],'no_prior_closing')

    def test_hold_is_causal_and_does_not_duplicate_open_pair(self):
        config = self.config | {'confirmation_hold_seconds': .08}
        verifier = CollisionVerifier(config, 1.)
        # Hai dao động gần nhau hỗ trợ tín hiệu liên tiếp, nhưng cạnh đầu vẫn cần đợi đủ thời gian.
        from unittest.mock import patch
        stats = {'closing_rate': .8, 'relative_velocity_change': 1.}
        with patch('src.b2_collision.evaluate_history', return_value=('accepted_motion_conflict', stats)):
            for index,t in enumerate((0,.04,.08,.12,.35)):
                rows,events = verifier.step(index,t,tracks(.4,.49))
                self.assertEqual(bool(events), t==.08)
                if t<.08:
                    self.assertEqual(rows[0]['reason'],'confirmation_pending')
        self.assertEqual(verifier.events[0]['frame_index'],2)
        self.assertEqual(verifier.events[0]['last_signal_frame'],4)

    def test_duplicate_like_boxes_filtered_only_at_verifier(self):
        verifier = CollisionVerifier(self.config | {'duplicate_track_iou': .6}, 1.)
        for index, (a,b) in enumerate(((.40,.416),(.40,.409),(.40,.418))):
            rows, emitted = verifier.step(index,index*.1,tracks(a,b))
        self.assertEqual(rows[0]['track_ids'],[1,2])
        self.assertEqual(rows[0]['reason'],'duplicate_like_track_boxes')
        self.assertEqual(emitted, [])


if __name__ == '__main__':
    unittest.main()
