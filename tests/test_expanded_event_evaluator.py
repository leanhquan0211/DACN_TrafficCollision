"""Kiểm quy tắc chấm PTS độc lập với FPS danh nghĩa và trạng thái trước onset."""
import unittest

from src.expanded_event_evaluator import aggregate, score_episode_window
from src.development_reconfirmation import renew_scene_edges
from scripts.score_expanded_development import scene_edges, signals


class ExpandedEvaluatorTests(unittest.TestCase):
    policy = dict(impact_detection_post_s=.5, early_window_s=.5, interval_post_grace_s=0)
    pts = [0, .1, .21, .5, .62, 1, 1.11, 1.12, 1.13]

    def score(self, started, flags=(), **fields):
        spec = dict(label='point', onset=4, event_id='impact')
        spec.update(fields)
        events = [dict(frame_index=first, last_signal_frame=last) for first, last in started]
        return score_episode_window(spec, self.pts, [i in flags for i in range(len(self.pts))],
                                    events, self.policy)

    def test_early_requires_signal_at_impact_and_cannot_match_detection(self):
        result = self.score([(2, 4)], (2, 4))
        self.assertEqual(result['alerts'][0]['classification'], 'early')
        self.assertEqual(len(result['missed']), 1)
        self.assertFalse(result['matches'])
        self.assertEqual(self.score([(2, 5)], (2, 5))['alerts'][0]['classification'], 'unknown')
        self.assertEqual(self.score([(1, 4)], (1, 4))['alerts'][0]['classification'], 'preexisting')

    def test_detection_boundary_and_duplicate(self):
        result = self.score([(4, 4), (7, 7), (8, 8)])
        self.assertEqual([r['classification'] for r in result['alerts']], ['tp', 'duplicate', 'unknown'])
        endpoint = self.score([(7, 7)])['matches'][0]
        self.assertAlmostEqual(endpoint['delay_seconds'], .5)
        self.assertEqual(endpoint['delay_frames'], 3)

    def test_interval_frames_are_inclusive(self):
        result = self.score([(6, 6)], label='interval', end=6)
        self.assertEqual(result['matches'][0]['alert_frame'], 6)
        self.assertTrue(self.score([(7, 7)], label='interval', end=6)['missed'])

    def test_holdout_and_truncated_are_excluded_independent_of_prediction(self):
        for fields, reason in [({'onset': 5}, 'truncated_detection_window'),
                               ({'role': 'development_consumed'}, 'historical_author_test')]:
            result = self.score([(5, 5)], **fields)
            self.assertTrue(result['censored'])
            self.assertFalse(result['missed'])
            self.assertEqual(result['censored'][0]['reason'], reason)

    def test_far_uses_negative_duration_and_precision_includes_duplicates(self):
        negative = dict(label='negative', duration_seconds=120, methods={'B1':self.score([(2, 2)], label='negative')})
        positive = dict(label='point', duration_seconds=5, methods={'B1':self.score([(4, 4), (7, 7)])})
        result = aggregate([negative, positive], 'B1')
        self.assertEqual(result['fp'], 2)
        self.assertEqual(result['false_alerts_per_hour'], 30)
        self.assertAlmostEqual(result['precision'], 1/3)
        self.assertEqual(result['recall'], 1)

    def test_fusion_aligns_same_frame_and_fsm_keeps_first_edge(self):
        rows = [dict(frame_index=i, timestamp_s=i*.1, B0={'active': False},
                     B1=dict(kofn_on=b1, ema_on=False), B2={'active': b2},
                     b2_details=dict(tracks=[], candidates=[]))
                for i, (b1, b2) in enumerate([(False, True), (True, False), (False, False), (True, True)])]
        report = {'b2_fsm': dict(high=.75, low=.3, confirm_frames=2, cooldown_frames=30)}
        method, _ = signals(rows, report, self.policy)
        self.assertEqual(method['Fusion AND'], [False, False, False, True])
        self.assertEqual([e['frame_index'] for e in scene_edges(rows, method['Fusion OR'], 2)], [0])

    def test_renewal_keeps_real_edges_and_skips_early_or_inactive_candidates(self):
        rows = [dict(frame_index=i, timestamp_s=i*.1) for i in range(10)]
        active = [True, False, True, False, True, True, False, False, True, True]
        initial = scene_edges(rows, active, 3)
        self.assertEqual([e['frame_index'] for e in initial], [0])
        result = renew_scene_edges(rows, active, initial, [0, 1, 2, 4, 4, 5, 6, 8], 3)
        self.assertEqual([(r['frame_index'],r['last_signal_frame']) for r in result], [(0,2), (4,5), (8,9)])
        self.assertEqual([r['renewed'] for r in result], [False, True, True])

    def test_renewal_does_not_drop_original_scene_edge(self):
        rows = [dict(frame_index=i, timestamp_s=i*.1) for i in range(7)]
        active = [True, True, True, False, False, True, False]
        initial = scene_edges(rows, active, 2)
        result = renew_scene_edges(rows, active, initial, [2], 2)
        self.assertEqual([r['frame_index'] for r in result], [0, 2, 5])
        self.assertFalse(result[-1]['renewed'])
