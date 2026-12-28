"""Kiểm thời gian warm-up theo PTS và xác nhận B2 theo cặp."""
import unittest

from scripts.evaluate_development_batch import METHODS, history_branch, profile, summarize
from scripts.audit_development_signals import past_support
from src.analysis_signals import PairReplay


class MotionHistoryTrialTests(unittest.TestCase):
    @staticmethod
    def rows(fps, ages):
        return [dict(timestamp_s=i/fps, b2_details=dict(
            tracks=[dict(track_id=1, track_age=age), dict(track_id=2, track_age=age)],
            candidates=[dict(track_ids=[1, 2], rule_score=.75)]))
                for i, age in enumerate(ages)]

    def test_fsm_starts_confirming_only_after_both_tracks_pass_pts_gate(self):
        config = profile()['b2_fsm']
        for fps, first in ((25, 8), (10, 4)):
            active, blocked = history_branch(self.rows(fps, range(1, 12)), config, .25)
            self.assertFalse(any(active[:first]))
            self.assertTrue(active[first])
            self.assertEqual(blocked, first-1)

    def test_restarted_track_age_does_not_reuse_old_history(self):
        config = profile()['b2_fsm']
        rows = self.rows(25, [*range(1, 11), *range(1, 11)])
        active, _ = history_branch(rows, config, .25)
        self.assertTrue(active[9])
        self.assertFalse(any(active[10:18]))
        self.assertTrue(active[18])

    def test_causal_fusion_only_sees_current_or_recent_b2(self):
        rows = [dict(timestamp_s=t, B1={'kofn_on': True}, B2={'active': b})
                for t, b in [(0, False), (.1, True), (.35, False), (.36, False)]]
        self.assertEqual(past_support(rows, .25), [False, True, True, False])

    def test_fsm_confirmation_is_an_edge_and_state_can_remain_active(self):
        engine = PairReplay(profile()['b2_fsm'])
        outputs = [engine.step(dict(frame_index=i, b2_details={
            'candidates': [dict(track_ids=[1, 2], rule_score=.75)]})) for i in range(3)]
        self.assertEqual([len(events) for events, _ in outputs], [0, 1, 0])
        self.assertEqual(outputs[-1][1]['(1, 2)'], 'cooldown')

    def test_false_alert_rate_uses_the_same_timed_population_for_top_and_bottom(self):
        def clip(video, seconds, fps, alerts):
            return dict(id=video, label='negative', dataset=video, duration_seconds=seconds,
                        verified_fps=fps, methods={name: dict(metrics=dict(fp=alerts), alerts=[])
                                                   for name in METHODS})
        result = summarize({'timed': clip('timed', 60, 25, 1),
                            'untimed': clip('untimed', 180, None, 2)}, {}, {})
        score = result['methods']['B2']
        self.assertEqual(score['false_alerts'], 3)
        self.assertEqual(score['timed_false_alerts'], 1)
        self.assertEqual(score['labeled_negative_seconds'], 60)
        self.assertEqual(score['false_alerts_per_hour'], 60)
