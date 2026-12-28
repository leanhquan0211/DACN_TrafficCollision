"""Regression tests for PairEpisodeTracker and PairEpisodeDedupTracker (Phase 6.4)."""
from __future__ import annotations

import unittest

from src.pair_event_decision import PairEpisodeDedupTracker, PairEpisodeTracker


def _trk(tid: int, cx: float, cy: float = 0.5) -> dict:
    return {'track_id': tid, 'observed': True, 'center_norm': [cx, cy]}


class PairEventDecisionTests(unittest.TestCase):
    def test_early_wrong_pair_does_not_suppress_true_pair(self):
        tr = PairEpisodeDedupTracker(high=0.5, low=0.25, confirm_frames=2, time_normalized=True)
        tracks = [_trk(1, 0.2), _trk(2, 0.25), _trk(10, 0.8), _trk(11, 0.85)]
        # Wrong pair [1, 2] on left side fires at frames 0-1
        tr.step_with_tracks(0, 0.00, [{'track_ids': [1, 2], 'score': 0.8}], tracks)
        inc1 = tr.step_with_tracks(1, 0.05, [{'track_ids': [1, 2], 'score': 0.8}], tracks)
        self.assertEqual(len(inc1), 1)
        # True pair [10, 11] on right side fires at frames 2-3 -> spatially separate -> NOT suppressed!
        tr.step_with_tracks(2, 0.10, [{'track_ids': [1, 2], 'score': 0.8}, {'track_ids': [10, 11], 'score': 0.9}], tracks)
        inc2 = tr.step_with_tracks(3, 0.15, [{'track_ids': [1, 2], 'score': 0.8}, {'track_ids': [10, 11], 'score': 0.9}], tracks)
        self.assertEqual(len(inc2), 1)
        self.assertEqual(inc2[0]['track_ids'], [10, 11])
        self.assertEqual(len(tr.incidents), 2)

    def test_same_incident_multiple_pairs_or_id_switch_deduplicated(self):
        tr = PairEpisodeDedupTracker(high=0.5, low=0.25, confirm_frames=2, dedup_window_s=1.5, max_center_dist_norm=0.22)
        tracks = [_trk(1, 0.50, 0.50), _trk(2, 0.52, 0.50), _trk(3, 0.51, 0.51)]
        tr.step_with_tracks(0, 0.00, [{'track_ids': [1, 2], 'score': 0.85}], tracks)
        inc1 = tr.step_with_tracks(1, 0.05, [{'track_ids': [1, 2], 'score': 0.85}], tracks)
        self.assertEqual(len(inc1), 1)
        # Secondary pair [1, 3] at same spatial location 0.2s later -> associated into incident 1
        tr.step_with_tracks(4, 0.20, [{'track_ids': [1, 3], 'score': 0.80}], tracks)
        inc2 = tr.step_with_tracks(5, 0.25, [{'track_ids': [1, 3], 'score': 0.80}], tracks)
        self.assertEqual(len(inc2), 0)
        self.assertEqual(len(tr.incidents), 1)
        self.assertEqual(len(tr.suppressed_duplicates), 1)

    def test_independent_incident_after_dedup_window_emits_new_incident(self):
        tr = PairEpisodeDedupTracker(high=0.5, low=0.25, confirm_frames=2, rearm_low_s=0.10, dedup_window_s=1.0)
        tracks = [_trk(1, 0.50), _trk(2, 0.52)]
        tr.step_with_tracks(0, 0.00, [{'track_ids': [1, 2], 'score': 0.8}], tracks)
        tr.step_with_tracks(1, 0.05, [{'track_ids': [1, 2], 'score': 0.8}], tracks)
        # Drop low to rearm
        tr.step_with_tracks(2, 0.10, [{'track_ids': [1, 2], 'score': 0.1}], tracks)
        tr.step_with_tracks(3, 0.25, [{'track_ids': [1, 2], 'score': 0.1}], tracks)
        # New incident 1.5s later (> dedup_window_s=1.0s)
        tr.step_with_tracks(30, 1.50, [{'track_ids': [1, 2], 'score': 0.85}], tracks)
        inc2 = tr.step_with_tracks(31, 1.55, [{'track_ids': [1, 2], 'score': 0.85}], tracks)
        self.assertEqual(len(inc2), 1)
        self.assertEqual(len(tr.incidents), 2)


if __name__ == '__main__':
    unittest.main()
