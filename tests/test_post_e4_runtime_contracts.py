"""Regression checks for confirmed post-E4 contracts, without model fitting."""
import unittest
from collections import deque
from src.pair_event_decision import PairEpisodeTracker
from src.learned_verifier_inference import LearnedVerifierAdapter
from src.pair_temporal_dataset import extract_pair_windows


def fixture_rows(fps):
    rows = []
    for f in range(40):
        tracks = []
        for tid in [1, 2]:
            c = [.25+tid*.05+f*.001+tid*f*f*.00001, .45]
            tracks.append(dict(track_id=tid, center_norm=c,
                bbox_norm=[c[0]-.02,.4,c[0]+.02,.5], observed=True,
                confidence=.9, track_age=f+1, velocity_valid=f>0,
                history_valid=f>1, vx_per_frame=.001, vy_per_frame=0.,
                speed_per_frame=.001, speed_change_per_frame=0., direction_change_radians=0.))
        rows.append(dict(frame_index=f, timestamp_s=f/fps,
                         b2_details=dict(tracks=tracks, candidates=[])))
    return rows


class RuntimeContracts(unittest.TestCase):
    def test_corrected_policy_reaches_the_real_dedup_replay(self):
        from src.e4_replay import replay
        tracks=[dict(track_id=1,center_norm=[.3,.4]),dict(track_id=2,center_norm=[.4,.4])]
        rows=[dict(frame_index=f,timestamp_s=f/60,B0={},B1={},
                   b2_details=dict(tracks=tracks,candidates=[dict(track_ids=[1,2])]),
                   model_scores={'m':[dict(track_ids=[1,2],score=.9)]}) for f in range(4)]
        corrected=replay(rows,'m',decision=dict(require_confirm_elapsed=True,min_confirm_s=.04))
        historical=replay(rows,'m')
        self.assertEqual([e['frame_index'] for e in corrected['events']],[3])
        self.assertEqual([e['frame_index'] for e in historical['events']],[1])

    def test_elapsed_confirmation_does_not_emit_early_at_high_fps(self):
        tracker = PairEpisodeTracker(confirm_frames=2, min_confirm_s=.04,
                                     require_confirm_elapsed=True)
        scores = [dict(track_ids=[1,2], score=.9)]
        self.assertEqual(tracker.step(0,0.,scores), [])
        self.assertEqual(tracker.step(1,1/60,scores), [])
        self.assertEqual(tracker.step(2,2/60,scores), [])
        self.assertEqual(len(tracker.step(3,3/60,scores)), 1)

    def test_elapsed_confirmation_still_requires_frame_count(self):
        tracker = PairEpisodeTracker(confirm_frames=3, min_confirm_s=.04,
                                     require_confirm_elapsed=True)
        scores = [dict(track_ids=[1,2], score=.9)]
        self.assertEqual(tracker.step(0,0.,scores), [])
        self.assertEqual(tracker.step(1,.1,scores), [])
        self.assertEqual(len(tracker.step(2,.2,scores)), 1)

    def test_historical_frame_only_confirmation_is_preserved(self):
        tracker = PairEpisodeTracker(confirm_frames=2, min_confirm_s=1.)
        scores = [dict(track_ids=[1,2], score=.9)]
        tracker.step(0,0.,scores)
        self.assertEqual(len(tracker.step(1,.001,scores)), 1)

    def test_eighteen_context_frames_match_offline_at_variable_fps(self):
        for fps in [4., 25., 30., 60., 120.]:
            with self.subTest(fps=fps):
                rows = fixture_rows(fps)
                offline = extract_pair_windows('fixture',rows,[1,2],{39},8)[0]
                adapter = LearnedVerifierAdapter.__new__(LearnedVerifierAdapter)
                adapter.mode = 'b3_gru_time_aware'; adapter.window_frames = 8
                adapter.frame_ring = deque([dict(frame=r['frame_index'],
                    pts_s=r['timestamp_s'],obs_map={t['track_id']:t for t in r['b2_details']['tracks']},
                    raw_row=r) for r in rows[-18:]],maxlen=18)
                win, ta = adapter._build_causal_window_for_pair('fixture',[1,2])
                self.assertEqual(win['features'],offline['features'])
                self.assertEqual(ta['features'],offline['time_aware_features'])
                self.assertEqual(ta['observation_mask'],offline['time_aware_mask'])


if __name__ == '__main__':
    unittest.main()
