from pathlib import Path
import unittest
import torch
from src.e4_replay import CandidateGate,replay,score_rows
from scripts.evaluate_e4_factors import adapters
from scripts.build_e4_temporal_release import cache_index,read_cache


def synthetic_rows():
    rows=[]
    for frame in range(100):
        pair=dict(track_ids=[1,2],distance_norm=.05,iou=.1,approach_per_frame=.01)
        score=.95 if 5<=frame<=7 or 50<=frame<=52 else .0
        rows.append(dict(frame_index=frame,timestamp_s=frame/10,B0=dict(max_confidence=.8,active=True),
            B1=dict(kofn_on=True,active=True,ema_score=.8),
            b2_details=dict(tracks=[dict(track_id=i,track_age=frame+1,center_norm=[.2,.2],observed=True) for i in [1,2]],candidates=[pair]),
            model_scores={'model':[dict(track_ids=[1,2],score=score)]}))
    return rows


class E4ReplayTests(unittest.TestCase):
    def test_scene_cooldown_is_finite_not_one_event_cap(self):
        result=replay(synthetic_rows(),'model',high=.6,decision=dict(scene_cooldown_s=1.))
        self.assertEqual(len(result['events']),2)

    def test_candidate_persistence_never_uses_future_frames(self):
        gate=CandidateGate(dict(enabled=True,min_pair_frames=3,min_track_age=2,max_distance=.12,min_approach_s=0))
        rows=synthetic_rows()
        self.assertEqual(gate.step(rows[0]),set());self.assertEqual(gate.step(rows[1]),set())
        self.assertEqual(gate.step(rows[2]),{(1,2)})

    def test_cached_batch_logits_match_frozen_streaming_adapters(self):
        torch.set_num_threads(1)
        rows=read_cache(cache_index()['MVI_20011'])[:55]
        fast=score_rows('MVI_20011',rows,adapters(False),batch_pairs=64)
        reference=adapters(False)
        for tag,adapter in reference.items():
            for row,actual in zip(rows,fast):
                expected=adapter.step_frame('MVI_20011',row['frame_index'],row['timestamp_s'],row['b2_details'])['pair_scores']
                received=actual['model_scores'][tag]
                self.assertEqual([p['track_ids'] for p in expected],[p['track_ids'] for p in received])
                for a,b in zip(expected,received):self.assertLessEqual(abs(a['score']-b['score']),1e-6)


if __name__=='__main__':unittest.main()
