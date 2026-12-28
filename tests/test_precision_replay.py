"""Kiểm đúng danh tính cặp, trục thời gian và điều kiện chọn Precision-first."""
import unittest

from scripts.evaluate_precision import select
from src.motion_features import MotionFeatures
from src.precision_replay import match_region, spatial_trial


class PrecisionTests(unittest.TestCase):
    @staticmethod
    def track(ident, box, age=8):
        return dict(track_id=ident, track_age=age, bbox_norm=box, confidence=.8, class_name='car')

    def test_right_pair_does_not_confirm_left_b0_and_fallback_retains_b1(self):
        tracks = [self.track(1,[.65,.1,.75,.3]), self.track(2,[.72,.12,.82,.3])]
        pair = dict(track_ids=[1,2],score=.75)
        rows = [dict(frame_index=0,timestamp_s=0.,B0={'boxes':[dict(bbox_xyxy=[5,5,35,40],confidence=.8)]},
                     b2_details={'tracks':tracks})]
        edge = [dict(frame_index=0,last_signal_frame=0,timestamp_s=0.)]
        recipes, evidence = spatial_trial(rows,[True],[dict(active_pairs=[pair],emitted=[pair])],
                                          rows,(100,100),.27,.25,25,edge)
        self.assertEqual(evidence[0]['status'],'tracking_insufficient')
        self.assertEqual([flags for flags,_ in recipes],[[True],[True]])
        self.assertNotIn('track_ids',evidence[0])

    def test_geometric_match_requires_both_tracks_and_continuous_history(self):
        region = dict(frame=4,bbox_norm=[0.,0.,.4,.4])
        tracks = [self.track(1,[.12,.1,.22,.3]), self.track(2,[.22,.12,.32,.3])]
        pair = dict(track_ids=[1,2],score=.75)
        self.assertEqual(match_region([region],tracks,[pair],6)['track_ids'],[1,2])
        self.assertEqual(match_region([region],tracks,[],6)['status'],'unconfirmed_local_tracks')
        tracks[1]['track_age'] = 2
        self.assertEqual(match_region([region],tracks,[pair],6)['status'],'tracking_insufficient')

    def test_spatial_history_is_causal_and_expiry_is_on_pts(self):
        tracks = [self.track(1,[.12,.1,.22,.3]), self.track(2,[.22,.12,.32,.3])]
        pair = dict(track_ids=[1,2],score=.75)
        rows = [dict(frame_index=i,timestamp_s=t,B0={'boxes':([dict(bbox_xyxy=[0,0,40,40],confidence=.8)] if i==1 else [])},
                     b2_details={'tracks':tracks}) for i,t in enumerate((0.,.04,.15,.35))]
        trace = [dict(active_pairs=[pair],emitted=[]) for _ in rows]
        _, evidence = spatial_trial(rows,[True]*4,trace,rows,(100,100),.27,.25,25,
                                    [dict(frame_index=0,last_signal_frame=3,timestamp_s=0.)])
        self.assertEqual([d['status'] for d in evidence], ['region_missing','confirmed','confirmed','region_missing'])

    def test_selection_rejects_lower_recall_and_negative_source_regression(self):
        def metric(tp, fp, p):
            return dict(tp=tp,false_alerts=fp,precision=p,recall=tp/78,mean_delay_seconds=.1)
        all_ = {'old':metric(6,10,.375),'silent':metric(1,0,1),'shift':metric(6,8,.43),'win':metric(6,8,.43)}
        sources = {'TAD':{'old':metric(0,10,0),'silent':metric(0,0,0),'shift':metric(0,7,0),
                          'win':metric(0,8,0)},
                   'DETRAC':{'old':metric(0,0,0),'silent':metric(0,0,0),'shift':metric(0,1,0),
                             'win':metric(0,0,0)}}
        self.assertEqual(select(all_,sources,all_,'old'),'win')

    def test_pts_scales_velocity_and_preserves_nominal_equivalence(self):
        cfg = dict(reference_fps=25,roi_normalized_xyxy=[0,0,1,1],min_track_age=2,
                   max_tracks_for_pairs=100,max_candidates=32,max_normalized_distance=.12,
                   min_approach_per_frame=.001,min_speed_change_per_frame=.002,
                   min_direction_change_radians=.35)
        pts, frames = MotionFeatures(cfg), MotionFeatures(cfg)
        for i,t in enumerate((0,.04,.12)):
            track = self.track(1,[.1+t,.1,.2+t,.2])
            a = frames.step(i,[track])['tracks'][0]
            b = pts.step(i,[track],t)['tracks'][0]
        self.assertAlmostEqual(a['vx_per_frame'],.08)
        self.assertAlmostEqual(b['vx_per_frame'],.04)
        self.assertAlmostEqual(b['speed_change_per_frame'],0)
