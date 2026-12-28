"""Kiểm các vùng song song, gom trùng và sự tương thích với evaluator cũ."""
import unittest

from src.expanded_event_evaluator import score_episode_window
from src.region_events import RegionEvents

CONFIG = dict(confirm_hits=3,confirm_window=5,minimum_iou=.30,
              maximum_center_distance_in_box_diagonals=.55,minimum_area_ratio=.35,
              center_only_max_gap_s=.25,duplicate_iou=.60)
LEFT = dict(bbox_xyxy=[0,0,30,30],confidence=.8)
RIGHT = dict(bbox_xyxy=[150,20,180,50],confidence=.9)


class RegionTests(unittest.TestCase):
    def test_second_region_opens_while_first_stays_active(self):
        tracker = RegionEvents(CONFIG,25)
        for i in range(14):
            tracker.step(i,i/25,[LEFT]+([RIGHT] if i>=6 else []))
        edges = tracker.finish()
        self.assertEqual([(r['frame_index'],r['region_id']) for r in edges],[(4,1),(8,2)])
        self.assertEqual([r['last_signal_frame'] for r in edges],[13,13])
        self.assertEqual([r.state for r in tracker.regions],['Active','Active'])

    def test_overlap_in_same_frame_stays_one_region_and_one_edge(self):
        tracker = RegionEvents(CONFIG,25)
        for i in range(7):
            tracker.step(i,i/25,[LEFT,dict(bbox_xyxy=[1,1,31,31],confidence=.65)])
        self.assertEqual(len(tracker.finish()),1)
        self.assertEqual(len(tracker.regions),1)
        self.assertEqual(len(tracker.suppressed),7)

    def test_resolution_can_reopen_same_location_after_local_silence(self):
        tracker = RegionEvents(CONFIG,10)
        for i in range(25):
            tracker.step(i,i/25,[LEFT] if i<5 or i>=19 else [])
        self.assertEqual([r['frame_index'] for r in tracker.finish()],[4,21])
        self.assertEqual(tracker.regions[0].transitions[-1]['state'],'Resolved')
        self.assertEqual(tracker.regions[0].transitions[-1]['reason'],'local_quiet_timeout')

    def test_early_distinct_edge_does_not_change_legacy_matching(self):
        tracker = RegionEvents(CONFIG,25)
        pts = [i/25 for i in range(28)]
        active = [tracker.step(i,t,[LEFT]+([RIGHT] if 6<=i<=11 else [])) for i,t in enumerate(pts)]
        output = score_episode_window(dict(label='point',onset=8,event_id='review'),pts,active,tracker.finish(),
                                     dict(impact_detection_post_s=.5,early_window_s=.5,interval_post_grace_s=0))
        self.assertEqual([x['classification'] for x in output['alerts']],['early','tp'])
        self.assertEqual(output['matches'][0]['alert_frame'],8)

    def test_confirm_requires_current_detection(self):
        tracker = RegionEvents(CONFIG,25)
        for i in range(5):
            tracker.step(i,i/25,[LEFT] if i<3 else [])
        self.assertEqual(tracker.finish(),[])
        self.assertEqual(tracker.regions[0].state,'Candidate')
