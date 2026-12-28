"""Fixtures for causal, spatially constrained region deduplication."""
import json
from pathlib import Path
import unittest

from src.region_dedup import suppress_region_edges

CONFIG = json.loads((Path(__file__).resolve().parents[1]/'configs/development_region_dedup_v1.json')
                    .read_text(encoding='utf-8'))


def edge(ident,frame,box):
    return dict(region_id=ident,frame_index=frame,timestamp_s=frame*.04,box_norm=box,
                last_signal_frame=frame)


class RegionDedupTest(unittest.TestCase):
    def test_two_simultaneous_spatially_distinct_events_remain(self):
        edges = [edge(1,4,[0,0,.2,.2]),edge(2,4,[.6,.6,.8,.8])]
        selected,trace = suppress_region_edges(edges,[{}]*5,CONFIG,True)
        self.assertEqual(selected,edges)
        self.assertEqual([d['action'] for d in trace],['keep','keep'])

    def test_close_in_time_does_not_connect_two_distinct_events(self):
        edges = [edge(1,4,[0,0,.2,.2]),edge(2,9,[.6,.6,.8,.8])]
        selected,_ = suppress_region_edges(edges,[{}]*10,CONFIG,False)
        self.assertEqual(selected,edges)

    def test_stable_vehicle_links_fragmented_regions(self):
        track = [{7:[i*.025,0,i*.025+.2,.2]} for i in range(15)]
        edges = [edge(1,4,track[4][7]),edge(2,14,track[14][7])]
        spatial,_ = suppress_region_edges(edges,track,CONFIG,False)
        selected,trace = suppress_region_edges(edges,track,CONFIG,True)
        self.assertEqual(spatial,edges)
        self.assertEqual(selected,edges[:1])
        self.assertEqual(trace[1]['reason'],'continuous_vehicle_track')
        self.assertEqual(trace[1]['matched_track'],7)

    def test_missing_observation_prevents_track_link(self):
        track = [{7:[i*.025,0,i*.025+.2,.2]} for i in range(15)]
        edges = [edge(1,4,track[4][7]),edge(2,14,track[14][7])]
        track[10] = {}
        selected,_ = suppress_region_edges(edges,track,CONFIG,True)
        self.assertEqual(selected,edges)

    def test_stationary_repeat_preserves_region_episode_endpoint(self):
        box = [.1,.1,.3,.3]
        edges = [edge(1,4,box),edge(2,70,box)]
        selected,trace = suppress_region_edges(edges,[{}]*71,CONFIG,False)
        self.assertEqual(selected,edges[:1])
        self.assertEqual(selected[0]['last_signal_frame'],4)
        self.assertEqual(trace[1]['reason'],'same_spatial_region')

    def test_distinct_vehicle_ids_protect_overlapping_regions(self):
        box = [.1,.1,.3,.3]
        tracks = [{}, {7:box}, {8:box}]
        edges = [edge(1,1,box),edge(2,2,box)]
        selected,_ = suppress_region_edges(edges,tracks,CONFIG,True)
        self.assertEqual(selected,edges)


if __name__=='__main__':
    unittest.main()
