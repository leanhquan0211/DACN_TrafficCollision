"""Kaggle-only causal geometry/clock/source invariance tests."""
import copy
import unittest
from src.training_platform_guard import require_kaggle_compute


class TrackBagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):require_kaggle_compute()

    def tracks(self,offset=0.):return [dict(track_id=1,bbox_norm=[.1+offset,.2,.2+offset,.3],confidence=.8,observed=True),dict(track_id=2,bbox_norm=[.35-offset,.2,.45-offset,.3],confidence=.9,observed=True)]

    def test_prefix_and_irrelevant_expert_gt_metadata(self):
        from src.causal_track_bags import CausalTrackBags
        a=CausalTrackBags();b=CausalTrackBags();results=[]
        for i in range(8):
            tracks=self.tracks(i*.005);mutated=copy.deepcopy(tracks)
            for x in mutated:x.update(b0_score=float('nan'),rule_score=-999,point_frame=-1,source='test',track_age=9999)
            ra=a.step(i*4,i*.125,tracks);rb=b.step(i*4,i*.125,mutated);self.assertEqual(ra,rb);results.append(ra)
        prefix=CausalTrackBags();self.assertEqual(results[:4],[prefix.step(i*4,i*.125,self.tracks(i*.005)) for i in range(4)])

    def test_id_order_mirror_and_static_scale_translation_invariance(self):
        from src.causal_track_bags import CausalTrackBags
        controls=[CausalTrackBags() for _ in range(4)]
        for i in range(5):
            original=self.tracks(i*.005);rename=copy.deepcopy(original[::-1]);mirror=copy.deepcopy(original);affine=copy.deepcopy(original)
            for t in rename:t['track_id']+=100
            for t in mirror:
                x1,y1,x2,y2=t['bbox_norm'];t['bbox_norm']=[1-x2,y1,1-x1,y2]
            for t in affine:t['bbox_norm']=[.5*v+.1 for v in t['bbox_norm']]
            rows=[c.step(i*4,i*.125,x) for c,x in zip(controls,[original,rename,mirror,affine])];reference=rows[0]['pairs'][0]['features']
            for row in rows[1:]:
                for a,b in zip(reference,row['pairs'][0]['features']):self.assertAlmostEqual(a,b,places=6)

    def test_actual_dt_and_gap_reset(self):
        from src.causal_track_bags import CausalTrackBags,FEATURE_NAMES
        a=CausalTrackBags();b=CausalTrackBags();a.step(0,0.,self.tracks());b.step(0,0.,self.tracks());fast=a.step(3,.125,self.tracks(.01));slow=b.step(3,.25,self.tracks(.01));index=FEATURE_NAMES.index('relative_speed_per_s');self.assertAlmostEqual(fast['pairs'][0]['features'][index],2*slow['pairs'][0]['features'][index]);reset=a.step(100,2.,self.tracks(.02));self.assertEqual(reset['pairs'][0]['features'][FEATURE_NAMES.index('both_velocity_valid')],0.)
        with self.assertRaises(ValueError):a.step(99,2.1,self.tracks())

    def test_empty_singleton_no_interpolation_and_caps_evidence(self):
        from src.causal_track_bags import CausalTrackBags
        a=CausalTrackBags(max_tracks=3,max_pairs=2);self.assertEqual(a.step(0,0.,[])['pairs'],[]);self.assertEqual(a.step(1,.125,self.tracks()[:1])['pairs'],[]);tracks=[dict(track_id=i,bbox_norm=[.05+i*.1,.1,.1+i*.1,.2],confidence=.9,observed=True) for i in range(5)];r=a.step(2,.25,tracks);self.assertEqual(len(r['pairs']),2);self.assertEqual(len(r['pair_rejections']),1);self.assertEqual(len(r['track_rejections']),2)


if __name__=='__main__':unittest.main()
