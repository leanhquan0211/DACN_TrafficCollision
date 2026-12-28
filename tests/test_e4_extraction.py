import json
from pathlib import Path
import unittest
from src.motion_features import MotionFeatures
from src.e4_observability import ObservableMotionFeatures
from scripts.kaggle_e4_extract_worker import validate_manifest

ROOT=Path(__file__).resolve().parents[1]


class E4ExtractionTests(unittest.TestCase):
    def test_telemetry_preserves_original_decisions(self):
        cfg=json.loads((ROOT/'configs/b2_motion_v2.json').read_text())
        old=MotionFeatures(cfg);new=ObservableMotionFeatures(cfg)
        found=set()
        for frame in range(9):
            obs=[dict(track_id=i,class_name='car',confidence=.9,bbox_norm=[x,.2,x+.1,.3])
                 for i,x in [(1,.2),(2,.26-frame*.003),(3,.8)]]
            expected=old.step(frame,obs);actual=new.step(frame,obs)
            found.update(x['reason'] for x in actual.pop('pair_rejections'))
            actual.pop('pair_rejection_schema')
            self.assertEqual(actual,expected)
        self.assertIn('track_age',found);self.assertIn('distance',found)

    def test_incomplete_v036_positive_manifest_is_rejected_before_gpu(self):
        with self.assertRaises(ValueError):
            validate_manifest(dict(videos=[dict(video_id='video',mode='positive')]))

    def test_duplicate_and_unsafe_ids_rejected(self):
        for items in [[dict(video_id='../x',mode='negative')],
                      [dict(video_id='x',mode='negative')]*2]:
            with self.assertRaises(ValueError):validate_manifest(dict(videos=items))

    def test_bounded_evidence_retains_full_rejection_counts(self):
        cfg=json.loads((ROOT/'configs/b2_motion_v2.json').read_text());cfg['rejection_detail_limit']=1
        motion=ObservableMotionFeatures(cfg)
        obs=[dict(track_id=i,class_name='car',confidence=.9,bbox_norm=[i*.2,.1,i*.2+.1,.2]) for i in range(4)]
        row=motion.step(0,obs)
        self.assertEqual(sum(row['pair_rejection_counts'].values()),6)
        self.assertEqual(len(row['pair_rejections']),1)
        self.assertEqual(row['pair_rejections_truncated'],5)


if __name__=='__main__':unittest.main()
