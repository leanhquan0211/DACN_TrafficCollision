import csv
import json
from pathlib import Path
import unittest

from src.e4_governance import audit_splits, exposure_index, require_independent, source_key

ROOT=Path(__file__).resolve().parents[1]


class E4GovernanceTests(unittest.TestCase):
    def test_alternate_cuts_cannot_cross_protected_sources(self):
        report=audit_splits({'training':[dict(dataset='ACCIDENT',video_id='6oymx7wBmjw_01')]},
                            [dict(dataset='ACCIDENT',video_id='6oymx7wBmjw_02')],{})
        self.assertEqual(len(report['protected_overlaps']),1)
        with self.assertRaises(ValueError): require_independent(report)

    def test_historical_group_prefix_does_not_hide_exposure(self):
        idx=exposure_index([], [dict(source_dataset='ACCIDENT v9',video_id='source_1_00',
                                    group_id='provisional_by_source_video:source',split='train')])
        report=audit_splits({'validation':[dict(dataset='ACCIDENT',video_id='source_2_00')]},[],idx)
        self.assertEqual(len(report['validation_seen_in_e3_train']),1)

    def test_hashed_b0_image_names_do_not_hide_csv_exposure(self):
        idx=exposure_index([dict(source_dataset='ACCIDENT',source_sequence='abc_00',split='train')],[])
        report=audit_splits({'new_independent_test':[dict(dataset='ACCIDENT',video_id='abc_01')]},[],idx)
        self.assertEqual(report['test_historical_exposure'][0]['exposures'],['B0:train'])

    def test_real_v036_test_is_rejected_not_silently_certified(self):
        man=ROOT/'outputs/research_planning/v036_parity_and_e4_preparation/manifests'
        d=json.loads((man/'e4_new_independent_test.json').read_text())
        with (ROOT/'data/registries/b0_normal_expanded_v1_split.csv').open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        idx=exposure_index(rows,[])
        report=audit_splits({'new_independent_test':d['positives_accident']},[],idx)
        self.assertEqual(len(report['test_historical_exposure']),217)
        with self.assertRaises(ValueError):require_independent(report)

    def test_clean_source_protocol_can_pass(self):
        report=audit_splits({'training':[dict(dataset='ACCIDENT',video_id='a_00')],
                             'new_independent_test':[dict(dataset='ACCIDENT',video_id='b_00')]},[],{})
        require_independent(report)

    def test_active_scope_excludes_uncertified_ua_development_cameras(self):
        from src.e4_active_scope import PLAN,TEMPORAL_RELEASE
        for role in ['training','validation']:
            values=json.loads((PLAN/(role+'.json')).read_text(encoding='utf-8'))['videos']
            self.assertTrue(values)
            self.assertFalse(any(x['dataset']=='UA-DETRAC' for x in values))
        records=json.loads((TEMPORAL_RELEASE/'temporal_data.json').read_text(encoding='utf-8'))['records']
        self.assertFalse(any(x['source_dataset']=='UA-DETRAC' for x in records))

    def test_b0_camera_safe_pool_never_reintroduces_ua_or_test_sources(self):
        from src.e4_active_scope import PLAN,B0_RELEASE
        manifest=json.loads((B0_RELEASE/'images_manifest.json').read_text(encoding='utf-8'))
        self.assertFalse(any(x['dataset']=='UA-DETRAC' for x in manifest['images']))
        forbidden={source_key(x) for x in json.loads((PLAN/'new_test.json').read_text(encoding='utf-8'))['videos']}
        protected=json.loads((ROOT/'outputs/final_evaluation/v033_locked_final_results/locked_manifests/unique_eval_videos_manifest.json').read_text(encoding='utf-8'))['videos']
        forbidden.update(source_key(x) for x in protected)
        self.assertFalse(any(tuple(x['source_key']) in forbidden for x in manifest['images']))
        rows={x['id']:x for x in manifest['images']}
        train={tuple(rows[i]['source_key']) for i in manifest['arms']['control']['train']}
        val={tuple(rows[i]['source_key']) for i in manifest['arms']['control']['val']}
        self.assertFalse(train&val)
        temporal_train={source_key(x) for x in json.loads((PLAN/'training.json').read_text(encoding='utf-8'))['videos']}
        temporal_val={source_key(x) for x in json.loads((PLAN/'validation.json').read_text(encoding='utf-8'))['videos']}
        self.assertFalse(train&temporal_val)
        self.assertFalse(val&temporal_train)

    def test_locked_test_scoring_refuses_legacy_motion_only_cache(self):
        from src.e4_active_scope import PLAN
        from scripts.precompute_e4_locked_cohort_c import verified_shared_ready
        old=json.loads((PLAN/'cache_sources.json').read_text(encoding='utf-8'))
        video='20220518_acci-bg16'
        self.assertIn(video,old)
        self.assertFalse(verified_shared_ready({video:ROOT/old[video]},video,new_test=True))


if __name__=='__main__':unittest.main()
