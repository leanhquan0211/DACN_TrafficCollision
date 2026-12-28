"""Phase 7: Complete Data Governance report (B0 provenance + 301 author-train allocation)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.inventory_accident_real import build_inventory


def main() -> None:
    inv_summary, eligible = build_inventory(ROOT)
    author_train = [x for x in eligible if x['split_geo_aware'] == 'train']
    author_test = [x for x in eligible if x['split_geo_aware'] == 'test']

    v015_dir = ROOT / 'outputs/data_audits/v015_kaggle_manifests'
    pre = json.loads((v015_dir / 'preflight_manifest.json').read_text(encoding='utf-8'))['videos']
    res = json.loads((v015_dir / 'reserved_project_eval_manifest.json').read_text(encoding='utf-8'))['videos']
    b1 = json.loads((v015_dir / 'positive_batch_001_manifest.json').read_text(encoding='utf-8'))['videos']
    b2 = json.loads((v015_dir / 'positive_batch_002_manifest.json').read_text(encoding='utf-8'))['videos']

    pre_ids = {v['video_id'] for v in pre if v['type'] != 'parity_v011_reference'}
    res_ids = {v['video_id'] for v in res}
    b1_ids = {v['video_id'] for v in b1}
    b2_ids = {v['video_id'] for v in b2}
    unselected = [x for x in author_train if x['video_id'] not in (pre_ids | res_ids | b1_ids | b2_ids)]

    res_sources = {v['source_video_id'] for v in res}
    train_sources = {v['source_video_id'] for v in b1 + b2}
    overlap_sources = sorted(res_sources & train_sources)

    b0_op = json.loads((ROOT / 'configs/b0_s960_v1_operating_point_v1.json').read_text(encoding='utf-8'))

    v021_data = ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready/temporal_data.json'
    v021_stats = {}
    if v021_data.is_file():
        td = json.loads(v021_data.read_text(encoding='utf-8'))
        recs = td['records']
        tr_recs = [r for r in recs if r['split'] == 'train']
        va_recs = [r for r in recs if r['split'] == 'val']
        v021_stats = {
            'release_version': 'v021_pair_temporal_pilot_ready',
            'total_windows': len(recs),
            'train_windows': {
                'total': len(tr_recs),
                'positive_gold': sum(1 for r in tr_recs if r['label'] == 1 and r['label_provenance'] != 'pseudo_label'),
                'positive_pseudo': sum(1 for r in tr_recs if r['label'] == 1 and r['label_provenance'] == 'pseudo_label'),
                'negative_verified_or_sampled': sum(1 for r in tr_recs if r['label'] == 0 and r['label_provenance'] != 'weak_same_source_negative'),
                'negative_weak_same_source': sum(1 for r in tr_recs if r['label'] == 0 and r['label_provenance'] == 'weak_same_source_negative'),
                'groups': len({r['group_id'] for r in tr_recs}),
            },
            'val_windows': {
                'total': len(va_recs),
                'positive_gold': sum(1 for r in va_recs if r['label'] == 1 and r['label_provenance'] != 'pseudo_label'),
                'positive_pseudo': sum(1 for r in va_recs if r['label'] == 1 and r['label_provenance'] == 'pseudo_label'),
                'negative_verified_or_sampled': sum(1 for r in va_recs if r['label'] == 0 and r['label_provenance'] != 'weak_same_source_negative'),
                'negative_weak_same_source': sum(1 for r in va_recs if r['label'] == 0 and r['label_provenance'] == 'weak_same_source_negative'),
                'groups': len({r['group_id'] for r in va_recs}),
            },
            'train_val_group_overlap': len({r['group_id'] for r in tr_recs} & {r['group_id'] for r in va_recs}),
        }

    report = {
        'b0_provenance': {
            'frozen_operating_point': b0_op.get('checkpoint'),
            'kaggle_v11_v12_note': '2,681 train images / 307 val images; B0 frozen and not fine-tuned.',
        },
        'v011_development': {
            'accident_videos': 77,
            'author_geo_aware_train': 77,
            'author_geo_aware_test': 0,
        },
        'author_train_301_allocation': {
            'total_eligible_unprocessed': len(author_train),
            'preflight_new': len(pre_ids),
            'reserved_project_eval': len(res_ids),
            'positive_batch_001': len(b1_ids),
            'positive_batch_002': len(b2_ids),
            'unselected_same_source_segments': len(unselected),
        },
        'five_tier_evaluation_governance': {
            '1_training_pool': 'Grouped train split of v021 (gold + pseudo-label positives, UA-DETRAC/TAD negatives, and strict same-source negatives).',
            '2_development_validation_pool': 'Grouped val split of v021 (disjoint source groups; contains both gold/verified subset and pseudo-label subset reported separately).',
            '3_pseudo_label_review_set': '64-item centralized stratified blind review queue across local v011, Kaggle Batch 1/2, near-onset +/-2 cases, and hard/same-source negatives.',
            '4_gold_development_evaluation': 'Manually verified positive events (7 gold events + newly verified items from centralized review) + verified normal clips.',
            '5_locked_final_evaluation': '50 source-disjoint reserved_project_eval ACCIDENT sources + 959 untouched author-test geo-aware clips + 5 reserved TAD/test/normal clips + 31 isolated cohort v009 clips.',
        },
        'v021_dataset_breakdown': v021_stats,
        'source_disjoint_check': {
            'reserved_sources': len(res_sources),
            'batch1_and_2_sources': len(train_sources),
            'overlap_count': len(overlap_sources),
            'note': 'Source-disjoint provisional evaluation; camera-disjoint requires visual site verification.',
        },
        'author_test_959_preserved': len(author_test),
        'tad_test_normal_5_preserved': 5,
        'isolated_cohort_v009': '31 ACCIDENT MP4s excluded and untouched.',
    }
    out = v015_dir / 'data_governance_full.json'
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    if v021_data.is_file():
        (v021_data.parent / 'data_governance_full.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
