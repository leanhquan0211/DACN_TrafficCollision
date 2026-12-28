"""Section 2: Targeted Consistency Checks (TAD 129->89, ACCIDENT 15->20, 2027 uniqueness, E1 vs E2 345/108, B&C overlap)."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_independent_cohort_and_b0_audit import _load_b0_splits, _yt_root
from src.storage_paths import output_path


def main() -> None:
    b0 = _load_b0_splits()
    meta_acc = list(csv.DictReader((ROOT / 'data_raw/accident/public_selected/metadata-real.csv').open(encoding='utf-8')))
    tad_members = [
        r for r in csv.DictReader((ROOT / 'outputs/audits/tad_public_zip_3/members.csv').open(encoding='utf-8'))
        if r['is_directory'].lower() != 'true' and r['path'].lower().endswith('.mp4')
    ]
    tad_norm = [Path(m['path']).stem for m in tad_members if 'normal' in m['path'].lower()]

    # 1. TAD 129 normal reconciliation
    cat = json.loads((ROOT / 'data/download_catalog.json').read_text(encoding='utf-8'))
    cat_42 = set()
    for col in cat['collections']:
        if col['id'] in ('tad_author_train_normal_expansion_v1', 'tad_author_normal_hard_negative_v1'):
            for m in col['members']:
                cat_42.add(Path(m).stem)
    tad_probe_5 = {c['sequence'] for c in json.loads((ROOT / 'data/registries/b0_tad_normal_test_v1.json').read_text(encoding='utf-8'))['clips']}
    tad_holdout = {c['sequence'] for c in json.loads((ROOT / 'data/registries/b0_normal_expanded_v1_holdout.json').read_text(encoding='utf-8'))['clips']}

    tad_b0_split_seqs = set()
    for prefix in ('b0_normal_expanded_v1', 'b0_s960_hardneg_v1', 'b0_verified_pilot_v1'):
        sp = ROOT / f'data/registries/{prefix}_split.csv'
        if sp.is_file():
            for row in csv.DictReader(sp.open(encoding='utf-8')):
                if row.get('source_dataset') == 'TAD':
                    tad_b0_split_seqs.add(row['source_sequence'])

    v011 = json.loads((output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json').read_text(encoding='utf-8'))
    v011_ids = {v['id'] for v in v011['videos']}
    e3_recs = json.loads((ROOT / 'outputs/data_audits/v026_hardneg_release/temporal_data.json').read_text(encoding='utf-8'))['records']
    e3_vids = {r['video_id'] for r in e3_recs}

    all_tad_exposed = cat_42 | tad_probe_5 | tad_holdout | tad_b0_split_seqs | (v011_ids & set(tad_norm)) | (e3_vids & set(tad_norm))
    true_tad_indep_norm = sorted(set(tad_norm) - all_tad_exposed)

    # 2. Identify the 5 additional ACCIDENT videos (15 -> 20)
    indep_15_p = ROOT / 'outputs/data_audits/v027_independent_final_cohort/independent_positive_50_manifest.json'
    indep_15_ids = {v['video_id'] for v in json.loads(indep_15_p.read_text(encoding='utf-8'))['videos']}
    cohort_c = json.loads((ROOT / 'outputs/data_audits/v028_global_inventory_and_cohorts/cohort_c_fully_independent_manifest.json').read_text(encoding='utf-8'))
    acc_20 = [x for x in cohort_c['positives'] if x['source'] == 'ACCIDENT_local_no_b0']
    acc_20_ids = {x['video_id'] for x in acc_20}
    added_5_ids = sorted(acc_20_ids - indep_15_ids)
    meta_by_vid = {Path(r['path']).stem: r for r in meta_acc}
    added_5_details = [
        {'video_id': vid, 'split_geo_aware': meta_by_vid[vid]['split_geo_aware'], 'type': meta_by_vid[vid]['type'], 'source_root': _yt_root(vid)}
        for vid in added_5_ids
    ]
    roots_20 = [_yt_root(x['video_id']) for x in acc_20]

    # 3. Verify 2,027 ACCIDENT rows uniqueness
    all_vids_2027 = [Path(r['path']).stem for r in meta_acc]
    all_roots_2027 = [_yt_root(v) for v in all_vids_2027]

    # 4. E1 (v023) vs E2 (v024) 345/108 check
    v023_recs = json.loads((ROOT / 'outputs/data_audits/v023_human_verified_release/temporal_data.json').read_text(encoding='utf-8'))['records']
    v024_recs = json.loads((ROOT / 'outputs/data_audits/v024_human_verified_preimpact/temporal_data.json').read_text(encoding='utf-8'))['records']
    e1_counts = {
        'train': sum(1 for r in v023_recs if r['split'] == 'train'),
        'val': sum(1 for r in v023_recs if r['split'] == 'val'),
        'by_prov_train': dict(Counter(r['label_provenance'] for r in v023_recs if r['split'] == 'train')),
        'by_prov_val': dict(Counter(r['label_provenance'] for r in v023_recs if r['split'] == 'val')),
    }
    e2_counts = {
        'train': sum(1 for r in v024_recs if r['split'] == 'train'),
        'val': sum(1 for r in v024_recs if r['split'] == 'val'),
        'by_prov_train': dict(Counter(r['label_provenance'] for r in v024_recs if r['split'] == 'train')),
        'by_prov_val': dict(Counter(r['label_provenance'] for r in v024_recs if r['split'] == 'val')),
    }

    # 5. Cohort B & C intersections
    cohort_b = json.loads((ROOT / 'outputs/data_audits/v028_global_inventory_and_cohorts/cohort_b_extended_eval_manifest.json').read_text(encoding='utf-8'))
    b_pos = {x['video_id'] for x in cohort_b['positives']}
    c_pos = {x['video_id'] for x in cohort_c['positives']}
    b_neg = {x['video_id'] for x in cohort_b['negatives']}
    c_neg = {x['video_id'] for x in cohort_c['negatives']}

    out = {
        'tad_129_normal_reconciliation': {
            'total_tad_normal': len(tad_norm),
            'cat_42_train_normal': len(cat_42),
            'tad_probe_5': len(tad_probe_5),
            'tad_holdout_count': len(tad_holdout),
            'tad_b0_split_seqs': len(tad_b0_split_seqs),
            'union_all_exposed': len(all_tad_exposed),
            'true_independent_normal_remaining': len(true_tad_indep_norm),
            'why_89_happened_earlier': 'Previous script only subtracted tad_b0_train|tad_b0_val|tad_b0_probe_5|tad_b0_holdout|motion_dev (40 clips) and missed 7 clips from cat_42 that were excluded/unassigned in B0 split CSVs (129 - 40 = 89, vs true 129 - 47 = 82). Corrected to 82.',
        },
        'accident_15_to_20_check': {
            'added_5': added_5_details,
            'unique_source_roots_in_20': len(set(roots_20)),
            'all_20_source_disjoint': len(set(roots_20)) == len(acc_20),
        },
        'accident_2027_uniqueness': {
            'total_csv_rows': len(meta_acc),
            'unique_video_ids': len(set(all_vids_2027)),
            'unique_youtube_source_roots': len(set(all_roots_2027)),
            'local_mp4_count': sum(1 for r in meta_acc if (ROOT / 'data_raw/accident/public_selected' / r['path']).is_file()),
        },
        'e1_vs_e2_exact_counts': {'E1_v023': e1_counts, 'E2_v024': e2_counts},
        'cohort_b_c_intersections': {
            'shared_positives_count': len(b_pos & c_pos),
            'shared_positive_ids': sorted(b_pos & c_pos),
            'shared_negatives_count': len(b_neg & c_neg),
            'dedup_rule': 'Shared videos between B and C are downloaded/reviewed/inferred ONCE and reused across both reports without double-counting unique videos.',
        },
    }
    out_p = ROOT / 'outputs/data_audits/v028_global_inventory_and_cohorts/targeted_consistency_checks.json'
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
