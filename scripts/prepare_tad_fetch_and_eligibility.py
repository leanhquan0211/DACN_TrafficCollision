"""Prepare TAD Cohort B/C HTTP-Range Fetch Plan, 3-Protocol Eligibility, and 54-Video Shuffled Blind GT Queue."""
from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.inspect_public_zip import TAD_URL


def main() -> None:
    out_dir = ROOT / 'outputs/data_audits/v028_global_inventory_and_cohorts'
    tad_csv = {
        r['path']: r
        for r in csv.DictReader((ROOT / 'outputs/audits/tad_public_zip_3/members.csv').open(encoding='utf-8'))
        if r['is_directory'].lower() != 'true' and r['path'].lower().endswith('.mp4')
    }
    checks = json.loads((out_dir / 'targeted_consistency_checks.json').read_text(encoding='utf-8'))

    # Recompute exact 78 truly independent TAD normal clips
    cat = json.loads((ROOT / 'data/download_catalog.json').read_text(encoding='utf-8'))
    exposed_norm = set()
    for col in cat['collections']:
        if col['id'] in ('tad_author_train_normal_expansion_v1', 'tad_author_normal_hard_negative_v1'):
            for m in col['members']:
                exposed_norm.add(Path(m).stem)
    exposed_norm |= {c['sequence'] for c in json.loads((ROOT / 'data/registries/b0_tad_normal_test_v1.json').read_text(encoding='utf-8'))['clips']}
    exposed_norm |= {c['sequence'] for c in json.loads((ROOT / 'data/registries/b0_normal_expanded_v1_holdout.json').read_text(encoding='utf-8'))['clips']}
    for prefix in ('b0_normal_expanded_v1', 'b0_s960_hardneg_v1', 'b0_verified_pilot_v1'):
        sp = ROOT / f'data/registries/{prefix}_split.csv'
        if sp.is_file():
            for row in csv.DictReader(sp.open(encoding='utf-8')):
                if row.get('source_dataset') == 'TAD':
                    exposed_norm.add(row['source_sequence'])

    indep_norm_items = [
        {'video_id': Path(p).stem, 'source': 'TAD_ZIP', 'zip_member': p, 'exposure_stratum': 'fully_independent'}
        for p in sorted(tad_csv.keys())
        if 'normal' in p.lower() and Path(p).stem not in exposed_norm
    ]

    # Update Cohort C manifest with exact 78 independent normals (instead of 89)
    cohort_c = json.loads((out_dir / 'cohort_c_fully_independent_manifest.json').read_text(encoding='utf-8'))
    cohort_c['negatives'] = indep_norm_items
    cohort_c['negative_count'] = len(indep_norm_items)
    cohort_c['negative_sources'] = {'TAD_untouched_normal': len(indep_norm_items)}
    (out_dir / 'cohort_c_fully_independent_manifest.json').write_text(json.dumps(cohort_c, indent=2, ensure_ascii=False), encoding='utf-8')

    # Update Cohort B negatives to use 60 of those 78 + 5 b0_probe_5 = 65
    cohort_b = json.loads((out_dir / 'cohort_b_extended_eval_manifest.json').read_text(encoding='utf-8'))
    b_probe_5 = [x for x in cohort_b['negatives'] if x['exposure_stratum'] == 'b0_probe_5']
    cohort_b['negatives'] = indep_norm_items[:60] + b_probe_5
    cohort_b['negative_count'] = len(cohort_b['negatives'])
    cohort_b['negative_exposure_breakdown'] = dict(Counter(x['exposure_stratum'] for x in cohort_b['negatives']))
    (out_dir / 'cohort_b_extended_eval_manifest.json').write_text(json.dumps(cohort_b, indent=2, ensure_ascii=False), encoding='utf-8')

    # Build deduplicated TAD fetch plan for all Cohort B & C TAD clips not yet on disk
    needed_members = []
    seen_paths = set()
    for item in cohort_c['positives'] + cohort_c['negatives'] + cohort_b['negatives']:
        zp = item.get('zip_member')
        if not zp or zp in seen_paths:
            continue
        seen_paths.add(zp)
        local_p = ROOT / 'data_raw/tad/public_selected' / zp
        if not local_p.is_file():
            row = tad_csv[zp]
            needed_members.append({
                'path': zp,
                'size_bytes': int(row['size_bytes']),
                'compressed_bytes': int(row['compressed_bytes']),
                'crc32': row['crc32'],
            })

    total_bytes = sum(m['size_bytes'] for m in needed_members)
    fetch_plan = {
        'source_url': TAD_URL,
        'member_count': len(needed_members),
        'total_bytes': total_bytes,
        'total_mib': round(total_bytes / (1024 ** 2), 2),
        'members': needed_members,
    }
    (out_dir / 'tad_cohort_bc_fetch_plan.json').write_text(json.dumps(fetch_plan, indent=2, ensure_ascii=False), encoding='utf-8')

    # Build Unified Blind GT Review Queue (54 videos: 20 ACCIDENT C + 16 TAD test/accident + 9 Cohort B ACCIDENT + 9 sampled TAD normal)
    rng = random.Random(20261126)
    acc_c = [x for x in cohort_c['positives'] if x.get('source') == 'ACCIDENT']
    tad_test_acc = [x for x in cohort_c['positives'] if x.get('split_orig') == 'test/accident']
    acc_b_only = [x for x in cohort_b['positives'] if x['exposure_stratum'] != 'fully_independent']
    rng.shuffle(acc_b_only)
    neg_sample = [x for x in indep_norm_items if (ROOT / 'data_raw/tad/public_selected' / x['zip_member']).is_file()]
    rng.shuffle(neg_sample)

    queue_raw = (
        [{'source_id': x['video_id'], 'hidden_cohort': 'C_ACCIDENT', 'mp4_rel_path': f"data_raw/accident/public_selected/{x['rel_path']}"} for x in acc_c]
        + [{'source_id': x['video_id'], 'hidden_cohort': 'C_TAD_test_acc', 'mp4_rel_path': f"data_raw/tad/public_selected/{x['zip_member']}"} for x in tad_test_acc]
        + [{'source_id': x['video_id'], 'hidden_cohort': 'B_ACCIDENT', 'mp4_rel_path': f"data_raw/accident/public_selected/{x['rel_path']}"} for x in acc_b_only[:9]]
        + [{'source_id': x['video_id'], 'hidden_cohort': 'C_TAD_normal', 'mp4_rel_path': f"data_raw/tad/public_selected/{x['zip_member']}"} for x in neg_sample[:9]]
    )
    # Deduplicate by source_id and shuffle with fixed seed so positive/negative are mixed blindly
    dedup = list({q['source_id']: q for q in queue_raw}.values())
    rng.shuffle(dedup)
    (out_dir / 'blind_gt_unified_queue_54.json').write_text(json.dumps({
        'schema_version': 'unified-blind-gt-queue-v1',
        'shuffle_seed': 20261126,
        'total_count': len(dedup),
        'composition': {'C_ACCIDENT': len(acc_c), 'C_TAD_test_accident': len(tad_test_acc), 'B_ACCIDENT_sample': 9, 'C_TAD_normal_sample': 9},
        'note': '40 TAD train/accident videos without impact GT are evaluated via Video-level protocol unless separately reviewed.',
        'items': dedup,
    }, indent=2, ensure_ascii=False), encoding='utf-8')

    # 3-Protocol Annotation Eligibility summary
    elig = {
        'cohort_b_250_pos_65_neg': {
            'strict_event_level_eligible': 250 + 65,
            'video_level_eligible': 250 + 65,
            'note': 'All 250 ACCIDENT positives have author impact_frame/time; 65 TAD normals have verified normal labels.',
        },
        'cohort_c_76_pos_78_neg': {
            'strict_event_level_eligible_before_review': 20 + 78,
            'strict_event_level_eligible_after_blind_review': 20 + 16 + 78,
            'video_level_eligible': 76 + 78,
            'tad_40_train_accident_without_impact_gt': 40,
            'note': '40 TAD train/accident clips have video-level label only (Category C) and are NOT counted as impact timestamp GT.',
        },
    }
    (out_dir / 'protocol_denominators_v1.json').write_text(json.dumps(elig, indent=2, ensure_ascii=False), encoding='utf-8')

    print(json.dumps({
        'fetch_plan_members': len(needed_members),
        'fetch_plan_mib': fetch_plan['total_mib'],
        'cohort_c': {'pos': cohort_c['positive_count'], 'neg': cohort_c['negative_count']},
        'cohort_b': {'pos': cohort_b['positive_count'], 'neg': cohort_b['negative_count']},
        'blind_gt_queue_54_count': len(dedup),
        'protocol_denominators': elig,
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
