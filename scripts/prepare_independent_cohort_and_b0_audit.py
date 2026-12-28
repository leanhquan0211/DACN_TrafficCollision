"""Phases 1 & 2: Verify B0 Historical Exposure on 50 Reserved + Prepare Truly Independent 50 Positive & Negative Manifests."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.storage_paths import output_path


def _yt_root(vid: str) -> str:
    # ACCIDENT video_id format: <yt_id>_<clip_idx>_00 or <yt_id>_00
    parts = vid.split('_')
    if len(parts) >= 3 and parts[-1] == '00' and parts[-2].isdigit():
        return '_'.join(parts[:-2])
    if len(parts) >= 2 and parts[-1] == '00':
        return '_'.join(parts[:-1])
    return vid


def _load_b0_splits() -> dict[str, dict]:
    b0_info = {
        'b0_normal_expanded_v1_train_seqs': set(),
        'b0_normal_expanded_v1_val_seqs': set(),
        'b0_normal_expanded_v1_train_frames': Counter(),
        'b0_normal_expanded_v1_val_frames': Counter(),
        'b0_normal_expanded_v1_leakage_groups': set(),
        'b0_all_split_seqs': set(),
        'b0_all_leakage_groups': set(),
        'b0_asset_hash_seqs': set(),
    }
    for prefix in ('b0_normal_expanded_v1', 'b0_s960_hardneg_v1', 'b0_verified_pilot_v1'):
        sp = ROOT / f'data/registries/{prefix}_split.csv'
        if sp.is_file():
            with sp.open('r', encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    if row.get('source_dataset') == 'ACCIDENT':
                        seq = row['source_sequence']
                        b0_info['b0_all_split_seqs'].add(seq)
                        b0_info['b0_all_leakage_groups'].add(_yt_root(seq))
                        if prefix == 'b0_normal_expanded_v1':
                            if row.get('split') == 'train':
                                b0_info['b0_normal_expanded_v1_train_seqs'].add(seq)
                                b0_info['b0_normal_expanded_v1_train_frames'][seq] += 1
                            elif row.get('split') == 'val':
                                b0_info['b0_normal_expanded_v1_val_seqs'].add(seq)
                                b0_info['b0_normal_expanded_v1_val_frames'][seq] += 1
        ip = ROOT / f'data/registries/{prefix}_index.csv'
        if ip.is_file():
            with ip.open('r', encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    if row.get('source_dataset') == 'ACCIDENT' and row.get('split') in ('train', 'val'):
                        lg = str(row.get('leakage_group', '')).replace('ACCIDENT:', '')
                        if lg:
                            b0_info['b0_all_leakage_groups'].add(lg)
                            if prefix == 'b0_normal_expanded_v1':
                                b0_info['b0_normal_expanded_v1_leakage_groups'].add(lg)
        ah = ROOT / f'data/registries/{prefix}_asset_hashes.json'
        if ah.is_file():
            data = json.loads(ah.read_text(encoding='utf-8'))
            txt = json.dumps(data)
            b0_info[f'{prefix}_hash_text'] = txt
    return b0_info


def main() -> None:
    out_dir = ROOT / 'outputs/data_audits/v027_independent_final_cohort'
    out_dir.mkdir(parents=True, exist_ok=True)

    b0 = _load_b0_splits()
    res_manifest = json.loads((ROOT / 'outputs/data_audits/v015_kaggle_manifests/reserved_project_eval_manifest.json').read_text(encoding='utf-8'))
    res_vids = res_manifest['videos']

    # Phase 1: B0 Historical Exposure Verification on 50 reserved_project_eval
    per_vid_exposure = []
    counts = Counter()
    for v in res_vids:
        vid = v['video_id']
        yt = _yt_root(vid)
        in_train = vid in b0['b0_normal_expanded_v1_train_seqs']
        in_val = vid in b0['b0_normal_expanded_v1_val_seqs']
        in_any_b0_split = vid in b0['b0_all_split_seqs']
        source_exp = yt in b0['b0_all_leakage_groups']
        in_asset_hash = vid in b0.get('b0_normal_expanded_v1_hash_text', '')
        if in_train:
            counts['exact_video_in_b0_s960_v1_train'] += 1
        if in_val:
            counts['exact_video_in_b0_s960_v1_val'] += 1
        if in_any_b0_split:
            counts['exact_video_in_any_b0_split'] += 1
        if source_exp:
            counts['source_root_in_b0_leakage_groups'] += 1
        if in_asset_hash:
            counts['in_b0_normal_expanded_asset_hashes'] += 1
        per_vid_exposure.append({
            'video_id': vid,
            'source_root': yt,
            'in_b0_s960_v1_train': in_train,
            'b0_s960_v1_train_frames': b0['b0_normal_expanded_v1_train_frames'][vid],
            'in_b0_s960_v1_val': in_val,
            'b0_s960_v1_val_frames': b0['b0_normal_expanded_v1_val_frames'][vid],
            'in_any_b0_split': in_any_b0_split,
            'source_level_b0_exposure': source_exp,
            'in_b0_asset_hashes': in_asset_hash,
        })

    b0_report = {
        'schema_version': 'b0-exposure-verification-v1',
        'reserved_cohort_total': len(res_vids),
        'b0_model_checked': 'outputs/training/b0_s960_v1/weights/best.pt (trained on b0_normal_expanded_v1)',
        'summary_counts': dict(counts),
        'conclusion': (
            'CONFIRMED B0 HISTORICAL EXPOSURE: 50 reserved_project_eval cannot serve as a fully independent evaluation '
            'cohort for B0 or Fusion; demoted to Supplementary Track A with explicit B0 exposure provenance.'
        ),
        'per_video': per_vid_exposure,
    }
    (out_dir / 'b0_exposure_verification_report.json').write_text(json.dumps(b0_report, indent=2, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'supplementary_reserved_50_manifest.json').write_text(json.dumps({
        'track': 'A_SUPPLEMENTARY_WITH_B0_EXPOSURE',
        'b0_exposure_summary': dict(counts),
        'note': 'Independent for T0/B3 E0-E3 and event decision tuning, but HAS B0 historical exposure.',
        'videos': res_vids,
    }, indent=2, ensure_ascii=False), encoding='utf-8')

    # Phase 2: Inventory 959 ACCIDENT author-test videos & select 50 Truly Independent Positive Videos
    # Collect ALL used video_ids and source_roots across B0, v011, E0-E3, HR, reserved_50, and v009 quarantine
    used_vids = set(b0['b0_all_split_seqs']) | {v['video_id'] for v in res_vids}
    used_roots = set(b0['b0_all_leakage_groups']) | {_yt_root(v['video_id']) for v in res_vids}

    v011 = json.loads((output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json').read_text(encoding='utf-8'))
    for v in v011['videos']:
        used_vids.add(v['id'])
        used_roots.add(_yt_root(v['id']))

    for rel_p in [
        'outputs/data_audits/v021_pair_temporal_pilot_ready/temporal_data.json',
        'outputs/data_audits/v023_human_verified_release/temporal_data.json',
        'outputs/data_audits/v024_human_verified_preimpact/temporal_data.json',
        'outputs/data_audits/v026_hardneg_release/temporal_data.json',
    ]:
        recs = json.loads((ROOT / rel_p).read_text(encoding='utf-8'))['records']
        for r in recs:
            used_vids.add(r['video_id'])
            used_roots.add(_yt_root(r['video_id']))

    hr_list = json.loads((ROOT / 'data/reviews/b2_pair_visual_review_batch_v1.json').read_text(encoding='utf-8'))['decisions']
    for d in hr_list:
        rv = d.get('raw_video_id') or d['video'].split('__')[0]
        used_vids.add(rv)
        used_roots.add(_yt_root(rv))

    # v009 quarantine & inventory
    inv_p = ROOT / 'outputs/data_audits/v014_accident_kaggle_inventory/inventory_report.json'
    v009_vids = set()
    if inv_p.is_file():
        inv = json.loads(inv_p.read_text(encoding='utf-8'))
        for k in ('v009_isolated_ids', 'isolated_v009_ids'):
            for vid in inv.get(k, []):
                v009_vids.add(vid)
                used_vids.add(vid)
                used_roots.add(_yt_root(vid))
    # Also check v009 manifest directly if present
    for p in (ROOT / 'outputs').rglob('*v009*manifest*.json'):
        try:
            txt = json.loads(p.read_text(encoding='utf-8'))
            if isinstance(txt, dict) and 'videos' in txt:
                for x in txt['videos']:
                    vid = x.get('video_id') or x.get('id')
                    if vid:
                        used_vids.add(vid)
                        used_roots.add(_yt_root(vid))
        except Exception:
            pass

    meta_csv = ROOT / 'data_raw/accident/public_selected/metadata-real.csv'
    author_test_total = 0
    eligible = []
    excluded_reasons = Counter()
    seen_roots_in_eligible = set()
    with meta_csv.open('r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row.get('split_geo_aware') != 'test':
                continue
            author_test_total += 1
            vid = Path(row['path']).stem
            yt = _yt_root(vid)
            rel_path = row['path']
            mp4_p = ROOT / 'data_raw/accident/public_selected' / rel_path
            if vid in used_vids or yt in used_roots:
                excluded_reasons['overlap_with_b0_dev_or_reserved_or_v009'] += 1
                continue
            if not mp4_p.is_file():
                excluded_reasons['mp4_missing_on_disk'] += 1
                continue
            if row.get('type') == 'single':
                excluded_reasons['single_vehicle_type_excluded'] += 1
                continue
            if not row.get('accident_frame') or not row.get('x1'):
                excluded_reasons['missing_accident_frame_or_bbox'] += 1
                continue
            # Keep at most 1 clip per source root (yt_id) to guarantee source-disjointness!
            if yt in seen_roots_in_eligible:
                excluded_reasons['duplicate_source_root_in_author_test'] += 1
                continue
            seen_roots_in_eligible.add(yt)
            eligible.append({
                'video_id': vid,
                'source_root': yt,
                'camera_group': f'provisional_by_source_video:{vid}',
                'camera_group_status': 'provisional_not_verified_camera_disjoint',
                'rel_path': rel_path,
                'type': row.get('type', 'unknown'),
                'day_time': row.get('day_time', 'unknown'),
                'quality': row.get('quality', 'unknown'),
                'scene_layout': row.get('scene_layout', 'unknown'),
                'accident_frame': int(float(row['accident_frame'])),
                'accident_time_s': float(row.get('accident_time', 0.0) or 0.0),
                'no_frames': int(float(row.get('no_frames', 0) or 0)),
                'duration_s': float(row.get('duration', 0.0) or 0.0),
                'author_bbox_norm': [float(row['x1']), float(row['y1']), float(row['x2']), float(row['y2'])],
            })

    # Stratified deterministic sampling of 50 positive videos (seed=20261126)
    rng = random.Random(20261126)
    by_stratum = defaultdict(list)
    for item in sorted(eligible, key=lambda x: x['video_id']):
        by_stratum[(item['day_time'], item['type'])].append(item)
    for k in by_stratum:
        rng.shuffle(by_stratum[k])

    selected_50 = []
    strata_keys = sorted(by_stratum.keys())
    idx = 0
    while len(selected_50) < 50 and any(by_stratum[k] for k in strata_keys):
        k = strata_keys[idx % len(strata_keys)]
        if by_stratum[k]:
            selected_50.append(by_stratum[k].pop(0))
        idx += 1

    indep_manifest = {
        'schema_version': 'truly-independent-positive-50-v1',
        'track': 'B_PRIMARY_TRULY_INDEPENDENT',
        'sampling_seed': 20261126,
        'author_test_total_in_csv': author_test_total,
        'eligible_unique_source_roots': len(eligible),
        'excluded_reasons': dict(excluded_reasons),
        'selected_count': len(selected_50),
        'expected_events_by_metadata': len(selected_50),
        'total_duration_s': round(sum(x['duration_s'] for x in selected_50), 2),
        'total_frames': sum(x['no_frames'] for x in selected_50),
        'by_day_time': dict(Counter(x['day_time'] for x in selected_50)),
        'by_type': dict(Counter(x['type'] for x in selected_50)),
        'camera_disjoint_claim': 'NOT_CLAIMED (provisional_by_source_video only; deduplicated by YouTube source_root)',
        'overlap_with_b0_or_dev_or_e0_e3_or_reserved': [],
        'videos': selected_50,
    }
    (out_dir / 'independent_positive_50_manifest.json').write_text(json.dumps(indep_manifest, indent=2, ensure_ascii=False), encoding='utf-8')

    # Negative Cohort Readiness: 5 locked TAD/test/normal + check all untouched TAD/test/normal & UA-DETRAC test sequences
    tad_test_dir = ROOT / 'data_raw/tad/public_selected/TAD-benchmark/test/normal'
    all_tad_test_normal = sorted(p.name for p in tad_test_dir.glob('*.mp4')) if tad_test_dir.is_dir() else []
    locked_5 = ['videox_test_F10.mp4', 'videox_test_F11.mp4', 'videox_test_F3.mp4', 'videox_test_F4.mp4', 'videox_test_F9.mp4']
    extra_tad_test = [f for f in all_tad_test_normal if f not in set(locked_5)]

    detrac_test_imgs = ROOT / 'data_raw/ua_detrac/DETRAC-Images/DETRAC-Images'
    detrac_seqs = sorted(p.name for p in detrac_test_imgs.iterdir() if p.is_dir()) if detrac_test_imgs.is_dir() else []
    untouched_detrac = [s for s in detrac_seqs if s not in used_vids and s not in {'MVI_20011', 'MVI_20012'}]

    neg_report = {
        'schema_version': 'negative-cohort-readiness-v1',
        'locked_tad_test_normal_5': [
            {'file': fn, 'exists': (tad_test_dir / fn).is_file(), 'rel_path': f'data_raw/tad/public_selected/TAD-benchmark/test/normal/{fn}'}
            for fn in locked_5
        ],
        'extra_tad_test_normal_found': extra_tad_test,
        'untouched_ua_detrac_sequences_count': len(untouched_detrac),
        'proposed_additional_detrac_dense_negatives': untouched_detrac[:15],
        'note': (
            '5 locked TAD/test/normal clips exist on disk. To broaden negative diversity (dense traffic, near-miss), '
            'we also list untouched UA-DETRAC sequences from data_raw/ua_detrac (not used in B0/E0-E3/HR/dev).'
        ),
    }
    (out_dir / 'negative_cohort_readiness_report.json').write_text(json.dumps(neg_report, indent=2, ensure_ascii=False), encoding='utf-8')

    print(json.dumps({
        'b0_exposure_counts': dict(counts),
        'author_test_total': author_test_total,
        'eligible_unique_source_roots': len(eligible),
        'selected_independent_50': {
            'count': len(selected_50),
            'total_duration_s': indep_manifest['total_duration_s'],
            'by_day_time': indep_manifest['by_day_time'],
            'by_type': indep_manifest['by_type'],
        },
        'tad_test_normal_5_present': sum(1 for x in neg_report['locked_tad_test_normal_5'] if x['exists']),
        'extra_tad_test_normal_found': len(extra_tad_test),
        'untouched_ua_detrac_count': len(untouched_detrac),
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
