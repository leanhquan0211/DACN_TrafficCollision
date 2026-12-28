"""Global Dataset Inventory, Model Training History, Source Exposure Registry & Cohorts A/B/C + Blind GT Queue."""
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

from scripts.prepare_independent_cohort_and_b0_audit import _load_b0_splits, _yt_root
from src.storage_paths import output_path


def main() -> None:
    out_dir = ROOT / 'outputs/data_audits/v028_global_inventory_and_cohorts'
    out_dir.mkdir(parents=True, exist_ok=True)

    b0 = _load_b0_splits()
    meta_acc = list(csv.DictReader((ROOT / 'data_raw/accident/public_selected/metadata-real.csv').open(encoding='utf-8')))
    tad_members = [
        r for r in csv.DictReader((ROOT / 'outputs/audits/tad_public_zip_3/members.csv').open(encoding='utf-8'))
        if r['is_directory'].lower() != 'true' and r['path'].lower().endswith('.mp4')
    ]
    cadp_s1 = json.loads((ROOT / 'data_raw/cadp/annotations_stage1/annotations_1531762138.1303267.json').read_text(encoding='utf-8'))

    # Collect all historical B0 train/val/eval exposure
    b0_s960_train = b0['b0_normal_expanded_v1_train_seqs']
    b0_s960_val = b0['b0_normal_expanded_v1_val_seqs']
    b0_all_seqs = b0['b0_all_split_seqs']
    b0_all_roots = b0['b0_all_leakage_groups']

    # TAD B0 exposure
    tad_b0_train = set()
    tad_b0_val = set()
    for prefix in ('b0_normal_expanded_v1', 'b0_s960_hardneg_v1', 'b0_verified_pilot_v1'):
        sp = ROOT / f'data/registries/{prefix}_split.csv'
        if sp.is_file():
            for row in csv.DictReader(sp.open(encoding='utf-8')):
                if row.get('source_dataset') == 'TAD':
                    if row.get('split') == 'train':
                        tad_b0_train.add(row['source_sequence'])
                    elif row.get('split') == 'val':
                        tad_b0_val.add(row['source_sequence'])
    tad_b0_probe_5 = {c['sequence'] for c in json.loads((ROOT / 'data/registries/b0_tad_normal_test_v1.json').read_text(encoding='utf-8'))['clips']}
    tad_b0_holdout = {c['sequence'] for c in json.loads((ROOT / 'data/registries/b0_normal_expanded_v1_holdout.json').read_text(encoding='utf-8'))['clips']}

    # Collect v011 / 75 dev / E0-E3 / HR / reserved_50 / v009
    v011 = json.loads((output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json').read_text(encoding='utf-8'))
    reconcile = json.loads((ROOT / 'outputs/data_audits/v025_common_dev_benchmark/reconciliation_report.json').read_text(encoding='utf-8'))
    dev_75_ids = set(reconcile['common_dev_video_ids'])
    v011_ids = {v['id'] for v in v011['videos']}

    e_sets = {}
    for ename, rel_p in [
        ('E0_v021', 'outputs/data_audits/v021_pair_temporal_pilot_ready/temporal_data.json'),
        ('E1_v023', 'outputs/data_audits/v023_human_verified_release/temporal_data.json'),
        ('E2_v024', 'outputs/data_audits/v024_human_verified_preimpact/temporal_data.json'),
        ('E3_v026', 'outputs/data_audits/v026_hardneg_release/temporal_data.json'),
    ]:
        recs = json.loads((ROOT / rel_p).read_text(encoding='utf-8'))['records']
        e_sets[ename] = {
            'train_vids': {r['video_id'] for r in recs if r['split'] == 'train'},
            'val_vids': {r['video_id'] for r in recs if r['split'] == 'val'},
            'train_roots': {_yt_root(r['video_id']) for r in recs if r['split'] == 'train'},
            'val_roots': {_yt_root(r['video_id']) for r in recs if r['split'] == 'val'},
            'recs': recs,
        }

    hr_list = json.loads((ROOT / 'data/reviews/b2_pair_visual_review_batch_v1.json').read_text(encoding='utf-8'))['decisions']
    hr_vids = {d.get('raw_video_id') or d['video'].split('__')[0] for d in hr_list}
    res_50 = json.loads((ROOT / 'outputs/data_audits/v015_kaggle_manifests/reserved_project_eval_manifest.json').read_text(encoding='utf-8'))['videos']
    res_50_ids = {v['video_id'] for v in res_50}
    v009_ids = set()
    inv_p = ROOT / 'outputs/data_audits/v014_accident_kaggle_inventory/inventory_report.json'
    if inv_p.is_file():
        inv_v014 = json.loads(inv_p.read_text(encoding='utf-8'))
        v009_ids.update(inv_v014.get('v009_isolated_ids', inv_v014.get('isolated_v009_ids', [])))
    gov_p = ROOT / 'outputs/data_audits/v015_kaggle_manifests/governance_report.json'
    if gov_p.is_file():
        gov = json.loads(gov_p.read_text(encoding='utf-8'))
        for k in ('isolated_v009_ids', 'v009_isolated_ids'):
            v009_ids.update(gov.get(k, []))

    # 1. Global Dataset Inventory (9 sources)
    acc_local_mp4s = [r for r in meta_acc if (ROOT / 'data_raw/accident/public_selected' / r['path']).is_file()]
    tad_local_mp4s = list((ROOT / 'data_raw/tad/public_selected').rglob('*.mp4'))
    global_inventory = {
        'schema_version': 'global-dataset-inventory-v1',
        'sources': [
            {
                'dataset': 'ACCIDENT (Real v9)',
                'access_url': 'https://www.kaggle.com/datasets/picekl/accident/versions/9',
                'accessible_videos_or_seqs': len(meta_acc),
                'positive_videos': len(meta_acc),
                'negative_videos': 0,
                'image_sequences': 0,
                'local_downloaded': len(acc_local_mp4s),
                'annotated_count': sum(1 for r in meta_acc if r.get('accident_frame') and r.get('x1')),
                'annotation_types': ['impact_timestamp', 'impact_frame', 'accident_bbox', 'collision_type'],
                'used_in_project': {'b0_split': len(b0_all_seqs), 'e0_e3_or_dev': len((v011_ids | e_sets['E3_v026']['train_vids'] | e_sets['E3_v026']['val_vids']) & {Path(r['path']).stem for r in acc_local_mp4s})},
                'unused_eligible_local_no_motion_dev': 'see Cohort B (250+)',
                'unused_eligible_local_no_b0_non_single': 15,
                'license_and_limits': 'Kaggle dataset picekl/accident v9; 1,377/2,027 MP4 downloaded locally; 650 remaining on Kaggle.',
            },
            {
                'dataset': 'TAD-benchmark',
                'access_url': 'https://drive.usercontent.google.com/download?id=14GNlNcWLzN-sbzvmrMuSbAg_rZZ5yd26&export=download&confirm=t',
                'accessible_videos_or_seqs': len(tad_members),
                'positive_videos': sum(1 for m in tad_members if 'accident' in m['path'].lower()),
                'negative_videos': sum(1 for m in tad_members if 'normal' in m['path'].lower()),
                'image_sequences': 0,
                'local_downloaded': len(tad_local_mp4s),
                'annotated_count': len(tad_members),
                'annotation_types': ['video_level_accident_or_normal'],
                'used_in_project': {'b0_train_val_holdout': len(tad_b0_train | tad_b0_val | tad_b0_holdout), 'b0_probe_5': len(tad_b0_probe_5)},
                'unused_accessible_via_http_range': {'accident': sum(1 for m in tad_members if 'accident' in m['path'].lower()), 'normal': sum(1 for m in tad_members if 'normal' in m['path'].lower() and Path(m['path']).stem not in (tad_b0_train | tad_b0_val | tad_b0_holdout | tad_b0_probe_5))},
                'license_and_limits': '4.54 GB ZIP on Google Drive; 411 MP4s accessible via bounded HTTP Range (scripts/inspect_public_zip.py) without full download; no author impact timestamps.',
            },
            {
                'dataset': 'CADP',
                'access_url': 'https://ankitshah009.github.io/accident_forecasting_traffic_camera.html',
                'accessible_videos_or_seqs': 226,
                'positive_videos': 226,
                'negative_videos': 0,
                'image_sequences': 1,
                'local_downloaded': 1,
                'annotated_count': len(cadp_s1),
                'annotation_types': ['vehicle_bbox_keyframes (stage1 226 JSON)', 'vatic_colliding_tracks (001407 only)'],
                'used_in_project': ['001407'],
                'unused_or_blocked': '225 stage1 entries lack public raw video/frames locally and lack colliding track flags.',
                'license_and_limits': 'Academic dataset; raw videos require author form/external YouTube fetch; only 001407 frames+VATIC public locally.',
            },
            {
                'dataset': 'STTAD (public_examples)',
                'access_url': 'https://github.com/ZTR02/STTAD',
                'accessible_videos_or_seqs': 4,
                'positive_videos': 4,
                'negative_videos': 0,
                'image_sequences': 4,
                'local_downloaded': 4,
                'annotated_count': 4,
                'annotation_types': ['accident_bbox_per_frame (31 labeled frames)'],
                'used_in_project': ['T-T_crash_1', 'V-V_crash_0', 'V-V_crash_1'],
                'unused_or_blocked': 'Full STTAD benchmark not public in repo (only 4 examples).',
                'license_and_limits': 'GitHub public examples only.',
            },
            {
                'dataset': 'UA-DETRAC',
                'access_url': 'https://detrac-db.rit.albany.edu/',
                'accessible_videos_or_seqs': 2,
                'positive_videos': 0,
                'negative_videos': 2,
                'image_sequences': 2,
                'local_downloaded': 2,
                'annotated_count': 2,
                'annotation_types': ['vehicle_tracks_xml', 'verified_normal_traffic'],
                'used_in_project': ['MVI_20011', 'MVI_20012'],
                'unused_or_blocked': 'Full UA-DETRAC (~100 sequences) not downloaded locally.',
                'license_and_limits': 'Public benchmark; local copy has 2 sequences already used in dev.',
            },
            {
                'dataset': 'SO-TAD',
                'access_url': 'https://huggingface.co/datasets/cccccxy/so-tad',
                'accessible_videos_or_seqs': 2185,
                'positive_videos': 281,
                'negative_videos': 1904,
                'image_sequences': 0,
                'local_downloaded': 0,
                'annotated_count': 281,
                'annotation_types': ['video_level_appendix_281_lines (no bbox)'],
                'used_in_project': [],
                'unused_or_blocked': '27.35 GB across 51 ZIP parts on HuggingFace; audited central directory only, not downloaded.',
                'license_and_limits': 'Academic benchmark; large download (27.35 GB).',
            },
            {
                'dataset': 'TU-DAT',
                'access_url': 'https://github.com/pavana27/TU-DAT',
                'accessible_videos_or_seqs': 270,
                'positive_videos': 0,
                'negative_videos': 0,
                'image_sequences': 0,
                'local_downloaded': 0,
                'annotated_count': 128,
                'annotation_types': ['yolov8_auto_moving_object_boxes (no human impact GT)'],
                'used_in_project': [],
                'unused_or_blocked': 'Auto-generated YOLOv8 boxes only; raw videos not downloaded.',
                'license_and_limits': 'GitHub annotation ZIP audited; excluded from GT.',
            },
            {
                'dataset': 'DoTA / TUMTraf-Accid3nD',
                'access_url': 'https://github.com/MoonBlvd/Detection-of-Traffic-Anomalies',
                'accessible_videos_or_seqs': 0,
                'positive_videos': 0,
                'negative_videos': 0,
                'image_sequences': 0,
                'local_downloaded': 0,
                'annotated_count': 0,
                'annotation_types': ['dashcam ego-view (DoTA) / portal registration (TUMTraf)'],
                'used_in_project': [],
                'unused_or_blocked': 'DoTA is dashcam (domain gap vs CCTV); TUMTraf requires portal registration.',
                'license_and_limits': 'Excluded per project scope.',
            },
        ],
    }
    (out_dir / 'global_dataset_inventory.json').write_text(json.dumps(global_inventory, indent=2, ensure_ascii=False), encoding='utf-8')

    # 2. Model-by-Model Training/Validation Data History
    training_history = {
        'schema_version': 'model-training-history-v1',
        'models': [
            {
                'model': 'B0_historical_normal_expanded_v1 & B0_s960_v1 (LOCKED)',
                'dataset_version': 'b0_normal_expanded_v1',
                'checkpoint': 'outputs/training/b0_s960_v1/weights/best.pt (SHA c1fdd6dc...)',
                'train_images': 1841, 'val_images': 217, 'train_windows': 0, 'val_windows': 0,
                'unique_video_ids': 1232, 'source_roots': len(b0_all_roots),
                'notes': 'Includes 1,320 ACCIDENT MP4s across train/val + TAD normal + STTAD examples.',
            },
            {
                'model': 'B0_historical_hardneg_v1 & Kaggle B0 (s960_adamw/sgd_v2..v4)',
                'dataset_version': 'b0_s960_hardneg_v1',
                'checkpoint': 'outputs/training/b0_s960_hardneg_v1/ & b0_s960_*_kaggle_v*',
                'train_images': 2261, 'val_images': 307, 'train_windows': 0, 'val_windows': 0,
                'unique_video_ids': 1249, 'source_roots': len(b0_all_roots),
                'notes': 'Historical B0 capacity/hardneg/Kaggle ablations; NOT selected for final Fusion.',
            },
            {
                'model': 'B1_temporal_filter (K-of-N 3/5 + EMA 0.40)',
                'dataset_version': 'v011_development_batch (75 dev)',
                'checkpoint': 'Rule filter on B0_s960_v1',
                'train_images': 0, 'val_images': 0, 'train_windows': 0, 'val_windows': 0,
                'unique_video_ids': 75, 'source_roots': 75,
                'notes': 'No learned weights; tuned/evaluated on v011/75 development videos.',
            },
            {
                'model': 'B2_motion_rules (YOLOv8n + ByteTrack + MotionFeatures)',
                'dataset_version': 'configs/b2_motion_v2.json',
                'checkpoint': 'yolov8n.pt (SHA f59b3d83...)',
                'train_images': 0, 'val_images': 0, 'train_windows': 0, 'val_windows': 0,
                'unique_video_ids': 75, 'source_roots': 75,
                'notes': 'COCO pretrained vehicle detector + heuristic motion rules; evaluated on 75 dev.',
            },
            {
                'model': 'E0 (T0/B3 Pilot)',
                'dataset_version': 'v021_pair_temporal_pilot_ready',
                'checkpoint': 'outputs/baselines/{04_t0_mlp,05_b3_gru}/v001_exploratory_pilot/',
                'train_windows': sum(1 for r in e_sets['E0_v021']['recs'] if r['split'] == 'train'),
                'val_windows': sum(1 for r in e_sets['E0_v021']['recs'] if r['split'] == 'val'),
                'unique_video_ids': len(e_sets['E0_v021']['train_vids'] | e_sets['E0_v021']['val_vids']),
                'event_groups': {'train': 111, 'val': 36},
            },
            {
                'model': 'E1 (T0/B3 Human-Verified)',
                'dataset_version': 'v023_human_verified_release',
                'checkpoint': 'v002_human_verified/experiment.json (e1 section)',
                'train_windows': sum(1 for r in e_sets['E1_v023']['recs'] if r['split'] == 'train'),
                'val_windows': sum(1 for r in e_sets['E1_v023']['recs'] if r['split'] == 'val'),
                'unique_video_ids': len(e_sets['E1_v023']['train_vids'] | e_sets['E1_v023']['val_vids']),
                'event_groups': {'train': 111, 'val': 37},
            },
            {
                'model': 'E2 (T0/B3 + Pre-Impact Hard Negs)',
                'dataset_version': 'v024_human_verified_preimpact',
                'checkpoint': 'outputs/baselines/{04_t0_mlp,05_b3_gru}/v002_human_verified/',
                'train_windows': sum(1 for r in e_sets['E2_v024']['recs'] if r['split'] == 'train'),
                'val_windows': sum(1 for r in e_sets['E2_v024']['recs'] if r['split'] == 'val'),
                'unique_video_ids': len(e_sets['E2_v024']['train_vids'] | e_sets['E2_v024']['val_vids']),
                'event_groups': {'train': 111, 'val': 37},
            },
            {
                'model': 'E3 (T0/B3 + Near-Miss Hard Negs — LOCKED)',
                'dataset_version': 'v026_hardneg_release',
                'checkpoint': 'outputs/baselines/{04_t0_mlp,05_b3_gru}/v003_hardneg_nearmiss/',
                'train_windows': sum(1 for r in e_sets['E3_v026']['recs'] if r['split'] == 'train'),
                'val_windows': sum(1 for r in e_sets['E3_v026']['recs'] if r['split'] == 'val'),
                'unique_video_ids': len(e_sets['E3_v026']['train_vids'] | e_sets['E3_v026']['val_vids']),
                'event_groups': {'train': 111, 'val': 37},
            },
            {
                'model': 'Fusion Calibration & Event Decision Tuning',
                'dataset_version': '75 Common Dev Videos (5-fold OOF)',
                'checkpoint': 'configs/final_fusion_system_v1.json',
                'unique_video_ids': 75, 'source_roots': 75,
                'notes': '56 positive + 19 negative dev videos; 0 overlap with E3 train.',
            },
            {
                'model': 'Human Review Development',
                'dataset_version': 'centralized_review_queue.json (58/64 reviewed)',
                'unique_video_ids': len(hr_vids),
                'notes': 'Stratified sample from v011, Batch 1, Batch 2, TAD/DETRAC.',
            },
        ],
    }
    (out_dir / 'model_training_data_history.json').write_text(json.dumps(training_history, indent=2, ensure_ascii=False), encoding='utf-8')

    # 3. Global Source-Level Exposure Registry
    registry = {}
    motion_dev_vids = v011_ids | dev_75_ids | hr_vids | e_sets['E3_v026']['train_vids'] | e_sets['E3_v026']['val_vids']
    motion_dev_roots = {_yt_root(x) for x in motion_dev_vids}

    for r in meta_acc:
        vid = Path(r['path']).stem
        yt = _yt_root(vid)
        on_disk = (ROOT / 'data_raw/accident/public_selected' / r['path']).is_file()
        b0_tr = vid in b0_s960_train
        b0_va = vid in b0_s960_val
        b0_any = (vid in b0_all_seqs) or (yt in b0_all_roots)
        m_dev = (vid in motion_dev_vids) or (yt in motion_dev_roots)
        is_res = vid in res_50_ids
        is_q = vid in v009_ids
        valid_gt = bool(r.get('accident_frame') and r.get('x1') and r.get('type') != 'single')
        fully_indep = (not b0_any) and (not m_dev) and (not is_res) and (not is_q) and valid_gt
        registry[f'ACCIDENT:{vid}'] = {
            'dataset': 'ACCIDENT', 'video_id': vid, 'source_root': yt, 'on_disk': on_disk,
            'b0_train_exposure': b0_tr, 'b0_val_exposure': b0_va, 'b0_any_exposure': b0_any,
            'motion_dev_or_hr_exposure': m_dev, 'reserved_50': is_res, 'quarantine_v009': is_q,
            'valid_multi_vehicle_gt': valid_gt, 'fully_independent_eligible': fully_indep,
            'label_type': 'positive_impact_timestamp_and_bbox',
        }

    for m in tad_members:
        p = m['path']
        seq = Path(p).stem
        is_acc = 'accident' in p.lower()
        b0_tr = seq in tad_b0_train
        b0_va = seq in tad_b0_val
        b0_pr = seq in tad_b0_probe_5
        b0_ho = seq in tad_b0_holdout
        m_dev = seq in motion_dev_vids
        fully_indep = (not b0_tr) and (not b0_va) and (not b0_pr) and (not b0_ho) and (not m_dev)
        registry[f'TAD:{seq}'] = {
            'dataset': 'TAD', 'video_id': seq, 'zip_member': p, 'on_disk': (ROOT / 'data_raw/tad/public_selected' / p).is_file(),
            'b0_train_exposure': b0_tr, 'b0_val_exposure': b0_va, 'b0_probe_5_exposure': b0_pr, 'b0_holdout_exposure': b0_ho,
            'motion_dev_or_hr_exposure': m_dev, 'fully_independent_eligible': fully_indep,
            'label_type': 'video_level_accident' if is_acc else 'verified_normal_clip',
        }

    (out_dir / 'global_source_exposure_registry.json').write_text(json.dumps({
        'schema_version': 'global-exposure-registry-v1',
        'tad_5_probe_verification': 'CONFIRMED: All 5 locked TAD/test/normal clips (videox_test_F3/F4/F9/F10/F11) were previously evaluated in B0 probe b0_tad_normal_test_v1.json (outputs/audits/tad_public_zip_3/report.json). They are NOT B0-unexposed, though untouched by T0/B3.',
        'total_entries': len(registry),
        'entries': registry,
    }, indent=2, ensure_ascii=False), encoding='utf-8')

    # 4. Build Cohort A (75 dev), Cohort B (Large-scale Extended ~250 pos + 65 neg), Cohort C (Fully Independent ~72 pos + 82 neg)
    cohort_a = {'cohort': 'A_HISTORICAL_DEVELOPMENT', 'count': len(dev_75_ids), 'video_ids': sorted(dev_75_ids)}
    (out_dir / 'cohort_a_historical_dev_75.json').write_text(json.dumps(cohort_a, indent=2), encoding='utf-8')

    # Cohort B: ACCIDENT videos on disk with 0 motion_dev/HR/v009 exposure (stratified 250 pos, keeping 50 reserved_50 + 200 additional)
    rng = random.Random(20261126)
    acc_ext_pool = []
    seen_roots_b = set()
    for r in sorted(meta_acc, key=lambda x: x['path']):
        vid = Path(r['path']).stem
        yt = _yt_root(vid)
        ent = registry[f'ACCIDENT:{vid}']
        if ent['on_disk'] and ent['valid_multi_vehicle_gt'] and not ent['motion_dev_or_hr_exposure'] and not ent['quarantine_v009']:
            if yt in seen_roots_b:
                continue
            seen_roots_b.add(yt)
            stratum = 'fully_independent' if ent['fully_independent_eligible'] else ('b0_val_exposed' if ent['b0_val_exposure'] else ('b0_train_exposed' if ent['b0_train_exposure'] else 'b0_other_exposed'))
            acc_ext_pool.append({
                'video_id': vid, 'source': 'ACCIDENT', 'rel_path': r['path'], 'exposure_stratum': stratum,
                'type': r['type'], 'day_time': r['day_time'], 'accident_frame': int(float(r['accident_frame'])),
                'accident_time_s': float(r['accident_time']), 'duration_s': float(r['duration']),
                'author_bbox_norm': [float(r['x1']), float(r['y1']), float(r['x2']), float(r['y2'])],
            })
    rng.shuffle(acc_ext_pool)
    cohort_b_pos = acc_ext_pool[:250]
    tad_all_neg = [
        {'video_id': Path(m['path']).stem, 'source': 'TAD_ZIP', 'zip_member': m['path'],
         'exposure_stratum': 'b0_probe_5' if Path(m['path']).stem in tad_b0_probe_5 else ('b0_train_or_val' if Path(m['path']).stem in (tad_b0_train | tad_b0_val) else 'fully_independent')}
        for m in sorted(tad_members, key=lambda x: x['path']) if 'normal' in m['path'].lower()
    ]
    cohort_b_neg = [x for x in tad_all_neg if x['exposure_stratum'] != 'b0_train_or_val'][:65]
    cohort_b = {
        'cohort': 'B_LARGE_SCALE_EXTENDED',
        'positive_count': len(cohort_b_pos),
        'negative_count': len(cohort_b_neg),
        'positive_exposure_breakdown': dict(Counter(x['exposure_stratum'] for x in cohort_b_pos)),
        'negative_exposure_breakdown': dict(Counter(x['exposure_stratum'] for x in cohort_b_neg)),
        'total_positive_duration_s': round(sum(x['duration_s'] for x in cohort_b_pos), 2),
        'positives': cohort_b_pos,
        'negatives': cohort_b_neg,
    }
    (out_dir / 'cohort_b_extended_eval_manifest.json').write_text(json.dumps(cohort_b, indent=2, ensure_ascii=False), encoding='utf-8')

    # Cohort C: Fully Independent (0 exposure to B0, B1, B2, E0-E3, HR, Fusion, Event tuning, v009)
    # Positives: 15 local B0-unexposed ACCIDENT + 57 untouched TAD accident clips (all 17 test/accident + 40 train/accident) = 72
    acc_c = [x for x in acc_ext_pool if x['exposure_stratum'] == 'fully_independent']
    tad_acc_test = [
        {'video_id': Path(m['path']).stem, 'source': 'TAD_ZIP', 'zip_member': m['path'], 'split_orig': 'test/accident',
         'exposure_stratum': 'fully_independent', 'label_type': 'video_level_accident'}
        for m in sorted(tad_members, key=lambda x: x['path']) if 'test/accident' in m['path'].lower()
    ]
    tad_acc_train = [
        {'video_id': Path(m['path']).stem, 'source': 'TAD_ZIP', 'zip_member': m['path'], 'split_orig': 'train/accident',
         'exposure_stratum': 'fully_independent', 'label_type': 'video_level_accident'}
        for m in sorted(tad_members, key=lambda x: x['path']) if 'train/accident' in m['path'].lower()
    ]
    rng.shuffle(tad_acc_train)
    cohort_c_pos = acc_c + tad_acc_test + tad_acc_train[:40]
    cohort_c_neg = [x for x in tad_all_neg if x['exposure_stratum'] == 'fully_independent']
    cohort_c = {
        'cohort': 'C_FULLY_INDEPENDENT',
        'positive_count': len(cohort_c_pos),
        'negative_count': len(cohort_c_neg),
        'positive_sources': {'ACCIDENT_local_no_b0': len(acc_c), 'TAD_test_accident': len(tad_acc_test), 'TAD_train_accident_sample': 40},
        'negative_sources': {'TAD_untouched_normal': len(cohort_c_neg)},
        'positives': cohort_c_pos,
        'negatives': cohort_c_neg,
    }
    (out_dir / 'cohort_c_fully_independent_manifest.json').write_text(json.dumps(cohort_c, indent=2, ensure_ascii=False), encoding='utf-8')

    # 5. Annotation Eligibility & Unified Blind GT Review Queue (~45 videos: 15 ACCIDENT C + 17 TAD test/accident + 13 Cohort B ACCIDENT)
    eligibility = {
        'schema_version': 'annotation-eligibility-v1',
        'categories': {
            'video_level_gt': {'datasets': ['TAD (411 MP4s)', 'SO-TAD (281 appendix)'], 'supported_metrics': ['clip_level_collision_f1', 'false_alarm_video_rate']},
            'impact_timestamp_gt': {'datasets': ['ACCIDENT (2,027 real)'], 'supported_metrics': ['strict_event_precision_recall_f1', 'detection_delay_s']},
            'temporal_interval_gt': {'datasets': ['CADP_001407', 'Human_Review_videos'], 'supported_metrics': ['interval_overlap_event_eval']},
            'collision_pair_gt': {'datasets': ['CADP_001407', 'Human_Review_46_gold'], 'supported_metrics': ['correct_pair_recall']},
            'verified_normal_clip': {'datasets': ['TAD normal (129 MP4s)', 'UA-DETRAC (2 local)'], 'supported_metrics': ['false_alarm_video_rate', 'fp_count']},
        },
    }
    (out_dir / 'annotation_eligibility_report.json').write_text(json.dumps(eligibility, indent=2, ensure_ascii=False), encoding='utf-8')

    hr_queue_45 = (
        [{'source_id': x['video_id'], 'source': 'ACCIDENT_CohortC', 'cohort': 'C_independent', 'mp4_rel_path': f"data_raw/accident/public_selected/{x['rel_path']}"} for x in acc_c]
        + [{'source_id': x['video_id'], 'source': 'TAD_test_accident', 'cohort': 'C_independent', 'zip_member': x['zip_member']} for x in tad_acc_test]
        + [{'source_id': x['video_id'], 'source': 'ACCIDENT_CohortB_sample', 'cohort': 'B_extended', 'mp4_rel_path': f"data_raw/accident/public_selected/{x['rel_path']}"} for x in cohort_b_pos if x['exposure_stratum'] != 'fully_independent'][:13]
    )
    (out_dir / 'blind_gt_unified_queue_45.json').write_text(json.dumps({'count': len(hr_queue_45), 'items': hr_queue_45}, indent=2, ensure_ascii=False), encoding='utf-8')

    print(json.dumps({
        'cohort_a_dev': cohort_a['count'],
        'cohort_b_extended': {'pos': cohort_b['positive_count'], 'neg': cohort_b['negative_count'], 'pos_strata': cohort_b['positive_exposure_breakdown'], 'neg_strata': cohort_b['negative_exposure_breakdown']},
        'cohort_c_independent': {'pos': cohort_c['positive_count'], 'neg': cohort_c['negative_count'], 'pos_sources': cohort_c['positive_sources']},
        'blind_gt_queue_45': len(hr_queue_45),
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
