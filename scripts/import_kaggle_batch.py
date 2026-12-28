"""Phase 5: Automated Kaggle batch importer, integrity verifier, and dataset release builder."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pair_temporal_dataset import (
    _assign_group_splits,
    _select_hard_negatives_for_video,
    _source_group,
    aggregate_window_features,
    build_dataset_release,
    extract_pair_windows,
    save_dataset_release,
)
from src.same_source_negatives import mine_same_source_negatives
from src.storage_paths import output_path
from src.temporal_diagnostics import rebalance_windows_by_event, run_shortcut_diagnostic
from src.temporal_training import validate_records
from src.time_aware_windows import TimeAwareCausalWindows


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _extract_input(input_path: Path, raw_dir: Path) -> Path:
    if input_path.is_dir():
        return input_path
    if input_path.is_file() and input_path.suffix.lower() == '.zip':
        raw_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(input_path, 'r') as zf:
            zf.extractall(raw_dir)
        return raw_dir
    raise FileNotFoundError(f'Input must be a directory or .zip file: {input_path}')


def import_batch(
    inputs: list[tuple[Path, Path]],
    release_dir: Path,
    *,
    neg_inputs: list[tuple[Path, Path]] | None = None,
    window_frames: int = 8,
    max_pos_per_event: int = 3,
    min_obs_preferred: int = 4,
) -> dict:
    """Verify Kaggle batch outputs, merge with local baseline dataset, and write new release."""
    if release_dir.exists():
        raise FileExistsError(f'Target release_dir already exists (refusing to overwrite): {release_dir}')

    # Base local dataset (without overwriting v012-v018)
    base_bundle = build_dataset_release(
        ROOT,
        window_frames=window_frames,
        include_pseudo_labels=True,
        balance_events=False,
    )
    existing_vids = {r['video_id'] for r in base_bundle['records']}
    existing_sources = {r['group_id'] for r in base_bundle['records']}

    verified_count = 0
    total_processed_in_batches = 0
    sha_errors = []
    duplicates = []
    candidate_present = 0
    pseudo_accepted = 0
    uncertain_or_err = 0
    imported_pos_items = []
    provenances = []

    for idx_b, (input_path, manifest_path) in enumerate(inputs):
        raw_dir = release_dir / f'kaggle_raw_{idx_b}'
        batch_root = _extract_input(input_path, raw_dir)
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest_by_vid = {v['video_id']: v for v in manifest['videos']}

        ckpt_path = batch_root / 'checkpoint_status.json'
        prov_path = batch_root / 'config_provenance.json'
        sum_path = batch_root / 'batch_summary.json'
        for req in (ckpt_path, prov_path, sum_path):
            if not req.is_file():
                raise FileNotFoundError(f'Missing required Kaggle output file: {req}')

        ckpt = json.loads(ckpt_path.read_text(encoding='utf-8'))
        prov = json.loads(prov_path.read_text(encoding='utf-8'))
        provenances.append(prov)
        total_processed_in_batches += len(ckpt.get('completed', {}))
        uncertain_or_err += len(ckpt.get('errors', {}))
        caches_dir = batch_root / 'caches'

        for vid, info in ckpt.get('completed', {}).items():
            if vid not in manifest_by_vid:
                continue
            meta = manifest_by_vid[vid]
            sig_file = caches_dir / vid / 'signals.jsonl'
            pseudo_file = caches_dir / vid / 'pseudo_result.json'
            if not sig_file.is_file() or not pseudo_file.is_file():
                sha_errors.append({'video': vid, 'error': 'missing_cache_files'})
                continue
            if _sha256(sig_file) != info.get('signal_sha256'):
                sha_errors.append({'video': vid, 'error': 'signal_sha256_mismatch'})
                continue
            if vid in existing_vids or meta['source_video_id'] in existing_sources:
                duplicates.append(vid)
                continue
            existing_vids.add(vid)
            existing_sources.add(meta['source_video_id'])

            verified_count += 1
            rows = [json.loads(line) for line in sig_file.open(encoding='utf-8')]
            onset = int(meta['accident_frame'])
            if onset < len(rows) and rows[onset]['b2_details']['candidates']:
                candidate_present += 1

            pseudo = json.loads(pseudo_file.read_text(encoding='utf-8'))
            if pseudo['status'] != 'pseudo_label':
                uncertain_or_err += 1
                pos_tids = None
            else:
                pseudo_accepted += 1
                pos_tids = sorted(int(x) for x in pseudo['track_ids'])
                wins = extract_pair_windows(vid, rows, pos_tids, {onset}, window_frames)
                cam_group = meta.get('camera_group') or f'provisional_by_source_video:{meta["source_video_id"]}'
                for w in wins:
                    imported_pos_items.append({
                        'video': {'id': vid, 'dataset': 'ACCIDENT v9'},
                        'window': w,
                        'camera_id': cam_group,
                        'group_id': cam_group,
                        'source_event_id': vid,
                        'label': 1,
                        'label_provenance': 'pseudo_label',
                        'label_source': 'kaggle_4_gate_pseudo_label',
                        'label_frame_interval': [onset, onset],
                        'track_ids': pos_tids,
                        'scenario': 'pseudo_labeled_collision',
                    })
                base_bundle['pair_annotations'].append({
                    'video': vid,
                    'dataset': 'ACCIDENT v9',
                    'label': 1,
                    'status': 'pseudo_label',
                    'label_provenance': 'pseudo_label',
                    'track_ids': pos_tids,
                    'reviewed_frames': [onset, onset],
                    'impact_frame': onset,
                    'impact_timestamp_s': rows[onset]['timestamp_s'] if onset < len(rows) else 0.0,
                    'camera_group': cam_group,
                    'event_id': vid,
                    'source_group': meta['source_video_id'],
                    'author_split': meta['author_split'],
                    'project_split': meta['project_split'],
                    'review_basis': 'kaggle_4_gate_pseudo_label',
                    'windows_extracted': len(wins),
                })

            if meta.get('project_split') == 'train_pool':
                cam_group = meta.get('camera_group') or f'provisional_by_source_video:{meta["source_video_id"]}'
                ss_negs = mine_same_source_negatives(
                    vid, rows, onset, meta.get('author_bbox_norm'), pos_tids, max_per_video=2
                )
                for sn in ss_negs:
                    nwins = extract_pair_windows(vid, rows, sn['track_ids'], {sn['frame']}, window_frames)
                    for nw in nwins:
                        imported_pos_items.append({
                            'video': {'id': vid, 'dataset': 'ACCIDENT v9'},
                            'window': nw,
                            'camera_id': cam_group,
                            'group_id': cam_group,
                            'source_event_id': None,
                            'label': 0,
                            'label_provenance': 'weak_same_source_negative',
                            'label_source': 'same_source_accident_non_colliding',
                            'label_frame_interval': [0, len(rows) - 1],
                            'track_ids': sn['track_ids'],
                            'scenario': sn['scenario'],
                        })

    # Import negative batches (e.g. TAD train/normal)
    neg_imported_videos = 0
    for idx_n, (neg_path, neg_manifest_path) in enumerate(neg_inputs or []):
        raw_dir = release_dir / f'kaggle_neg_raw_{idx_n}'
        batch_root = _extract_input(neg_path, raw_dir)
        n_manifest = json.loads(neg_manifest_path.read_text(encoding='utf-8'))
        n_by_vid = {v['video_id']: v for v in n_manifest['videos']}
        ckpt = json.loads((batch_root / 'checkpoint_status.json').read_text(encoding='utf-8'))
        caches_dir = batch_root / 'caches'
        for vid, info in ckpt.get('completed', {}).items():
            if vid not in n_by_vid or vid in existing_vids:
                continue
            sig_file = caches_dir / vid / 'signals.jsonl'
            if not sig_file.is_file() or _sha256(sig_file) != info.get('signal_sha256'):
                sha_errors.append({'video': vid, 'error': 'neg_signal_sha_mismatch'})
                continue
            existing_vids.add(vid)
            neg_imported_videos += 1
            rows = [json.loads(line) for line in sig_file.open(encoding='utf-8')]
            v_dict = {'id': vid, 'dataset': 'TAD', 'count': len(rows)}
            cam_group = _source_group(v_dict)
            samples = _select_hard_negatives_for_video(v_dict, rows, {}, set(), max_per_video=10)
            for s in samples:
                nwins = extract_pair_windows(vid, rows, s['track_ids'], {s['frame']}, window_frames)
                for nw in nwins:
                    imported_pos_items.append({
                        'video': {'id': vid, 'dataset': 'TAD'},
                        'window': nw,
                        'camera_id': cam_group,
                        'group_id': cam_group,
                        'source_event_id': None,
                        'label': 0,
                        'label_provenance': 'sampled_negative',
                        'label_source': 'TAD_train_normal_kaggle',
                        'label_frame_interval': [0, len(rows) - 1],
                        'track_ids': s['track_ids'],
                        'scenario': s['scenario'],
                    })

    if imported_pos_items:
        pos_groups = [c['group_id'] for c in imported_pos_items]
        new_splits = _assign_group_splits(pos_groups)
        for item in imported_pos_items:
            win = item['window']
            t0_agg = aggregate_window_features(win['features'], win['observation_mask'], win.get('window_pts_s'))
            base_bundle['records'].append({
                'split': new_splits[item['group_id']],
                'label': item['label'],
                'label_status': 'verified',
                'label_provenance': item['label_provenance'],
                'label_source': item['label_source'],
                'group_id': item['group_id'],
                'video_id': item['video']['id'],
                'camera_id': item['camera_id'],
                'source_event_id': item['source_event_id'],
                'source_dataset': item['video']['dataset'],
                'track_ids': item['track_ids'],
                'scenario': item['scenario'],
                'frame': win['frame'],
                'label_frame_interval': item['label_frame_interval'],
                'window_frame_indices': win['window_frame_indices'],
                'window_pts_s': win.get('window_pts_s'),
                'observation_mask': win['observation_mask'],
                'features': win['features'],
                't0_aggregate_features': t0_agg,
                'time_aware_features': win.get('time_aware_features'),
                'time_aware_mask': win.get('time_aware_mask'),
                'physical_duration_s': win.get('physical_duration_s'),
            })

    balanced_records, rebalance_stats = rebalance_windows_by_event(
        base_bundle['records'],
        max_pos_per_event=max_pos_per_event,
        min_obs_preferred=min_obs_preferred,
    )
    base_bundle['records'] = balanced_records
    base_bundle['rebalance_stats'] = rebalance_stats
    base_bundle['shortcut_diagnostic'] = run_shortcut_diagnostic(balanced_records)
    split_counts = validate_records(balanced_records, window_frames)

    save_dataset_release(ROOT, release_dir, base_bundle)

    quality_report = {
        '1_videos_processed_in_batches': total_processed_in_batches,
        '2_videos_verified_eligible': verified_count,
        '3_videos_with_candidate_at_onset': candidate_present,
        '4_pseudo_labels_accepted': pseudo_accepted,
        '5_uncertain_or_errors': uncertain_or_err,
        'neg_videos_imported': neg_imported_videos,
        '6_total_independent_groups_in_release': split_counts['train_groups'] + split_counts['val_groups'],
        '7_total_temporal_windows': {'train': split_counts['train_records'], 'val': split_counts['val_records']},
        '8_rebalance_stats': rebalance_stats,
        '9_shortcut_diagnostic': base_bundle['shortcut_diagnostic'],
        '10_integrity_checks': {
            'sha_errors': sha_errors,
            'duplicates_skipped': duplicates,
            'provenances': provenances,
            'ready_for_next_batch': len(sha_errors) == 0,
        },
    }
    (release_dir / 'import_quality_report.json').write_text(json.dumps(quality_report, indent=2, ensure_ascii=False), encoding='utf-8')
    return quality_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, action='append', required=True, help='Kaggle positive batch ZIP or dir (repeatable)')
    parser.add_argument('--manifest', type=Path, action='append', required=True, help='Manifest corresponding to each --input')
    parser.add_argument('--neg-input', type=Path, action='append', default=[], help='Kaggle negative batch ZIP or dir (repeatable)')
    parser.add_argument('--neg-manifest', type=Path, action='append', default=[], help='Manifest for each --neg-input')
    parser.add_argument('--version', required=True, help='New canonical data_audit version')
    args = parser.parse_args()

    if len(args.input) != len(args.manifest) or len(args.neg_input) != len(args.neg_manifest):
        raise ValueError('Each --input/--neg-input must have a matching --manifest/--neg-manifest')

    release_dir = output_path(ROOT, 'data_audit', args.version)
    report = import_batch(
        list(zip(args.input, args.manifest)),
        release_dir,
        neg_inputs=list(zip(args.neg_input, args.neg_manifest)),
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
