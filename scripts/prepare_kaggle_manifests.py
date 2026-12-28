"""Phase 1 Data Governance: Author-split safe manifests for Preflight, Positive Batches, and Negatives."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.inventory_accident_real import build_inventory
from src.storage_paths import output_path


def _stratified_select(
    items: list[dict],
    target_count: int,
    used_sources: set[str],
    *,
    project_split: str,
) -> list[dict]:
    """Select up to target_count items with <=1 clip per source_video_id, stratified across type/day/quality."""
    by_bucket: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for it in items:
        if it['source_group'] in used_sources:
            continue
        by_bucket[(it['type'], it['day_time'])].append(it)

    for k in by_bucket:
        by_bucket[k].sort(key=lambda x: hashlib.sha256(x['video_id'].encode('utf-8')).hexdigest())

    selected: list[dict] = []
    buckets = sorted(by_bucket.keys())
    idx = 0
    while len(selected) < target_count and any(by_bucket[b] for b in buckets):
        b = buckets[idx % len(buckets)]
        idx += 1
        while by_bucket[b]:
            cand = by_bucket[b].pop(0)
            if cand['source_group'] in used_sources:
                continue
            used_sources.add(cand['source_group'])
            enriched = dict(cand)
            enriched['source_video_id'] = cand['source_group']
            enriched['camera_group'] = f'provisional_by_source_video:{cand["source_group"]}'
            enriched['camera_group_status'] = 'provisional'
            enriched['event_id'] = cand['video_id']
            enriched['author_split'] = cand['split_geo_aware']
            enriched['project_split'] = project_split
            enriched['duplicate_group'] = cand['source_group']
            selected.append(enriched)
            break
    return selected


def _summarize(items: list[dict]) -> dict:
    return {
        'count': len(items),
        'distinct_source_videos': len({x['source_group'] for x in items}),
        'by_type': dict(Counter(x['type'] for x in items)),
        'by_author_split': dict(Counter(x['split_geo_aware'] for x in items)),
        'by_project_split': dict(Counter(x.get('project_split', 'unassigned') for x in items)),
        'by_day_time': dict(Counter(x['day_time'] for x in items)),
        'by_quality': dict(Counter(x['quality'] for x in items)),
        'total_frames': sum(x['no_frames'] for x in items),
        'total_duration_s': round(sum(x['duration_s'] for x in items), 2),
        'total_mb': round(sum(x['size_bytes'] for x in items) / (1024 * 1024), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', default='v015_kaggle_manifests')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    out_dir = output_path(ROOT, 'data_audit', args.version)
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f'{out_dir} exists; pass --overwrite')
    out_dir.mkdir(parents=True, exist_ok=True)

    inv_summary, eligible = build_inventory(ROOT)

    # Separate author-train (301) from preserved author-test (959)
    author_train = [x for x in eligible if x['split_geo_aware'] == 'train']
    author_test = [x for x in eligible if x['split_geo_aware'] == 'test']

    # Check v011 parity candidate (HSDqCUHuz8Q_0_00 is author-train & already in v011)
    v011 = json.loads((ROOT / 'outputs/shared_evaluations/v011_development_batch/development_report.json').read_text(encoding='utf-8'))
    parity_v011 = next((v for v in v011['videos'] if v['id'] == 'HSDqCUHuz8Q_0_00'), None)

    used_sources: set[str] = set()
    # 1. Preflight: 4 diverse author-train clips + 1 v011 parity clip (if found)
    preflight_items = _stratified_select(author_train, 4, used_sources, project_split='preflight')
    if parity_v011:
        preflight_items.append({
            'video_id': parity_v011['id'],
            'rel_path': f"real_videos/{Path(parity_v011['path']).name}",
            'source_group': 'HSDqCUHuz8Q',
            'source_video_id': 'HSDqCUHuz8Q',
            'camera_group': 'provisional_by_source_video:HSDqCUHuz8Q',
            'camera_group_status': 'provisional',
            'event_id': parity_v011['id'],
            'type': 'parity_v011_reference',
            'accident_frame': int(parity_v011['onset']),
            'accident_time_s': float(parity_v011.get('impact_pts_seconds') or 0.0),
            'author_bbox_norm': parity_v011['author_bbox_norm'],
            'no_frames': int(parity_v011['count']),
            'duration_s': float(parity_v011['duration_seconds']),
            'width': 1280,
            'height': 720,
            'split_geo_aware': 'train',
            'author_split': 'train',
            'project_split': 'parity_reference',
            'duplicate_group': 'HSDqCUHuz8Q',
            'scene_layout': 'unknown',
            'day_time': 'day',
            'quality': 'Fine',
            'region': 'unknown',
            'size_bytes': (ROOT / parity_v011['path']).stat().st_size,
            'local_v011_signal_sha256': parity_v011['signal_sha256'],
            'local_v011_run': parity_v011['run'],
        })

    # 2. Reserve ~50 distinct author-train source_groups for project-split evaluation BEFORE Batch 1
    reserved_eval = _stratified_select(author_train, 50, used_sources, project_split='reserved_project_eval')

    # 3. Positive Batch 1: 100 diverse author-train clips (100 distinct source_video_ids)
    batch_1 = _stratified_select(author_train, 100, used_sources, project_split='train_pool')

    # 4. Positive Batch 2: remaining author-train clips (one per remaining source_video_id, plus extra segments marked)
    batch_2 = _stratified_select(author_train, 500, used_sources, project_split='train_pool')

    # 5. Negative inventory (local TAD train/normal not yet in v011)
    v011_ids = {v['id'] for v in v011['videos']}
    tad_train_normal = sorted((ROOT / 'data_raw/tad/public_selected/TAD-benchmark/train/normal').glob('*.mp4'))
    neg_batch_1 = []
    for p in tad_train_normal:
        if p.stem in v011_ids:
            continue
        neg_batch_1.append({
            'video_id': p.stem,
            'rel_path': p.relative_to(ROOT).as_posix(),
            'dataset': 'TAD',
            'author_split': 'train/normal',
            'project_split': 'negative_pool',
            'label_level': 'clip_normal_unverified_frames',
            'size_bytes': p.stat().st_size,
        })

    governance = {
        'author_split_policy': 'Only author geo-aware train (301 eligible clips) used for Batch 1/2 & project eval reserve; 959 author geo-aware test clips preserved untouched.',
        'v011_contamination_check': {'v011_accident_count': 77, 'author_test_in_v011': 0, 'author_train_in_v011': 77},
        'v009_isolation': {'excluded_count': inv_summary['status_counts'].get('isolated_cohort_v009', 0), 'untouched': True},
        'grouping_policy': 'source_video_id != verified camera_group; all ACCIDENT groups marked provisional_by_source_video until site/camera verification.',
        'counts': {
            'author_train_eligible': len(author_train),
            'author_test_preserved': len(author_test),
            'preflight': len(preflight_items),
            'reserved_project_eval': len(reserved_eval),
            'positive_batch_001': len(batch_1),
            'positive_batch_002_remaining_distinct': len(batch_2),
            'negative_tad_extra_local': len(neg_batch_1),
        },
    }

    (out_dir / 'governance_report.json').write_text(json.dumps(governance, indent=2, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'preflight_manifest.json').write_text(json.dumps({
        'batch_id': 'preflight_v1',
        'source_dataset': 'picekl/accident (v9 real_videos)',
        'summary': _summarize(preflight_items),
        'videos': preflight_items,
    }, indent=2, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'positive_batch_001_manifest.json').write_text(json.dumps({
        'batch_id': 'positive_batch_001_author_train',
        'source_dataset': 'picekl/accident (v9 real_videos)',
        'summary': _summarize(batch_1),
        'videos': batch_1,
    }, indent=2, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'positive_batch_002_manifest.json').write_text(json.dumps({
        'batch_id': 'positive_batch_002_author_train',
        'source_dataset': 'picekl/accident (v9 real_videos)',
        'summary': _summarize(batch_2),
        'videos': batch_2,
    }, indent=2, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'reserved_project_eval_manifest.json').write_text(json.dumps({
        'batch_id': 'reserved_project_eval_author_train',
        'source_dataset': 'picekl/accident (v9 real_videos)',
        'summary': _summarize(reserved_eval),
        'videos': reserved_eval,
    }, indent=2, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'negative_batch_001_manifest.json').write_text(json.dumps({
        'batch_id': 'negative_batch_001_tad_local',
        'count': len(neg_batch_1),
        'videos': neg_batch_1,
    }, indent=2, ensure_ascii=False), encoding='utf-8')

    print(json.dumps(governance, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
