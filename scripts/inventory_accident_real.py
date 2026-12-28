"""Inventory all local ACCIDENT Real MP4s and create stratified Batch 1 manifest for Kaggle."""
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

from src.storage_paths import output_path

VEHICLE_COLLISION_TYPES = {'t-bone', 'rear-end', 'sideswipe', 'head-on'}


def _source_video_key(stem: str) -> str:
    parts = stem.rsplit('_', 2)
    if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
        return parts[0]
    return stem


def _load_v011_ids(root: Path) -> set[str]:
    p = root / 'outputs/shared_evaluations/v011_development_batch/development_report.json'
    if not p.is_file():
        return set()
    r = json.loads(p.read_text(encoding='utf-8'))
    return {v['id'] for v in r.get('videos', [])}


def _load_v009_ids(root: Path) -> set[str]:
    p = root / 'outputs/data_audits/v009_cohort_qualification/qualification.csv'
    if not p.is_file():
        return set()
    ids: set[str] = set()
    with p.open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            for key in ('video', 'video_id', 'id'):
                if row.get(key):
                    ids.add(row[key])
            if row.get('path'):
                ids.add(Path(row['path']).stem)
    return ids


def build_inventory(root: Path) -> tuple[dict, list[dict]]:
    real_dir = root / 'data_raw/accident/public_selected/real_videos'
    meta_csv = root / 'data_raw/accident/public_selected/metadata-real.csv'

    meta_by_stem: dict[str, dict] = {}
    with meta_csv.open(encoding='utf-8') as f:
        for row in csv.DictReader(f):
            stem = Path(row['path']).stem
            meta_by_stem[stem] = row

    v011_ids = _load_v011_ids(root)
    v009_ids = _load_v009_ids(root)

    mp4s = sorted(real_dir.glob('*.mp4'))
    status_counts: Counter[str] = Counter()
    eligible_types: Counter[str] = Counter()
    eligible_splits: Counter[str] = Counter()
    eligible_items: list[dict] = []
    total_bytes = 0
    eligible_bytes = 0
    eligible_frames = 0
    eligible_duration_s = 0.0

    for mp4 in mp4s:
        stem = mp4.stem
        size_bytes = mp4.stat().st_size
        total_bytes += size_bytes
        meta = meta_by_stem.get(stem)
        if stem in v009_ids:
            status_counts['isolated_cohort_v009'] += 1
            continue
        if stem in v011_ids:
            status_counts['already_processed_v011'] += 1
            continue
        if not meta:
            status_counts['missing_metadata'] += 1
            continue
        ctype = meta.get('type', '').strip().lower()
        if ctype not in VEHICLE_COLLISION_TYPES:
            status_counts[f'excluded_type_{ctype or "unknown"}'] += 1
            continue
        try:
            acc_frame = int(meta['accident_frame'])
            no_frames = int(meta['no_frames'])
            dur_s = float(meta['duration'])
            coords = [float(meta['x1']), float(meta['y1']), float(meta['x2']), float(meta['y2'])]
        except (ValueError, KeyError):
            status_counts['invalid_numeric_metadata'] += 1
            continue
        if not (0 <= acc_frame < no_frames and 0.0 <= coords[0] < coords[2] <= 1.0 and 0.0 <= coords[1] < coords[3] <= 1.0):
            status_counts['invalid_frame_or_bbox'] += 1
            continue

        status_counts['eligible_unprocessed'] += 1
        eligible_types[ctype] += 1
        eligible_splits[meta.get('split_geo_aware', 'unknown')] += 1
        eligible_bytes += size_bytes
        eligible_frames += no_frames
        eligible_duration_s += dur_s
        eligible_items.append({
            'video_id': stem,
            'rel_path': f'real_videos/{mp4.name}',
            'source_group': _source_video_key(stem),
            'type': ctype,
            'accident_frame': acc_frame,
            'accident_time_s': float(meta['accident_time']),
            'author_bbox_norm': coords,
            'no_frames': no_frames,
            'duration_s': dur_s,
            'width': int(meta['width']),
            'height': int(meta['height']),
            'split_geo_aware': meta.get('split_geo_aware', 'unknown'),
            'scene_layout': meta.get('scene_layout', 'unknown'),
            'day_time': meta.get('day_time', 'unknown'),
            'quality': meta.get('quality', 'unknown'),
            'region': meta.get('region', 'unknown'),
            'size_bytes': size_bytes,
        })

    summary = {
        'total_local_mp4s': len(mp4s),
        'total_local_mb': round(total_bytes / (1024 * 1024), 2),
        'status_counts': dict(status_counts),
        'eligible_unprocessed_count': len(eligible_items),
        'eligible_distinct_source_groups': len({it['source_group'] for it in eligible_items}),
        'eligible_mb': round(eligible_bytes / (1024 * 1024), 2),
        'eligible_total_frames': eligible_frames,
        'eligible_total_duration_s': round(eligible_duration_s, 2),
        'eligible_by_type': dict(eligible_types),
        'eligible_by_split_geo_aware': dict(eligible_splits),
    }
    return summary, eligible_items


def select_batch_1(eligible_items: list[dict], batch_size: int = 100) -> list[dict]:
    """Select diverse Batch 1 across collision types, distinct source_groups, and conditions."""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for it in eligible_items:
        by_type[it['type']].append(it)

    # Deterministic pseudo-random shuffle within each collision type to avoid quality/daytime bias
    for ctype in by_type:
        by_type[ctype].sort(key=lambda x: hashlib.sha256(x['video_id'].encode('utf-8')).hexdigest())

    used_sources: set[str] = set()
    selected: list[dict] = []
    types_order = ['t-bone', 'rear-end', 'head-on', 'sideswipe']
    per_type_target = batch_size // len(types_order)

    # First pass: up to 25 per collision type, strictly 1 clip per source_group
    for ctype in types_order:
        count = 0
        for it in by_type[ctype]:
            if count >= per_type_target:
                break
            if it['source_group'] in used_sources:
                continue
            used_sources.add(it['source_group'])
            selected.append(it)
            count += 1

    # Top up to batch_size if any type had <25 distinct source_groups
    if len(selected) < batch_size:
        for ctype in types_order:
            for it in by_type[ctype]:
                if len(selected) >= batch_size:
                    break
                if it['source_group'] in used_sources:
                    continue
                used_sources.add(it['source_group'])
                selected.append(it)

    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', default='v014_accident_kaggle_inventory')
    parser.add_argument('--batch-size', type=int, default=100)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    out_dir = output_path(ROOT, 'data_audit', args.version)
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f'{out_dir} exists; pass --overwrite')
    out_dir.mkdir(parents=True, exist_ok=True)

    summary, eligible = build_inventory(ROOT)
    batch1 = select_batch_1(eligible, batch_size=args.batch_size)
    batch1_summary = {
        'count': len(batch1),
        'distinct_source_groups': len({b['source_group'] for b in batch1}),
        'by_type': dict(Counter(b['type'] for b in batch1)),
        'by_split_geo_aware': dict(Counter(b['split_geo_aware'] for b in batch1)),
        'by_day_time': dict(Counter(b['day_time'] for b in batch1)),
        'by_quality': dict(Counter(b['quality'] for b in batch1)),
        'total_frames': sum(b['no_frames'] for b in batch1),
        'total_duration_s': round(sum(b['duration_s'] for b in batch1), 2),
        'total_mb': round(sum(b['size_bytes'] for b in batch1) / (1024 * 1024), 2),
    }

    (out_dir / 'inventory.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'batch_001_manifest.json').write_text(json.dumps({
        'batch_id': 'batch_001',
        'source_dataset': 'picekl/accident (v9 real_videos)',
        'summary': batch1_summary,
        'videos': batch1,
    }, indent=2, ensure_ascii=False), encoding='utf-8')

    with (out_dir / 'batch_001_manifest.csv').open('w', newline='', encoding='utf-8') as f:
        fields = ['video_id', 'rel_path', 'source_group', 'type', 'accident_frame', 'no_frames',
                  'duration_s', 'split_geo_aware', 'scene_layout', 'day_time', 'quality']
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in batch1:
            w.writerow({k: row[k] for k in fields})

    print(json.dumps({'inventory': summary, 'batch_001': batch1_summary}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
