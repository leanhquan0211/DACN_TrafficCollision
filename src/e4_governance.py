"""Source identity and historical exposure gates for E4 (no filesystem writes)."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from pathlib import Path


def source_root(video_id: str) -> str:
    parts = Path(video_id).stem.split('_')
    if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
        return '_'.join(parts[:-2])
    if len(parts) >= 2 and parts[-1].isdigit():
        return '_'.join(parts[:-1])
    return Path(video_id).stem


def source_key(item: dict) -> tuple[str, str]:
    dataset = (item.get('dataset') or item.get('source_dataset') or '').upper()
    if dataset.startswith('ACCIDENT'):
        dataset = 'ACCIDENT'
    elif dataset in {'UA_DETRAC', 'UA DETRAC', 'DETRAC'}:
        dataset = 'UA-DETRAC'
    vid = item.get('video_id', item.get('source_sequence', ''))
    if not dataset or not vid:
        raise ValueError('Dataset and video/source sequence required')
    # Historical group_id has multiple incompatible prefixes; never compare it raw.
    root = source_root(vid) if dataset == 'ACCIDENT' else Path(vid).stem
    return dataset, root


def exposure_index(b0_rows: list[dict], temporal_records: list[dict]) -> dict:
    result = defaultdict(set)
    for row in b0_rows:
        result[source_key(row)].add('B0:' + row['split'])
    for row in temporal_records:
        if 'dataset' not in row:
            # Historical records use source_dataset in some releases.
            row = {**row, 'dataset': row.get('source_dataset')}
        result[source_key(row)].add('E3:' + row['split'])
    return result


def audit_splits(splits: dict[str, list[dict]], protected: list[dict], exposure: dict) -> dict:
    report = dict(pairwise_overlaps=[], protected_overlaps=[], test_historical_exposure=[],
                  validation_seen_in_e3_train=[])
    for a, b in combinations(splits, 2):
        a_keys={source_key(x) for x in splits[a]}
        b_keys={source_key(x) for x in splits[b]}
        for key in sorted(a_keys & b_keys):
            report['pairwise_overlaps'].append(dict(splits=[a,b],source=list(key)))
    protected_keys={source_key(x) for x in protected}
    for name, items in splits.items():
        for x in items:
            key=source_key(x)
            if key in protected_keys:
                report['protected_overlaps'].append(dict(split=name,video_id=x['video_id'],source=list(key)))
            tags=sorted(exposure.get(key,set()))
            if name=='new_independent_test' and tags:
                report['test_historical_exposure'].append(dict(video_id=x['video_id'],source=list(key),exposures=tags))
            if name=='validation' and 'E3:train' in tags:
                report['validation_seen_in_e3_train'].append(dict(video_id=x['video_id'],source=list(key)))
    report['can_lock_fully_independent_protocol']=not any(report.values())
    return report


def require_independent(report: dict) -> None:
    if not report.get('can_lock_fully_independent_protocol'):
        raise ValueError('E4 protocol blocked by historical exposure/source overlap; inspect audit')
