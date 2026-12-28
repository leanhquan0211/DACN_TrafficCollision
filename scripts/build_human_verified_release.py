"""Phase 3 & 4: Build v023_human_verified_release from human review, cache windows, and pre-impact hard negatives."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pair_temporal_dataset import (
    T0_AGG_FEATURE_NAMES,
    _assign_group_splits,
    aggregate_window_features,
    extract_pair_windows,
    save_dataset_release,
)
from src.temporal_verifiers import FEATURE_NAMES
from src.storage_paths import output_path
from src.temporal_diagnostics import rebalance_windows_by_event, run_shortcut_diagnostic
from src.temporal_training import validate_records


def _load_all_signal_paths() -> dict[str, Path]:
    paths: dict[str, Path] = {}
    v011 = json.loads((ROOT / 'outputs/shared_evaluations/v011_development_batch/development_report.json').read_text(encoding='utf-8'))
    for v in v011.get('videos', []):
        p = ROOT / 'outputs/system_evidence' / v['run'] / 'signals.jsonl'
        if p.is_file():
            paths[v['id']] = p
    v021_dir = ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready'
    for sub in ('kaggle_raw_0/caches', 'kaggle_raw_1/caches', 'kaggle_neg_raw_0/caches'):
        cdir = v021_dir / sub
        if cdir.is_dir():
            for d in cdir.iterdir():
                sp = d / 'signals.jsonl'
                if sp.is_file():
                    paths[d.name] = sp
    return paths


def _mine_pre_impact_hard_negatives(
    vid: str,
    rows: list[dict],
    actual_impact_frame: int,
    verified_pair: list[int],
    *,
    min_lead_s: float = 0.50,
    max_lead_s: float = 2.00,
    min_lead_frames: int = 12,
    max_per_video: int = 2,
) -> list[dict]:
    """Mine strictly pre-contact approach windows from human-verified gold events."""
    if not rows or actual_impact_frame >= len(rows):
        return []
    t_impact = float(rows[actual_impact_frame].get('timestamp_s', 0.0))
    vp = sorted(int(x) for x in verified_pair)
    cands_found = []
    for f_idx, row in enumerate(rows):
        if f_idx > actual_impact_frame - min_lead_frames:
            continue
        t_f = float(row.get('timestamp_s', 0.0))
        lead_s = t_impact - t_f
        if not (min_lead_s <= lead_s <= max_lead_s):
            continue
        obs = {int(t['track_id']): t for t in row.get('b2_details', {}).get('tracks', []) if t.get('observed', True)}
        seen_vp = False
        for c in row.get('b2_details', {}).get('candidates', []):
            tids = sorted(int(x) for x in c['track_ids'])
            if float(c.get('iou') or 0.0) > 0.0:
                continue
            app = float(c.get('approach_per_frame') or 0.0)
            is_verified_pair = (tids == vp)
            if is_verified_pair:
                seen_vp = True
            if is_verified_pair or app >= 0.008:
                cands_found.append({
                    'frame': f_idx,
                    'track_ids': tids,
                    'lead_s': round(lead_s, 3),
                    'score_priority': (2 if is_verified_pair else 1, app, -float(c.get('distance_norm') or 1.0)),
                    'scenario': 'pre_impact_approach_same_pair' if is_verified_pair else 'pre_impact_non_colliding_pair',
                })
        # Also mine verified_pair when both tracks are observed pre-impact and not overlapping (even before B2 candidate gate)
        if not seen_vp and vp[0] in obs and vp[1] in obs:
            ba, bb = obs[vp[0]]['bbox_norm'], obs[vp[1]]['bbox_norm']
            ix = max(0.0, min(ba[2], bb[2]) - max(ba[0], bb[0]))
            iy = max(0.0, min(ba[3], bb[3]) - max(ba[1], bb[1]))
            if ix * iy <= 0.0:
                ca, cb = obs[vp[0]]['center_norm'], obs[vp[1]]['center_norm']
                dist = ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5
                if dist <= 0.45:
                    cands_found.append({
                        'frame': f_idx,
                        'track_ids': vp,
                        'lead_s': round(lead_s, 3),
                        'score_priority': (2, 0.0, -dist),
                        'scenario': 'pre_impact_approach_same_pair',
                    })
    cands_found.sort(key=lambda x: x['score_priority'], reverse=True)
    selected = []
    used_frames = set()
    for c in cands_found:
        if any(abs(c['frame'] - uf) < 6 for uf in used_frames):
            continue
        selected.append(c)
        used_frames.add(c['frame'])
        if len(selected) >= max_per_video:
            break
    return selected


def main() -> None:
    v021_dir = ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready'
    v021_bundle = json.loads((v021_dir / 'temporal_data.json').read_text(encoding='utf-8'))
    v021_records = v021_bundle['records']
    v021_pairs = json.loads((v021_dir / 'pair_annotations.json').read_text(encoding='utf-8'))

    review_decisions = json.loads((ROOT / 'data/reviews/b2_pair_visual_review_batch_v1.json').read_text(encoding='utf-8'))['decisions']
    queue = json.loads((v021_dir / 'centralized_review_queue.json').read_text(encoding='utf-8'))
    q_by_vid = {q['video']: q for q in queue}
    sig_paths = _load_all_signal_paths()

    # Map existing v021 group_id -> split so we never shift existing validation groups
    group_to_split = {r['group_id']: r['split'] for r in v021_records}
    group_by_vid = {r['video_id']: r['group_id'] for r in v021_records}

    # Consolidate human-verified positive & rejected decisions by raw_video_id
    human_pos_by_vid: dict[str, dict] = {}
    human_rejected_vids: set[str] = set()
    for d in review_decisions:
        rvid = d.get('raw_video_id') or d['video']
        q = q_by_vid.get(d['video'], {})
        if d['status'] == 'verified_positive':
            human_pos_by_vid[rvid] = {
                'video_id': rvid,
                'track_ids': sorted(int(x) for x in d['track_ids']),
                'actual_impact_frame': int(d['actual_impact_frame']),
                'actual_impact_timestamp_s': float(d['actual_impact_timestamp_s']),
                'original_onset_frame': int(d['original_onset_frame']),
                'impact_frame_adjusted': bool(d.get('impact_frame_adjusted')),
                'pseudo_label_pair': d.get('pseudo_label_pair'),
                'pseudo_label_match': d.get('pseudo_label_match'),
                'camera_group': group_by_vid.get(rvid) or d.get('camera_group') or q.get('source_group') or f'provisional_by_source_video:{rvid}',
                'review_group': q.get('review_group', 'unknown'),
            }
        elif d['status'] == 'rejected':
            human_rejected_vids.add(rvid)

    # Also include historical 7 gold events from v021 (provenance ground_truth / manually_verified)
    hist_gold_by_vid: dict[str, dict] = {}
    for r in v021_records:
        if r['label'] == 1 and r.get('label_provenance') != 'pseudo_label':
            hist_gold_by_vid[r['video_id']] = {
                'video_id': r['video_id'],
                'track_ids': sorted(int(x) for x in r['track_ids']),
                'actual_impact_frame': int(r['label_frame_interval'][0]),
                'camera_group': r['group_id'],
            }

    # Filter v021 records:
    # 1. Remove old pseudo_label positive windows for videos that now have human_pos_by_vid OR were rejected in Group A
    # 2. Filter weak_same_source_negative windows that collide with human-corrected actual_impact_frame or rejected detector videos
    kept_records = []
    removed_log = Counter()
    for r in v021_records:
        vid = r['video_id']
        if r['label'] == 1 and r.get('label_provenance') == 'pseudo_label':
            if vid in human_pos_by_vid:
                removed_log['replaced_pseudo_with_human_gold'] += 1
                continue
            if vid in human_rejected_vids:
                removed_log['removed_rejected_pseudo_label'] += 1
                continue
        if r['label'] == 0 and r.get('label_provenance') == 'weak_same_source_negative':
            if vid in human_rejected_vids:
                removed_log['removed_weak_ss_from_rejected_video'] += 1
                continue
            if vid in human_pos_by_vid:
                hp = human_pos_by_vid[vid]
                # Check if negative window falls near human-corrected impact frame or touches verified tracks
                if abs(int(r['frame']) - hp['actual_impact_frame']) <= 20:
                    removed_log['removed_weak_ss_near_human_actual_impact'] += 1
                    continue
                if set(r['track_ids']) & set(hp['track_ids']):
                    removed_log['removed_weak_ss_touching_verified_pair'] += 1
                    continue
        kept_records.append(r)

    # Assign splits for any newly recovered human_pos videos whose group_id wasn't in v021
    new_groups = [hp['camera_group'] for hp in human_pos_by_vid.values() if hp['camera_group'] not in group_to_split]
    if new_groups:
        assigned_new = _assign_group_splits(new_groups)
        group_to_split.update(assigned_new)

    # Rebuild positive windows for all 44 newly human-verified gold videos
    new_gold_records = []
    gold_rebuild_stats = Counter()
    for vid, hp in sorted(human_pos_by_vid.items()):
        sig_p = sig_paths.get(vid)
        if not sig_p or not sig_p.is_file():
            gold_rebuild_stats['missing_signal_cache'] += 1
            continue
        rows = [json.loads(line) for line in sig_p.open(encoding='utf-8')]
        wins = extract_pair_windows(vid, rows, hp['track_ids'], {hp['actual_impact_frame']}, window_frames=8)
        if not wins:
            gold_rebuild_stats['no_window_extracted'] += 1
            continue
        gold_rebuild_stats['rebuilt_events'] += 1
        split = group_to_split[hp['camera_group']]
        for w in wins:
            t0_agg = aggregate_window_features(w['features'], w['observation_mask'], w.get('window_pts_s'))
            new_gold_records.append({
                'split': split,
                'label': 1,
                'label_status': 'verified',
                'label_provenance': 'human_verified_gold',
                'label_source': 'blind_visual_review_batch_v1',
                'group_id': hp['camera_group'],
                'video_id': vid,
                'camera_id': hp['camera_group'],
                'source_event_id': vid,
                'source_dataset': 'ACCIDENT v9',
                'track_ids': hp['track_ids'],
                'scenario': 'human_verified_collision',
                'frame': w['frame'],
                'label_frame_interval': [hp['actual_impact_frame'], hp['actual_impact_frame']],
                'original_onset_frame': hp['original_onset_frame'],
                'impact_frame_adjusted': hp['impact_frame_adjusted'],
                'pseudo_label_match': hp['pseudo_label_match'],
                'window_frame_indices': w['window_frame_indices'],
                'window_pts_s': w.get('window_pts_s'),
                'observation_mask': w['observation_mask'],
                'features': w['features'],
                't0_aggregate_features': t0_agg,
                'time_aware_features': w.get('time_aware_features'),
                'time_aware_mask': w.get('time_aware_mask'),
                'physical_duration_s': w.get('physical_duration_s'),
            })

    # Phase 3.3: Mine pre-impact hard negatives from ALL 51 gold events (44 new + 7 historical)
    all_gold_for_preimpact = {**hist_gold_by_vid, **human_pos_by_vid}
    pre_impact_records = []
    for vid, ginfo in sorted(all_gold_for_preimpact.items()):
        sig_p = sig_paths.get(vid)
        if not sig_p or not sig_p.is_file():
            continue
        rows = [json.loads(line) for line in sig_p.open(encoding='utf-8')]
        mined = _mine_pre_impact_hard_negatives(
            vid, rows, ginfo['actual_impact_frame'], ginfo['track_ids'], max_per_video=2
        )
        split = group_to_split[ginfo['camera_group']]
        for m in mined:
            nwins = extract_pair_windows(vid, rows, m['track_ids'], {m['frame']}, window_frames=8)
            for nw in nwins:
                if sum(nw['observation_mask']) < 4:
                    continue
                t0_agg = aggregate_window_features(nw['features'], nw['observation_mask'], nw.get('window_pts_s'))
                pre_impact_records.append({
                    'split': split,
                    'label': 0,
                    'label_status': 'verified',
                    'label_provenance': 'pre_impact_hard_negative',
                    'label_source': 'pre_impact_approach_0_6s_to_2_0s',
                    'group_id': ginfo['camera_group'],
                    'video_id': vid,
                    'camera_id': ginfo['camera_group'],
                    'source_event_id': None,
                    'source_dataset': 'CADP' if vid.startswith('CADP') else 'ACCIDENT v9',
                    'track_ids': m['track_ids'],
                    'scenario': m['scenario'],
                    'pre_impact_lead_s': m['lead_s'],
                    'frame': nw['frame'],
                    'label_frame_interval': [0, len(rows) - 1],
                    'window_frame_indices': nw['window_frame_indices'],
                    'window_pts_s': nw.get('window_pts_s'),
                    'observation_mask': nw['observation_mask'],
                    'features': nw['features'],
                    't0_aggregate_features': t0_agg,
                    'time_aware_features': nw.get('time_aware_features'),
                    'time_aware_mask': nw.get('time_aware_mask'),
                    'physical_duration_s': nw.get('physical_duration_s'),
                })

    all_records = kept_records + new_gold_records + pre_impact_records
    balanced_records, rebalance_stats = rebalance_windows_by_event(
        all_records,
        max_pos_per_event=3,
        min_obs_preferred=4,
    )
    split_counts = validate_records(balanced_records, window_frames=8)
    shortcut_diag = run_shortcut_diagnostic(balanced_records)

    # Save new release
    rel_dir = output_path(ROOT, 'data_audit', 'v024_human_verified_preimpact')
    if rel_dir.exists():
        raise FileExistsError(f'Refusing to overwrite existing release: {rel_dir}')

    # Update pair_annotations cleanly with human-verified gold records
    updated_pairs = [p for p in v021_pairs if p['video'] not in human_pos_by_vid and p['video'] not in human_rejected_vids]
    for vid, hp in sorted(human_pos_by_vid.items()):
        updated_pairs.append({
            'video': vid,
            'dataset': 'ACCIDENT v9',
            'label': 1,
            'status': 'verified_positive',
            'label_provenance': 'human_verified_gold',
            'track_ids': hp['track_ids'],
            'reviewed_frames': [hp['actual_impact_frame'], hp['actual_impact_frame']],
            'impact_frame': hp['actual_impact_frame'],
            'impact_timestamp_s': hp['actual_impact_timestamp_s'],
            'original_onset_frame': hp['original_onset_frame'],
            'impact_frame_adjusted': hp['impact_frame_adjusted'],
            'camera_group': hp['camera_group'],
            'event_id': vid,
            'source_group': hp['camera_group'],
            'review_basis': 'blind_visual_review_batch_v1',
        })

    bundle = {
        'schema_version': 'pair-temporal-dataset-v2',
        'release_version': 'v024_human_verified_preimpact',
        'window_frames': 8,
        'feature_names': list(FEATURE_NAMES),
        't0_aggregate_feature_names': list(T0_AGG_FEATURE_NAMES),
        'records': balanced_records,
        'pair_annotations': updated_pairs,
        'review_queue': [],
        'can_train_pilot': True,
        'readiness_blockers': [],
        'pending_failure_reasons': {},
        'readiness': {
            'can_train': True,
            'gold_events': len({r['source_event_id'] for r in balanced_records if r['label'] == 1 and r['label_provenance'] != 'pseudo_label'}),
            'blockers': [],
        },
        'counts': {
            'split_counts': split_counts,
            'provenance_counts': dict(Counter(r['label_provenance'] for r in balanced_records)),
            'train_provenance': dict(Counter(r['label_provenance'] for r in balanced_records if r['split'] == 'train')),
            'val_provenance': dict(Counter(r['label_provenance'] for r in balanced_records if r['split'] == 'val')),
            'gold_events_total': len({r['source_event_id'] for r in balanced_records if r['label'] == 1 and r['label_provenance'] != 'pseudo_label'}),
            'pseudo_events_total': len({r['source_event_id'] for r in balanced_records if r['label'] == 1 and r['label_provenance'] == 'pseudo_label'}),
            'pre_impact_hard_negatives_total': len(pre_impact_records),
            'removed_from_v021': dict(removed_log),
            'gold_rebuild_stats': dict(gold_rebuild_stats),
        },
        'rebalance_stats': rebalance_stats,
        'shortcut_diagnostic': shortcut_diag,
    }
    save_dataset_release(ROOT, rel_dir, bundle)
    (rel_dir / 'pre_impact_hard_negatives.json').write_text(
        json.dumps({'count': len(pre_impact_records), 'records': pre_impact_records}, indent=2, ensure_ascii=False),
        encoding='utf-8',
    )
    print(json.dumps({
        'release_dir': str(rel_dir.relative_to(ROOT)).replace('\\', '/'),
        'counts': bundle['counts'],
        'shortcut_val_pr_auc': shortcut_diag['val_pr_auc'],
        'shortcut_at_prev': shortcut_diag['at_prevalence_threshold'],
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
