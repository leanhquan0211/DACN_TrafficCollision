"""Pair & Temporal Dataset builder and PyTorch loader for T0 (MLP) and B3 (GRU).

Reuses existing detection/tracking caches (`signals.jsonl`), pair visual reviews,
B2 false-alert logs, and `src/temporal_verifiers.py` / `src/temporal_training.py`
contracts without regenerating caches or leaking future/impact information.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from src.data_preparation import sha256_file
from src.motion_features import _iou
from src.pseudo_label_pairs import pseudo_label_event, render_spot_check_sheet
from src.temporal_diagnostics import rebalance_windows_by_event, run_shortcut_diagnostic
from src.temporal_training import make_examples, validate_records
from src.temporal_verifiers import CausalWindows, FEATURE_NAMES, TrainScaler
from src.time_aware_windows import TimeAwareCausalWindows, TIME_AWARE_FEATURE_NAMES

NUMERIC_FEATURE_COUNT = 13
FEATURE_VALIDITY_MASK = {1: 15, 3: 13, 4: 14, 5: 16, 6: 17, 7: 18, 8: 19}
T0_AGG_STATS = ('last', 'mean', 'min', 'max', 'delta')
T0_AGG_FEATURE_NAMES = tuple(
    [f'{name}_{stat}' for name in FEATURE_NAMES[:NUMERIC_FEATURE_COUNT] for stat in T0_AGG_STATS]
    + ['valid_obs_ratio', 'window_duration_s']
)


def _source_group(video: dict[str, Any]) -> str:
    vid = video['id']
    ds = video['dataset']
    if ds == 'CADP':
        return 'CADP:001407'
    if ds == 'UA-DETRAC':
        return f'UA-DETRAC:{vid}'
    if ds == 'TAD':
        # Group TAD clips by prefix before frame/clip index where available
        m = re.match(r'^(\d+_acci[-_][a-z]+)', vid)
        return f'TAD:{m.group(1) if m else vid}'
    # ACCIDENT v9: strip trailing _<clip>_<seg> e.g. HSDqCUHuz8Q_0_00 -> HSDqCUHuz8Q
    parts = vid.rsplit('_', 2)
    base = parts[0] if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit() else vid
    return f'ACCIDENT:{base}'


def load_signals_cached(root: Path, video: dict[str, Any]) -> list[dict[str, Any]]:
    """Load and verify signals.jsonl SHA against development report."""
    sig_path = root / 'outputs/system_evidence' / video['run'] / 'signals.jsonl'
    if not sig_path.is_file():
        raise FileNotFoundError(f'Missing cache: {sig_path}')
    if video.get('signal_sha256') and sha256_file(sig_path) != video['signal_sha256']:
        raise ValueError(f'Cache SHA mismatch for {video["id"]}')
    with sig_path.open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != video['count']:
        raise ValueError(f'Frame count mismatch for {video["id"]}: {len(rows)} != {video["count"]}')
    return rows


def _size_scalar(val: float | list[float] | tuple[float, ...]) -> float:
    if isinstance(val, (list, tuple)):
        return math.hypot(float(val[0]), float(val[1]))
    return float(val)


def _synthesize_candidate(
    row: dict[str, Any],
    prev_row: dict[str, Any] | None,
    pair_ids: list[int],
) -> dict[str, Any] | None:
    """Return existing candidate or compute leak-free geometry matching MotionFeatures units."""
    target = sorted(int(x) for x in pair_ids)
    for cand in row['b2_details']['candidates']:
        if sorted(int(x) for x in cand['track_ids']) == target:
            return cand
    tracks = {int(t['track_id']): t for t in row['b2_details']['tracks'] if t.get('observed', True)}
    if target[0] not in tracks or target[1] not in tracks:
        return None
    ta, tb = tracks[target[0]], tracks[target[1]]
    ca, cb = ta['center_norm'], tb['center_norm']
    dx, dy = cb[0] - ca[0], cb[1] - ca[1]
    dist_norm = math.hypot(dx, dy)
    iou_val = _iou(ta['bbox_norm'], tb['bbox_norm'])
    approach = None
    motion_valid = bool(ta.get('velocity_valid') and tb.get('velocity_valid') and dist_norm > 1e-9)
    if motion_valid and ta.get('vx_per_frame') is not None and tb.get('vx_per_frame') is not None:
        rvx = float(tb['vx_per_frame']) - float(ta['vx_per_frame'])
        rvy = float(tb['vy_per_frame']) - float(ta['vy_per_frame'])
        approach = -(dx * rvx + dy * rvy) / dist_norm
    elif prev_row is not None:
        ptracks = {int(t['track_id']): t for t in prev_row['b2_details']['tracks'] if t.get('observed', True)}
        if target[0] in ptracks and target[1] in ptracks:
            pta, ptb = ptracks[target[0]], ptracks[target[1]]
            pca, pcb = pta['center_norm'], ptb['center_norm']
            prev_dist = math.hypot(pcb[0] - pca[0], pcb[1] - pca[1])
            approach = prev_dist - dist_norm
            motion_valid = True
    return {
        'track_ids': target,
        'distance_norm': dist_norm,
        'approach_per_frame': approach,
        'iou': iou_val,
        'motion_valid': motion_valid,
        'synthesized_from_tracks': True,
    }


def extract_pair_windows(
    video_id: str,
    rows: list[dict[str, Any]],
    pair_ids: list[int],
    target_frames: set[int],
    window_frames: int,
) -> list[dict[str, Any]]:
    """Extract strictly causal windows (both 8-frame and time-aware 0.40s) ending at target_frames."""
    if not target_frames:
        return []
    max_frame = max(target_frames)
    cw = CausalWindows(window_frames)
    tw = TimeAwareCausalWindows()
    extracted = []
    target = sorted(int(x) for x in pair_ids)
    for i in range(min(max_frame + 1, len(rows))):
        row = rows[i]
        prev_row = rows[i - 1] if i > 0 else None
        cand = _synthesize_candidate(row, prev_row, target)
        frame_record = {
            'video_id': video_id,
            'frame': i,
            'tracks': row['b2_details']['tracks'],
            'candidates': [cand] if cand is not None else [],
        }
        wins = cw.step(frame_record)
        twins = tw.step(i, float(row['timestamp_s']), frame_record)
        if i in target_frames and wins:
            win = wins[0]
            pts_seq = [
                rows[idx]['timestamp_s'] if idx is not None else None
                for idx in win['window_frame_indices']
            ]
            win['window_pts_s'] = pts_seq
            if twins:
                win['time_aware_features'] = twins[0]['features']
                win['time_aware_mask'] = twins[0]['observation_mask']
                win['physical_duration_s'] = twins[0]['physical_duration_s']
            extracted.append(win)
    return extracted


def aggregate_window_features(
    features: list[list[float]],
    observation_mask: list[int],
    window_pts_s: list[float | None] | None = None,
) -> list[float]:
    """Compute leak-free T0 aggregate motion features from a causal window."""
    t_len = len(features)
    valid_steps = [t for t, m in enumerate(observation_mask) if m == 1]
    agg: list[float] = []
    for f_idx in range(NUMERIC_FEATURE_COUNT):
        mask_idx = FEATURE_VALIDITY_MASK.get(f_idx)
        vals = [
            float(features[t][f_idx])
            for t in valid_steps
            if mask_idx is None or float(features[t][mask_idx]) == 1.0
        ]
        if not vals:
            agg.extend([0.0, 0.0, 0.0, 0.0, 0.0])
        else:
            agg.extend([
                vals[-1],
                sum(vals) / len(vals),
                min(vals),
                max(vals),
                vals[-1] - vals[0],
            ])
    valid_ratio = len(valid_steps) / max(1, t_len)
    duration_s = 0.0
    if window_pts_s and len(valid_steps) >= 2:
        t0 = window_pts_s[valid_steps[0]]
        t1 = window_pts_s[valid_steps[-1]]
        if t0 is not None and t1 is not None:
            duration_s = max(0.0, float(t1) - float(t0))
    agg.extend([valid_ratio, duration_s])
    return agg


def _proposal_candidates(video: dict[str, Any], b2_details: dict[str, Any]) -> list[dict[str, Any]]:
    tracks = {int(t['track_id']): t for t in b2_details['tracks']}
    zone = video.get('author_bbox_norm')
    proposals = []
    for cand in b2_details['candidates']:
        ids = cand['track_ids']
        boxes = [tracks[i]['bbox_norm'] for i in ids if i in tracks]
        if len(boxes) != 2:
            continue
        env = [min(b[j] for b in boxes) if j < 2 else max(b[j] for b in boxes) for j in range(4)]
        proposals.append({
            'track_ids': ids,
            'rule_score': cand.get('rule_score'),
            'distance_norm': cand.get('distance_norm'),
            'iou': cand.get('iou'),
            'overlap_with_impact_region': _iou(env, zone) if zone else None,
            'track_ages': [tracks[i]['track_age'] for i in ids],
        })
    proposals.sort(
        key=lambda p: (p['overlap_with_impact_region'] or 0.0, p['rule_score'] or 0.0),
        reverse=True,
    )
    return proposals[:5]


def _classify_negative_scenario(cand: dict[str, Any], tracks_by_id: dict[int, dict[str, Any]], is_b2_fp: bool) -> str:
    if is_b2_fp:
        return 'b2_false_positive'
    ta, tb = tracks_by_id.get(cand['track_ids'][0], {}), tracks_by_id.get(cand['track_ids'][1], {})
    if min(ta.get('track_age', 99), tb.get('track_age', 99)) <= 4:
        return 'short_or_interrupted_track'
    if (cand.get('iou') or 0.0) >= 0.05:
        return 'perspective_overlap'
    if (cand.get('approach_per_frame') or 0.0) >= 0.02:
        return 'closing_or_crossing'
    if abs(ta.get('direction_change_radians') or 0.0) >= 0.25 or abs(tb.get('direction_change_radians') or 0.0) >= 0.25:
        return 'turning_vehicle'
    return 'close_following'


def _select_hard_negatives_for_video(
    video: dict[str, Any],
    rows: list[dict[str, Any]],
    b2_fp_frames: dict[int, list[list[int]]],
    tad_verified_frames: set[int],
    *,
    max_per_video: int = 12,
    min_frame_gap: int = 20,
) -> list[dict[str, Any]]:
    """Select diverse hard-negative (frame, track_ids) samples with temporal spacing."""
    scored: list[tuple[float, int, list[int], str]] = []
    # 1. Always prioritize B2 false positives on this negative video
    for frame_idx, pair_list in b2_fp_frames.items():
        for pair_ids in pair_list:
            scored.append((100.0, frame_idx, sorted(int(x) for x in pair_ids), 'b2_false_positive'))

    # 2. Scan candidates for hard-negative interactions
    for frame_idx, row in enumerate(rows):
        b2 = row['b2_details']
        if not b2['candidates']:
            continue
        tracks_by_id = {int(t['track_id']): t for t in b2['tracks']}
        is_tad_verified = frame_idx in tad_verified_frames
        for cand in b2['candidates']:
            ids = sorted(int(x) for x in cand['track_ids'])
            iou_v = float(cand.get('iou') or 0.0)
            dist_v = float(cand.get('distance_norm') or 9.9)
            app_v = float(cand.get('approach_per_frame') or 0.0)
            ta, tb = tracks_by_id.get(ids[0], {}), tracks_by_id.get(ids[1], {})
            short_age = min(ta.get('track_age', 99), tb.get('track_age', 99)) <= 4
            # Hardness score: prioritize close/overlapping/approaching/short-track or TAD verified frames
            if dist_v > 1.5 and iou_v < 0.01 and not is_tad_verified:
                continue
            score = (
                (20.0 if is_tad_verified else 0.0)
                + iou_v * 15.0
                + max(0.0, 1.5 - dist_v) * 4.0
                + max(0.0, app_v) * 20.0
                + (2.5 if short_age else 0.0)
            )
            scenario = _classify_negative_scenario(cand, tracks_by_id, is_b2_fp=False)
            scored.append((score, frame_idx, ids, scenario))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected: list[dict[str, Any]] = []
    last_frame_by_pair: dict[tuple[int, int], int] = {}
    scenario_counts: Counter[str] = Counter()

    for score, frame_idx, ids, scenario in scored:
        if len(selected) >= max_per_video:
            break
        key = (ids[0], ids[1])
        prev_f = last_frame_by_pair.get(key)
        if prev_f is not None and abs(frame_idx - prev_f) < min_frame_gap and scenario != 'b2_false_positive':
            continue
        # Encourage scenario diversity after B2 FPs
        if scenario != 'b2_false_positive' and scenario_counts[scenario] >= 4 and len(scored) > max_per_video:
            continue
        last_frame_by_pair[key] = frame_idx
        scenario_counts[scenario] += 1
        selected.append({
            'frame': frame_idx,
            'track_ids': ids,
            'scenario': scenario,
            'hardness_score': round(score, 4),
        })
    return selected


def _assign_group_splits(groups: list[str], val_fraction: float = 0.25) -> dict[str, str]:
    """Deterministic group split by sorted SHA256 digest of group name."""
    unique = sorted(set(groups))
    if len(unique) < 2:
        raise ValueError(f'Need >= 2 independent groups for train/val split, got {len(unique)}')
    ordered = sorted(unique, key=lambda g: hashlib.sha256(g.encode('utf-8')).hexdigest())
    n_val = max(1, round(len(ordered) * val_fraction))
    if n_val >= len(ordered):
        n_val = len(ordered) - 1
    val_set = set(ordered[:n_val])
    return {g: ('val' if g in val_set else 'train') for g in unique}


def build_dataset_release(
    root: Path,
    *,
    report_path: Path | None = None,
    review_paths: list[Path] | None = None,
    false_alerts_path: Path | None = None,
    tad_review_path: Path | None = None,
    window_frames: int = 8,
    max_neg_per_video: int = 12,
    include_pseudo_labels: bool = False,
    balance_events: bool = False,
    max_pos_per_event: int = 3,
    min_obs_preferred: int = 4,
) -> dict[str, Any]:
    """Build complete Pair & Temporal Dataset release dict from existing caches and reviews."""
    root = root.resolve()
    report_p = report_path or (root / 'outputs/shared_evaluations/v011_development_batch/development_report.json')
    report = json.loads(report_p.read_text(encoding='utf-8'))

    rev_files = review_paths or [root / 'data/reviews/b2_pair_visual_review_v2.json']
    batch_rev = root / 'data/reviews/b2_pair_visual_review_batch_v1.json'
    if review_paths is None and batch_rev.is_file():
        rev_files.append(batch_rev)

    reviews_by_video: dict[str, dict[str, Any]] = {}
    for rf in rev_files:
        if rf.is_file():
            data = json.loads(rf.read_text(encoding='utf-8'))
            for d in data.get('decisions', []):
                reviews_by_video[d['video']] = d

    fa_p = false_alerts_path or (root / 'outputs/shared_evaluations/v008_development_batch/false_alert_details.json')
    fa_by_video: dict[str, dict[int, list[list[int]]]] = defaultdict(lambda: defaultdict(list))
    if fa_p.is_file():
        for item in json.loads(fa_p.read_text(encoding='utf-8')):
            if item.get('method') == 'B2':
                for p in item.get('pairs', []):
                    fa_by_video[item['video']][int(item['frame'])].append(p['track_ids'])

    tad_p = tad_review_path or (root / 'data/reviews/tad_hard_negative_visual_v1.json')
    tad_verified_by_video: dict[str, set[int]] = defaultdict(set)
    tad_cam_by_video: dict[str, str] = {}
    if tad_p.is_file():
        for key, dec in json.loads(tad_p.read_text(encoding='utf-8')).get('decisions', {}).items():
            m = re.match(r'^(.+)_f(\d+)$', key)
            if m:
                vid, fidx = m.group(1), int(m.group(2))
                if dec.get('camera_group'):
                    tad_cam_by_video[vid] = dec['camera_group']
                if dec.get('review_status') == 'verified_negative':
                    tad_verified_by_video[vid].add(fidx)

    pair_annotations: list[dict[str, Any]] = []
    review_queue: list[dict[str, Any]] = []
    pos_candidates_for_records: list[dict[str, Any]] = []
    neg_candidates_for_records: list[dict[str, Any]] = []
    total_source_frames = 0
    failure_reasons: Counter[str] = Counter()
    pseudo_labeled_items: list[dict[str, Any]] = []
    video_meta_by_id: dict[str, dict[str, Any]] = {}

    for video in report['videos']:
        vid = video['id']
        video_meta_by_id[vid] = video
        total_source_frames += int(video['count'])
        rows = load_signals_cached(root, video)

        if video['label'] != 'negative':
            onset = int(video['onset'])
            end = int(video['end']) if video.get('end') is not None else onset
            rev = reviews_by_video.get(vid)
            b2_onset = rows[onset]['b2_details']
            proposals = _proposal_candidates(video, b2_onset)
            n_tracks = len(b2_onset['tracks'])
            n_cands = len(b2_onset['candidates'])

            is_manual_verified = bool(rev and rev.get('status') == 'verified')
            pseudo_res = None
            if not is_manual_verified and include_pseudo_labels and not (rev and rev.get('status') == 'rejected'):
                cand_res = pseudo_label_event(video, rows)
                if cand_res['status'] == 'pseudo_label':
                    pseudo_res = cand_res
                    pseudo_labeled_items.append(cand_res)

            if is_manual_verified or pseudo_res is not None:
                if is_manual_verified:
                    first, last = rev['reviewed_frames']
                    ids = sorted(int(x) for x in rev['track_ids'])
                    cam_group = rev.get('camera_group') or _source_group(video)
                    provenance = 'ground_truth' if video['dataset'] == 'CADP' else 'manually_verified'
                    basis = rev.get('review_basis', 'visual_pair_review')
                else:
                    first, last = pseudo_res['reviewed_frames']
                    ids = pseudo_res['track_ids']
                    cam_group = _source_group(video)
                    provenance = 'pseudo_label'
                    basis = '4_gate_author_bbox_track_match'
                target_frames = set(range(first, last + 1))
                wins = extract_pair_windows(vid, rows, ids, target_frames, window_frames)
                event_id = video.get('event_id') or _source_group(video)
                pair_annotations.append({
                    'video': vid,
                    'dataset': video['dataset'],
                    'label': 1,
                    'status': 'verified' if is_manual_verified else 'pseudo_label',
                    'label_provenance': provenance,
                    'track_ids': ids,
                    'reviewed_frames': [first, last],
                    'impact_frame': onset,
                    'impact_timestamp_s': rows[onset]['timestamp_s'],
                    'camera_group': cam_group,
                    'event_id': event_id,
                    'source_group': _source_group(video),
                    'review_basis': basis,
                    'windows_extracted': len(wins),
                })
                for w in wins:
                    pos_candidates_for_records.append({
                        'video': video,
                        'window': w,
                        'camera_id': cam_group,
                        'group_id': cam_group,
                        'source_event_id': event_id,
                        'label': 1,
                        'label_provenance': provenance,
                        'label_source': basis,
                        'label_frame_interval': [first, last],
                        'track_ids': ids,
                        'scenario': 'verified_collision' if is_manual_verified else 'pseudo_labeled_collision',
                    })
            else:
                if rev and rev.get('status') == 'uncertain':
                    priority = 'uncertain_reviewed'
                    reason = rev.get('notes', 'Marked uncertain in prior review')
                elif rev and rev.get('status') == 'rejected':
                    priority = 'rejected_candidate_needs_pair'
                    reason = rev.get('notes', 'Suggested candidate rejected; true pair needs review')
                elif n_cands > 0:
                    priority = 'has_candidate_at_onset'
                    reason = 'unreviewed_with_candidate_at_onset'
                elif n_tracks >= 2:
                    priority = 'tracks_present_no_candidate'
                    reason = 'tracks_present_no_b2_candidate_at_onset'
                else:
                    priority = 'insufficient_tracks_at_onset'
                    reason = 'detector_or_tracker_insufficient_tracks_at_onset'
                failure_reasons[priority] += 1
                review_queue.append({
                    'video': vid,
                    'dataset': video['dataset'],
                    'run': video['run'],
                    'path': video['path'],
                    'video_sha256': video['sha256'],
                    'cache_sha256': video['signal_sha256'],
                    'source_group': _source_group(video),
                    'onset': onset,
                    'end': end,
                    'impact_timestamp_s': rows[onset]['timestamp_s'],
                    'author_bbox_norm': video.get('author_bbox_norm'),
                    'priority': priority,
                    'failure_reason': reason,
                    'track_count_at_onset': n_tracks,
                    'candidate_count_at_onset': n_cands,
                    'proposals': proposals,
                    'prior_review': rev,
                })
        else:
            cam_group = tad_cam_by_video.get(vid) or _source_group(video)
            samples = _select_hard_negatives_for_video(
                video,
                rows,
                fa_by_video.get(vid, {}),
                tad_verified_by_video.get(vid, set()),
                max_per_video=max_neg_per_video,
            )
            by_pair: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
            for s in samples:
                by_pair[(s['track_ids'][0], s['track_ids'][1])].append(s)
            for pair_key, items in by_pair.items():
                frames_map = {it['frame']: it['scenario'] for it in items}
                wins = extract_pair_windows(vid, rows, list(pair_key), set(frames_map), window_frames)
                if not wins:
                    continue
                pair_annotations.append({
                    'video': vid,
                    'dataset': video['dataset'],
                    'label': 0,
                    'status': 'verified',
                    'track_ids': list(pair_key),
                    'reviewed_frames': [0, int(video['count']) - 1],
                    'camera_group': cam_group,
                    'event_id': f'neg:{vid}',
                    'source_group': _source_group(video),
                    'scenarios': sorted(set(frames_map.values())),
                    'windows_extracted': len(wins),
                })
                for w in wins:
                    is_verified_neg = (
                        video['dataset'] == 'UA-DETRAC'
                        or w['frame'] in tad_verified_by_video.get(vid, set())
                    )
                    neg_candidates_for_records.append({
                        'video': video,
                        'window': w,
                        'camera_id': cam_group,
                        'group_id': cam_group,
                        'source_event_id': None,
                        'label': 0,
                        'label_provenance': 'verified_negative' if is_verified_neg else 'sampled_negative',
                        'label_source': video.get('label_source', video['dataset']),
                        'label_frame_interval': [0, int(video['count']) - 1],
                        'track_ids': list(pair_key),
                        'scenario': frames_map[w['frame']],
                    })

    pos_splits = _assign_group_splits([c['group_id'] for c in pos_candidates_for_records])
    neg_splits = _assign_group_splits([c['group_id'] for c in neg_candidates_for_records])

    records: list[dict[str, Any]] = []
    for item in [*pos_candidates_for_records, *neg_candidates_for_records]:
        split = pos_splits[item['group_id']] if item['label'] == 1 else neg_splits[item['group_id']]
        win = item['window']
        t0_agg = aggregate_window_features(
            win['features'],
            win['observation_mask'],
            win.get('window_pts_s'),
        )
        records.append({
            'split': split,
            'label': item['label'],
            'label_status': 'verified',
            'label_provenance': item.get('label_provenance', 'ground_truth' if item['label'] == 0 else 'manually_verified'),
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

    rebalance_stats = None
    if balance_events:
        records, rebalance_stats = rebalance_windows_by_event(
            records,
            max_pos_per_event=max_pos_per_event,
            min_obs_preferred=min_obs_preferred,
        )

    split_counts = validate_records(records, window_frames)
    shortcut_report = run_shortcut_diagnostic(records)

    pos_anns = [p for p in pair_annotations if p['label'] == 1]
    neg_anns = [p for p in pair_annotations if p['label'] == 0]
    pos_recs = [r for r in records if r['label'] == 1]
    neg_recs = [r for r in records if r['label'] == 0]

    # Readiness check for T0/B3 pilot
    pos_events = len({p['event_id'] for p in pos_anns})
    pos_cameras = len({p['camera_group'] for p in pos_anns})
    neg_cameras = len({p['camera_group'] for p in neg_anns})
    blockers = []
    if pos_events < 20:
        blockers.append(f'verified_positive_events={pos_events} < 20 (target 20-30 for pilot)')
    if pos_cameras < 5:
        blockers.append(f'verified_positive_cameras={pos_cameras} < 5')
    if neg_cameras < 5:
        blockers.append(f'verified_negative_cameras={neg_cameras} < 5')

    counts = {
        'videos': {
            'positive_verified': len({p['video'] for p in pos_anns}),
            'positive_pending_review': len(review_queue),
            'negative_verified': len({p['video'] for p in neg_anns}),
            'total_source_videos': len(report['videos']),
        },
        'cameras': {
            'positive_verified': pos_cameras,
            'negative_verified': neg_cameras,
            'total_verified': len({p['camera_group'] for p in pair_annotations}),
        },
        'independent_events': {
            'positive_verified': pos_events,
            'positive_pending_review': len({q['source_group'] for q in review_queue}),
            'negative_clips': len({p['video'] for p in neg_anns}),
        },
        'vehicle_pairs': {
            'positive_verified': len(pos_anns),
            'negative_verified': len(neg_anns),
            'total_verified': len(pair_annotations),
        },
        'temporal_windows': {
            'positive': len(pos_recs),
            'negative': len(neg_recs),
            'total': len(records),
            'by_split': split_counts,
        },
        'by_label_provenance': {
            'positive_pairs': dict(Counter(p.get('label_provenance', 'manually_verified') for p in pos_anns)),
            'positive_windows': dict(Counter(c.get('label_provenance', 'manually_verified') for c in pos_candidates_for_records)),
            'negative_windows': dict(Counter(c.get('label_provenance', 'sampled_negative') for c in neg_candidates_for_records)),
            'uncertain_positive_videos': len(review_queue),
        },
        'total_frames': {
            'source_video_frames': total_source_frames,
            'observed_frames_in_windows': sum(sum(r['observation_mask']) for r in records),
        },
    }

    priority_order = {
        'has_candidate_at_onset': 0,
        'uncertain_reviewed': 1,
        'rejected_candidate_needs_pair': 2,
        'tracks_present_no_candidate': 3,
        'insufficient_tracks_at_onset': 4,
    }
    review_queue.sort(key=lambda q: (priority_order.get(q['priority'], 9), q['video']))

    return {
        'counts': counts,
        'can_train_pilot': len(blockers) == 0,
        'readiness_blockers': blockers,
        'pending_failure_reasons': dict(failure_reasons),
        'window_frames': window_frames,
        'feature_names': list(FEATURE_NAMES),
        't0_aggregate_feature_names': list(T0_AGG_FEATURE_NAMES),
        'pair_annotations': pair_annotations,
        'review_queue': review_queue,
        'records': records,
        'shortcut_diagnostic': shortcut_report,
        'rebalance_stats': rebalance_stats,
        'pseudo_labeled_items': pseudo_labeled_items,
        'video_meta_by_id': video_meta_by_id,
    }


def save_dataset_release(root: Path, release_dir: Path, bundle: dict[str, Any]) -> dict[str, Any]:
    """Write reproducible Pair & Temporal Dataset release artifacts to release_dir."""
    release_dir.mkdir(parents=True, exist_ok=True)
    spot_check_info = None
    if bundle.get('pseudo_labeled_items'):
        spot_check_info = render_spot_check_sheet(
            root,
            bundle['pseudo_labeled_items'],
            bundle['video_meta_by_id'],
            release_dir / 'pseudo_label_spot_check.jpg',
        )
    data_path = release_dir / 'temporal_data.json'
    pairs_path = release_dir / 'pair_annotations.json'
    queue_path = release_dir / 'review_queue.json'
    manifest_path = release_dir / 'manifest.json'
    release_meta_path = release_dir / 'release.json'

    data_payload = {
        'window_frames': bundle['window_frames'],
        'feature_names': bundle['feature_names'],
        't0_aggregate_feature_names': bundle['t0_aggregate_feature_names'],
        'records': bundle['records'],
    }
    data_path.write_text(json.dumps(data_payload, ensure_ascii=False), encoding='utf-8')
    pairs_path.write_text(json.dumps(bundle['pair_annotations'], ensure_ascii=False, indent=2), encoding='utf-8')
    queue_path.write_text(json.dumps(bundle['review_queue'], ensure_ascii=False, indent=2), encoding='utf-8')

    # Write CSV summary of review queue for easy inspection
    csv_path = release_dir / 'review_queue.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['video', 'dataset', 'source_group', 'onset', 'priority',
                        'track_count_at_onset', 'candidate_count_at_onset', 'failure_reason'],
        )
        writer.writeheader()
        for q in bundle['review_queue']:
            writer.writerow({k: q.get(k) for k in writer.fieldnames})

    data_sha = sha256_file(data_path)
    manifest = {
        'schema_version': 1,
        'release_name': release_dir.name,
        'window_frames': bundle['window_frames'],
        'counts': bundle['counts'],
        'can_train_pilot': bundle['can_train_pilot'],
        'readiness_blockers': bundle['readiness_blockers'],
        'pending_failure_reasons': bundle['pending_failure_reasons'],
        'shortcut_diagnostic': bundle.get('shortcut_diagnostic'),
        'rebalance_stats': bundle.get('rebalance_stats'),
        'artifacts': {
            'temporal_data': {'path': data_path.name, 'sha256': data_sha},
            'pair_annotations': {'path': pairs_path.name, 'sha256': sha256_file(pairs_path)},
            'review_queue': {'path': queue_path.name, 'sha256': sha256_file(queue_path)},
            'review_queue_csv': {'path': csv_path.name, 'sha256': sha256_file(csv_path)},
            **({'pseudo_label_spot_check': spot_check_info} if spot_check_info and spot_check_info.get('rendered') else {}),
        },
        'leakage_policy': 'group_split_by_camera_and_source_event_validated',
        'causal_policy': 'strictly_causal_windows_no_future_or_impact_timestamp_features',
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')

    # Compatible with scripts/train_temporal_verifier.py --release
    release_meta = {
        'data_sha256': data_sha,
        'feature_names': bundle['feature_names'],
        'can_train': bundle['can_train_pilot'],
        'readiness_blockers': bundle['readiness_blockers'],
        'readiness_evidence': manifest_path.relative_to(root.resolve()).as_posix(),
        'readiness_evidence_sha256': sha256_file(manifest_path),
    }
    release_meta_path.write_text(json.dumps(release_meta, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


class PairTemporalDataset:
    """PyTorch-compatible Dataset for T0 (t0_last / t0_agg) and B3 (b3_gru)."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        split: str,
        mode: str = 'b3_gru',
        scaler: TrainScaler | None = None,
        agg_stats: tuple[list[float], list[float]] | None = None,
    ):
        if mode not in ('b3_gru', 'b3_gru_time_aware', 't0_last', 't0_agg'):
            raise ValueError(f'Unsupported mode: {mode}')
        self.mode = mode
        self.split = split
        self.rows = [r for r in records if r['split'] == split]
        if not self.rows:
            raise ValueError(f'No records found for split={split}')
        if mode in ('b3_gru', 't0_last'):
            if scaler is None:
                sc, examples = make_examples(records)
                self._examples = [e for e in examples if e['split'] == split]
                self.scaler = sc
            else:
                self.scaler = scaler
                self._examples = [
                    {
                        'window': [
                            (scaler.transform(v) if m else [0.0] * len(FEATURE_NAMES)) + [float(m)]
                            for v, m in zip(r['features'], r['observation_mask'])
                        ],
                        'label': int(r['label']),
                        'video_id': r['video_id'],
                        'group_id': r['group_id'],
                        'frame': r['frame'],
                    }
                    for r in self.rows
                ]
        elif mode == 'b3_gru_time_aware':
            self.scaler = None
            dim = len(TIME_AWARE_FEATURE_NAMES)
            if agg_stats is None:
                train_vecs = [
                    v
                    for r in records
                    if r['split'] == 'train' and r.get('time_aware_features')
                    for v, m in zip(r['time_aware_features'], r['time_aware_mask'])
                    if m == 1
                ]
                mean = [sum(row[i] for row in train_vecs) / max(1, len(train_vecs)) for i in range(dim)]
                std = [
                    (sum((row[i] - mean[i]) ** 2 for row in train_vecs) / max(1, len(train_vecs))) ** 0.5 or 1.0
                    for i in range(dim)
                ]
                # Keep binary motion_valid flag (last column) unscaled
                mean[-1], std[-1] = 0.0, 1.0
                self.agg_stats = (mean, std)
            else:
                self.agg_stats = agg_stats
            mean, std = self.agg_stats
            self._examples = []
            for r in self.rows:
                ta_feats = r.get('time_aware_features') or [[0.0] * dim for _ in range(16)]
                ta_mask = r.get('time_aware_mask') or ([0] * 15 + [1])
                win = [
                    ([(float(x) - m) / s for x, m, s in zip(v, mean, std)] if valid else [0.0] * dim) + [float(valid)]
                    for v, valid in zip(ta_feats, ta_mask)
                ]
                self._examples.append({
                    'window': win,
                    'label': int(r['label']),
                    'video_id': r['video_id'],
                    'group_id': r['group_id'],
                    'frame': r['frame'],
                })
        else:
            self.scaler = None
            if agg_stats is None:
                train_rows = [r['t0_aggregate_features'] for r in records if r['split'] == 'train']
                dim = len(T0_AGG_FEATURE_NAMES)
                mean = [sum(row[i] for row in train_rows) / len(train_rows) for i in range(dim)]
                std = [
                    (sum((row[i] - mean[i]) ** 2 for row in train_rows) / len(train_rows)) ** 0.5 or 1.0
                    for i in range(dim)
                ]
                self.agg_stats = (mean, std)
            else:
                self.agg_stats = agg_stats
            mean, std = self.agg_stats
            self._examples = [
                {
                    'agg': [(float(x) - m) / s for x, m, s in zip(r['t0_aggregate_features'], mean, std)],
                    'label': int(r['label']),
                    'video_id': r['video_id'],
                    'group_id': r['group_id'],
                    'frame': r['frame'],
                }
                for r in self.rows
            ]

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, idx: int):
        import torch
        item = self._examples[idx]
        if self.mode in ('b3_gru', 'b3_gru_time_aware'):
            x = torch.tensor(item['window'], dtype=torch.float32)
        elif self.mode == 't0_last':
            x = torch.tensor(item['window'][-1], dtype=torch.float32)
        else:
            x = torch.tensor(item['agg'], dtype=torch.float32)
        y = torch.tensor([item['label']], dtype=torch.float32)
        return x, y


def make_pair_dataloaders(
    data_path: Path,
    *,
    mode: str = 'b3_gru',
    batch_size: int = 32,
):
    """Create train and val PyTorch DataLoaders from a saved temporal_data.json."""
    from torch.utils.data import DataLoader
    payload = json.loads(data_path.read_text(encoding='utf-8'))
    records = payload['records']
    train_ds = PairTemporalDataset(records, split='train', mode=mode)
    val_ds = PairTemporalDataset(
        records,
        split='val',
        mode=mode,
        scaler=train_ds.scaler,
        agg_stats=getattr(train_ds, 'agg_stats', None),
    )
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
    )
