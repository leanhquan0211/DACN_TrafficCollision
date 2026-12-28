"""P0 Phase 1 & 3: Reconcile 9 same-source negative reviews, 23 timestamp adjustments, and Common Dev Splits."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.expanded_event_evaluator import REFERENCE_ROLES
from src.storage_paths import output_path


def main() -> None:
    v021_recs = json.loads((ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready/temporal_data.json').read_text(encoding='utf-8'))['records']
    v023_recs = json.loads((ROOT / 'outputs/data_audits/v023_human_verified_release/temporal_data.json').read_text(encoding='utf-8'))['records']
    v024_recs = json.loads((ROOT / 'outputs/data_audits/v024_human_verified_preimpact/temporal_data.json').read_text(encoding='utf-8'))['records']

    queue = json.loads((ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready/centralized_review_queue.json').read_text(encoding='utf-8'))
    q_by_vid = {q['video']: q for q in queue}
    decisions = json.loads((ROOT / 'data/reviews/b2_pair_visual_review_batch_v1.json').read_text(encoding='utf-8'))['decisions']
    d_by_vid = {d['video']: d for d in decisions}

    # 1. Detailed audit of the 9 same-source negative samples + 2 hard-negative rejects
    group_c_audit = []
    for q in queue:
        if q['review_group'] != 'C_hard_and_same_source_negatives':
            continue
        d = d_by_vid.get(q['video'])
        if not d:
            continue
        neg_pair = sorted(int(x) for x in q['track_ids'])
        act_pair = sorted(int(x) for x in d.get('track_ids', []))
        win_start, win_end = q.get('window_start_frame', q['onset']), q.get('window_end_frame', q['onset'])
        act_f = int(d['actual_impact_frame'])
        dist_frames = 0 if win_start <= act_f <= win_end else min(abs(act_f - win_start), abs(act_f - win_end))
        shared_tracks = sorted(set(neg_pair) & set(act_pair)) if d['status'] == 'verified_positive' else []
        # Determine independent validity of original negative window
        if q['priority'] == 'group_c_hard_negative':
            orig_neg_status = 'uncolliding_confirmed_by_reject_note' if d['status'] == 'rejected' else 'needs_recheck'
        else:
            if d['status'] == 'rejected':
                orig_neg_status = 'excluded_detector_failure'
            elif dist_frames >= 20 and not shared_tracks:
                orig_neg_status = 'valid_non_colliding_window_separate_from_event'
            elif shared_tracks and dist_frames < 30:
                orig_neg_status = 'unsafe_touches_colliding_track_near_event'
            else:
                orig_neg_status = 'weak_keep_with_caution_shares_track_far_in_time' if shared_tracks else 'valid_non_colliding_window_separate_from_event'
        group_c_audit.append({
            'queue_id': q['video'],
            'raw_video_id': q.get('raw_video_id', q['video']),
            'priority': q['priority'],
            'orig_neg_pair': neg_pair,
            'orig_neg_window_frames': [win_start, win_end],
            'orig_neg_window_s': [q.get('window_start_s'), q.get('window_end_s')],
            'human_status': d['status'],
            'human_failure_reason': d.get('failure_reason'),
            'human_verified_pair': act_pair,
            'human_actual_impact_frame': act_f,
            'human_actual_impact_s': d.get('actual_impact_timestamp_s'),
            'frame_distance_neg_win_to_actual_impact': dist_frames,
            'shared_track_ids': shared_tracks,
            'independent_neg_window_assessment': orig_neg_status,
        })

    # 2. Audit all 23 timestamp adjustments
    ts_adjustments = []
    for d in decisions:
        if d.get('impact_frame_adjusted'):
            df = int(d['actual_impact_frame']) - int(d['original_onset_frame'])
            ds = round(float(d['actual_impact_timestamp_s']) - float(d['original_impact_timestamp_s']), 3)
            ts_adjustments.append({
                'video': d['video'],
                'raw_video_id': d.get('raw_video_id', d['video']),
                'orig_frame': d['original_onset_frame'],
                'actual_frame': d['actual_impact_frame'],
                'delta_frames': df,
                'delta_seconds': ds,
            })

    # 3. Reconcile splits across v021, v023, v024, and v011 75 held-out videos
    def _split_sets(recs):
        return (
            {r['group_id'] for r in recs if r['split'] == 'train'},
            {r['group_id'] for r in recs if r['split'] == 'val'},
            {r['video_id'] for r in recs if r['split'] == 'train'},
            {r['video_id'] for r in recs if r['split'] == 'val'},
        )

    g_tr21, g_va21, v_tr21, v_va21 = _split_sets(v021_recs)
    g_tr24, g_va24, v_tr24, v_va24 = _split_sets(v024_recs)

    v011 = json.loads((output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json').read_text(encoding='utf-8'))
    v011_scored = [
        v for v in v011['videos']
        if not (v.get('duplicate_of') or v.get('role') in REFERENCE_ROLES or v.get('scoring_note'))
    ]
    v011_75_heldout = [v for v in v011_scored if v['id'] not in v_tr21]
    overlap_75_with_v024_train = [v['id'] for v in v011_75_heldout if v['id'] in v_tr24]
    common_dev_videos = [v for v in v011_scored if v['id'] not in (v_tr21 | v_tr24)]

    # Common pair-level validation groups = val groups present in BOTH v021 val AND v024 val (and not in any train!)
    common_val_groups = sorted((g_va21 & g_va24) - (g_tr21 | g_tr24))
    all_val_groups_v024 = sorted(g_va24 - (g_tr21 | g_tr24))

    out_dir = output_path(ROOT, 'data_audit', 'v025_common_dev_benchmark')
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        'schema_version': 'common-dev-benchmark-v1',
        'group_c_negative_audit': {
            'summary': dict(Counter(x['independent_neg_window_assessment'] for x in group_c_audit)),
            'items': group_c_audit,
        },
        'timestamp_adjustments_23_cases': {
            'count': len(ts_adjustments),
            'mean_abs_delta_frames': round(sum(abs(x['delta_frames']) for x in ts_adjustments) / max(1, len(ts_adjustments)), 2),
            'mean_abs_delta_s': round(sum(abs(x['delta_seconds']) for x in ts_adjustments) / max(1, len(ts_adjustments)), 3),
            'cases': ts_adjustments,
        },
        'split_reconciliation': {
            'v021_train_groups': len(g_tr21),
            'v021_val_groups': len(g_va21),
            'v024_train_groups': len(g_tr24),
            'v024_val_groups': len(g_va24),
            'train_group_diff_v024_minus_v021': sorted(g_tr24 - g_tr21),
            'val_group_diff_v024_minus_v021': sorted(g_va24 - g_va21),
            'v011_75_heldout_count': len(v011_75_heldout),
            'overlap_75_with_v024_train': overlap_75_with_v024_train,
            'strict_common_dev_videos_count': len(common_dev_videos),
            'strict_common_dev_pos': sum(1 for v in common_dev_videos if v['label'] != 'negative'),
            'strict_common_dev_neg': sum(1 for v in common_dev_videos if v['label'] == 'negative'),
            'common_pair_val_groups_count': len(common_val_groups),
            'v024_clean_val_groups_count': len(all_val_groups_v024),
            'b0_exposure_note': 'v011 ACCIDENT videos share sources with B0 training; evaluation on common_dev_videos is development comparison, not independent test.',
        },
        'common_dev_video_ids': [v['id'] for v in common_dev_videos],
        'common_pair_val_groups': common_val_groups,
    }
    (out_dir / 'reconciliation_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({
        'group_c_summary': report['group_c_negative_audit']['summary'],
        'ts_adjustments': {'count': len(ts_adjustments), 'mean_abs_df': report['timestamp_adjustments_23_cases']['mean_abs_delta_frames'], 'mean_abs_ds': report['timestamp_adjustments_23_cases']['mean_abs_delta_s']},
        'split_reconciliation': report['split_reconciliation'],
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
