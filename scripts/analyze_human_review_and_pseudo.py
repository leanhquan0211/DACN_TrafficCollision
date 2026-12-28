"""Phase 1 & 2: Ingest human review results, verify track existence, and quantify pseudo-label quality."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.storage_paths import output_path


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _resolve_sig(item: dict) -> Path:
    if item.get('signal_rel_path'):
        return ROOT / item['signal_rel_path']
    return ROOT / 'outputs/system_evidence' / item['run'] / 'signals.jsonl'


def main() -> None:
    review_path = ROOT / 'data/reviews/b2_pair_visual_review_batch_v1.json'
    queue_path = ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready/centralized_review_queue.json'
    hist_v2_path = ROOT / 'data/reviews/b2_pair_visual_review_v2.json'

    decisions = json.loads(review_path.read_text(encoding='utf-8'))['decisions']
    queue = json.loads(queue_path.read_text(encoding='utf-8'))
    hist_v2 = json.loads(hist_v2_path.read_text(encoding='utf-8'))['decisions']

    q_by_vid = {q['video']: q for q in queue}
    d_by_vid = {d['video']: d for d in decisions}

    unreviewed = [q for q in queue if q['video'] not in d_by_vid]
    extra_not_in_queue = [d for d in decisions if d['video'] not in q_by_vid]

    # Verify each decision against signals.jsonl at actual_impact_frame
    verified_track_checks = []
    missing_tracks_cases = []
    group_breakdown = defaultdict(Counter)

    for d in decisions:
        vid = d['video']
        q = q_by_vid.get(vid, {})
        rg = q.get('review_group', 'unknown')
        group_breakdown[rg][d['status']] += 1
        if d.get('failure_reason'):
            group_breakdown[rg][f"reason:{d['failure_reason']}"] += 1

        if d['status'] == 'verified_positive' and q:
            sig_path = _resolve_sig(q)
            act_f = int(d.get('actual_impact_frame', q['onset']))
            orig_f = int(d.get('original_onset_frame', q['onset']))
            tids = sorted(int(x) for x in d['track_ids'])
            obs_ids = set()
            has_cand_at_act = False
            has_cand_at_orig = False
            if sig_path.is_file():
                rows = [json.loads(line) for line in sig_path.open(encoding='utf-8')]
                if 0 <= act_f < len(rows):
                    obs_ids = {int(t['track_id']) for t in rows[act_f]['b2_details']['tracks'] if t.get('observed', True)}
                    has_cand_at_act = any(sorted(c['track_ids']) == tids for c in rows[act_f]['b2_details']['candidates'])
                if 0 <= orig_f < len(rows):
                    has_cand_at_orig = any(sorted(c['track_ids']) == tids for c in rows[orig_f]['b2_details']['candidates'])
            both_obs = tids[0] in obs_ids and tids[1] in obs_ids
            rec_info = {
                'video': vid,
                'review_group': rg,
                'batch': q.get('batch'),
                'verified_pair': tids,
                'pseudo_label_pair': d.get('pseudo_label_pair'),
                'pseudo_label_match': d.get('pseudo_label_match'),
                'original_onset': orig_f,
                'actual_impact': act_f,
                'delta_frames': act_f - orig_f,
                'both_tracks_observed_at_actual': both_obs,
                'has_b2_candidate_at_actual': has_cand_at_act,
                'has_b2_candidate_at_original': has_cand_at_orig,
            }
            verified_track_checks.append(rec_info)
            if not both_obs:
                missing_tracks_cases.append(rec_info)

    # Phase 2: Pseudo-label quality on Group A (stratified accepted pseudo-labels)
    group_a_items = [q for q in queue if q['review_group'] == 'A_positive_pseudo_stratified']
    group_a_reviewed = [d_by_vid[q['video']] for q in group_a_items if q['video'] in d_by_vid]
    ga_exact = sum(1 for d in group_a_reviewed if d['status'] == 'verified_positive' and d.get('pseudo_label_match') is True)
    ga_pair_mismatch = sum(1 for d in group_a_reviewed if d['status'] == 'verified_positive' and d.get('pseudo_label_match') is False)
    ga_rejected = sum(1 for d in group_a_reviewed if d['status'] == 'rejected')
    ga_uncertain = sum(1 for d in group_a_reviewed if d['status'] == 'uncertain')
    ga_ts_exact = sum(1 for d in group_a_reviewed if d['status'] == 'verified_positive' and not d.get('impact_frame_adjusted'))
    ga_ts_adj = sum(1 for d in group_a_reviewed if d['status'] == 'verified_positive' and d.get('impact_frame_adjusted'))

    # Breakdown by batch, accident_type, day_time, quality
    by_batch = defaultdict(Counter)
    by_type = defaultdict(Counter)
    by_daytime = defaultdict(Counter)
    by_quality = defaultdict(Counter)
    for q in group_a_items:
        d = d_by_vid.get(q['video'])
        if not d:
            continue
        outcome = (
            'exact_match' if (d['status'] == 'verified_positive' and d.get('pseudo_label_match'))
            else ('pair_mismatch' if d['status'] == 'verified_positive' else d['status'])
        )
        for bucket, key in [
            (by_batch, q.get('batch', 'unknown')),
            (by_type, q.get('accident_type', 'unknown')),
            (by_daytime, q.get('day_time', 'unknown')),
            (by_quality, q.get('quality', 'unknown')),
        ]:
            bucket[key]['total'] += 1
            bucket[key][outcome] += 1
            if d.get('impact_frame_adjusted'):
                bucket[key]['timestamp_adjusted'] += 1

    # Group B (near-onset +/-2 & uncertain)
    group_b_items = [q for q in queue if q['review_group'] == 'B_near_onset_and_uncertain']
    group_b_reviewed = [d_by_vid[q['video']] for q in group_b_items if q['video'] in d_by_vid]

    # Group C (hard & same-source negatives)
    group_c_items = [q for q in queue if q['review_group'] == 'C_hard_and_same_source_negatives']
    group_c_reviewed = [d_by_vid[q['video']] for q in group_c_items if q['video'] in d_by_vid]

    out_dir = output_path(ROOT, 'data_audit', 'v022_human_review_audit')
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        'schema_version': 'human-review-ingestion-v1',
        'phase_1_ingestion': {
            'centralized_queue_total': len(queue),
            'legacy_ui_78_explanation': 'Before the UI fix, serve_pair_review.py merged 14 additional v011 pseudo_label entries from pair_annotations.json into the 64-item centralized_review_queue.json (64 + 14 = 78). Fixed in serve_pair_review.py.',
            'reviewed_count': len(decisions),
            'unreviewed_count': len(unreviewed),
            'unreviewed_videos': [{'video': q['video'], 'review_group': q['review_group'], 'priority': q['priority']} for q in unreviewed],
            'extra_not_in_queue_count': len(extra_not_in_queue),
            'status_counts': dict(Counter(d['status'] for d in decisions)),
            'failure_reason_counts': dict(Counter(d.get('failure_reason') for d in decisions if d.get('failure_reason'))),
            'impact_frame_adjusted_count': sum(1 for d in decisions if d.get('impact_frame_adjusted')),
            'notes_non_empty_count': sum(1 for d in decisions if d.get('notes')),
            'group_breakdown': {k: dict(v) for k, v in group_breakdown.items()},
            'verified_positive_total': len(verified_track_checks),
            'verified_positive_both_tracks_observed_at_actual': sum(1 for x in verified_track_checks if x['both_tracks_observed_at_actual']),
            'verified_positive_missing_track_at_actual': missing_tracks_cases,
            'verified_positive_has_b2_candidate_at_actual': sum(1 for x in verified_track_checks if x['has_b2_candidate_at_actual']),
            'verified_positive_has_b2_candidate_at_original': sum(1 for x in verified_track_checks if x['has_b2_candidate_at_original']),
            'historical_gold_v2_count': len([d for d in hist_v2 if d['status'] == 'verified']),
        },
        'phase_2_pseudo_label_quality': {
            'sampling_note': 'Group A (n=28) is a stratified sample across local_v011 (8), kaggle_batch_1 (12), and kaggle_batch_2 (8). Group B (n=18) is a targeted hard/uncertain set and is reported separately.',
            'group_a_stratified_accepted': {
                'total_reviewed': len(group_a_reviewed),
                'exact_pair_match': ga_exact,
                'pair_mismatch_corrected_by_human': ga_pair_mismatch,
                'rejected_detector_or_invalid': ga_rejected,
                'uncertain': ga_uncertain,
                'pair_precision': round(ga_exact / max(1, len(group_a_reviewed)), 4),
                'pair_precision_wilson_95ci': _wilson_ci(ga_exact, len(group_a_reviewed)),
                'collision_video_valid_rate': round((ga_exact + ga_pair_mismatch) / max(1, len(group_a_reviewed)), 4),
                'timestamp_exact_among_verified_pos': ga_ts_exact,
                'timestamp_adjusted_among_verified_pos': ga_ts_adj,
            },
            'group_b_targeted_uncertain_and_near_onset': {
                'total_reviewed': len(group_b_reviewed),
                'verified_positive_recovered': sum(1 for d in group_b_reviewed if d['status'] == 'verified_positive'),
                'rejected': sum(1 for d in group_b_reviewed if d['status'] == 'rejected'),
                'failure_reasons': dict(Counter(d.get('failure_reason') for d in group_b_reviewed if d.get('failure_reason'))),
            },
            'group_c_negatives': {
                'total_in_queue': len(group_c_items),
                'total_reviewed': len(group_c_reviewed),
                'unreviewed_count': len(group_c_items) - len(group_c_reviewed),
                'verified_negative': sum(1 for d in group_c_reviewed if d['status'] == 'verified_negative'),
                'verified_positive_false_negative_found': sum(1 for d in group_c_reviewed if d['status'] == 'verified_positive'),
                'rejected': sum(1 for d in group_c_reviewed if d['status'] == 'rejected'),
            },
            'group_a_by_batch': {k: dict(v) for k, v in by_batch.items()},
            'group_a_by_accident_type': {k: dict(v) for k, v in by_type.items()},
            'group_a_by_day_time': {k: dict(v) for k, v in by_daytime.items()},
            'group_a_by_quality': {k: dict(v) for k, v in by_quality.items()},
        },
        'verified_positive_details': verified_track_checks,
    }

    (out_dir / 'human_review_audit_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({
        'phase_1': {k: v for k, v in report['phase_1_ingestion'].items() if k != 'unreviewed_videos'},
        'unreviewed_videos': report['phase_1_ingestion']['unreviewed_videos'],
        'phase_2_group_a': report['phase_2_pseudo_label_quality']['group_a_stratified_accepted'],
        'phase_2_group_b': report['phase_2_pseudo_label_quality']['group_b_targeted_uncertain_and_near_onset'],
        'phase_2_group_c': report['phase_2_pseudo_label_quality']['group_c_negatives'],
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
