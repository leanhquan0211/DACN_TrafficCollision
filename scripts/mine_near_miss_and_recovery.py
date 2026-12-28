"""P1 Phase 2 & 7: Mine Near-Miss Hard Negatives & Evaluate Controlled Candidate Recovery."""
from __future__ import annotations

from collections import Counter
import itertools
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_human_verified_release import _load_all_signal_paths
from scripts.evaluate_precision import load_video
from src.expanded_event_evaluator import aggregate, score_episode_window
from src.learned_verifier_inference import LearnedVerifierAdapter
from src.pair_event_decision import PairEpisodeDedupTracker
from src.pair_temporal_dataset import aggregate_window_features, extract_pair_windows
from src.storage_paths import output_path
from src.temporal_diagnostics import rebalance_windows_by_event
from src.temporal_training import validate_records


def _iou(a: list[float], b: list[float]) -> float:
    x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = x * y
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def recover_causal_candidates(tracks: list[dict], existing_cands: list[dict]) -> list[dict]:
    """Strictly causal candidate recovery for close/overlapping observed pairs missed by B2 gates."""
    obs = [t for t in tracks if t.get('observed', True) and int(t.get('track_age', 1)) >= 2]
    existing_keys = {tuple(sorted(int(x) for x in c['track_ids'])): c for c in existing_cands}
    recovered = list(existing_cands)

    for a, b in itertools.combinations(obs, 2):
        key = tuple(sorted([int(a['track_id']), int(b['track_id'])]))
        if key in existing_keys:
            continue
        ca, cb = a['center_norm'], b['center_norm']
        dx, dy = cb[0] - ca[0], cb[1] - ca[1]
        dist = math.hypot(dx, dy)
        ov = _iou(a['bbox_norm'], b['bbox_norm'])
        valid_vel = bool(a.get('velocity_valid') and b.get('velocity_valid') and dist > 1e-9)
        app = None
        if valid_vel:
            rvx = float(b['vx_per_frame']) - float(a['vx_per_frame'])
            rvy = float(b['vy_per_frame']) - float(a['vy_per_frame'])
            app = -(dx * rvx + dy * rvy) / dist
        # Controlled recovery: overlapping boxes OR very close approaching pair (dist <= 0.25, app >= 0.005)
        if ov > 0.0 or (dist <= 0.25 and app is not None and app >= 0.005):
            recovered.append({
                'track_ids': list(key),
                'distance_norm': dist,
                'approach_per_frame': app,
                'iou': ov,
                'motion_valid': valid_vel,
                'rule_score': 0.25,
                'recovered_causal': True,
            })
    return recovered[:12]


def main() -> None:
    # 1. Inspect the 18 pre-classifier failures & test Controlled Candidate Recovery
    reconcile = json.loads((ROOT / 'outputs/data_audits/v025_common_dev_benchmark/reconciliation_report.json').read_text(encoding='utf-8'))
    common_ids = set(reconcile['common_dev_video_ids'])
    v011 = json.loads((output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json').read_text(encoding='utf-8'))
    policy = v011['policy']
    common_videos = [v for v in v011['videos'] if v['id'] in common_ids]

    fail_json = json.loads((output_path(ROOT, 'shared_evaluation', 'v019_event_failure_analysis') / 'event_failure_analysis.json').read_text(encoding='utf-8'))
    pre_clf_fails = [
        x for x in fail_json['t0_agg_fn_timelines']
        if x['root_cause'] in ('detector_or_tracker_insufficient_tracks', 'no_b2_candidate_in_window')
    ]

    t0_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='T0')
    b3_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='B3')
    adapters = {
        'E2_T0_agg': LearnedVerifierAdapter('t0_agg', t0_e2 / 't0_agg_best.pt', t0_e2 / 't0_agg_scaler.json'),
        'E2_B3_GRU': LearnedVerifierAdapter('b3_gru', b3_e2 / 'b3_gru_best.pt', b3_e2 / 'b3_gru_scaler.json'),
    }

    cand_cov_orig = 0
    cand_cov_rec = 0
    cands_per_frame_orig = []
    cands_per_frame_rec = []
    pos_total = 0

    recovery_eval = {}
    for m_name, ad in adapters.items():
        scored_orig, scored_rec = [], []
        for v in common_videos:
            info, rows, pts = load_video(v)
            if m_name == 'E2_T0_agg' and v['label'] != 'negative':
                pos_total += 1
                onset = int(v['onset'])
                t_end = pts[onset] + policy['impact_detection_post_s'] if v['label'] == 'point' else pts[v['end']] + policy['interval_post_grace_s']
                win_f = [f for f, t in enumerate(pts) if pts[onset] <= t <= t_end + 1e-8]
                if any(rows[f]['b2_details']['candidates'] for f in win_f):
                    cand_cov_orig += 1
                if any(recover_causal_candidates(rows[f]['b2_details']['tracks'], rows[f]['b2_details']['candidates']) for f in win_f):
                    cand_cov_rec += 1

            for use_rec, bucket in [(False, scored_orig), (True, scored_rec)]:
                ad.reset()
                tr = PairEpisodeDedupTracker(high=0.60, low=0.25, confirm_frames=2, time_normalized=True)
                for row, t in zip(rows, pts, strict=True):
                    b2d = dict(row['b2_details'])
                    if use_rec:
                        cands = recover_causal_candidates(b2d['tracks'], b2d['candidates'])
                        b2d['candidates'] = cands
                        if m_name == 'E2_T0_agg':
                            cands_per_frame_rec.append(len(cands))
                    elif m_name == 'E2_T0_agg':
                        cands_per_frame_orig.append(len(b2d['candidates']))
                    out = ad.step_frame(v['id'], row['frame_index'], t, b2d)
                    tr.step_with_tracks(row['frame_index'], t, out['pair_scores'], b2d['tracks'])
                res = score_episode_window(v, pts, tr.active_flags, tr.incidents, policy)
                vc = dict(v)
                vc['methods'] = {'m': res}
                bucket.append(vc)

        agg_o = aggregate(scored_orig, 'm')
        agg_r = aggregate(scored_rec, 'm')
        recovery_eval[m_name] = {
            'orig_b2_cands': {'tp': agg_o['tp'], 'fp': agg_o['fp'], 'fn': agg_o['fn'], 'f1': round(agg_o['f1'], 4)},
            'recovered_cands': {'tp': agg_r['tp'], 'fp': agg_r['fp'], 'fn': agg_r['fn'], 'f1': round(agg_r['f1'], 4)},
        }

    # 2. Near-Miss Hard-Negative Mining on v024 training/val ACCIDENT & TAD/DETRAC caches
    v024_bundle = json.loads((ROOT / 'outputs/data_audits/v024_human_verified_preimpact/temporal_data.json').read_text(encoding='utf-8'))
    v024_recs = v024_bundle['records']
    sig_paths = _load_all_signal_paths()

    # Map video_id -> (split, group_id, impact_frame, colliding_tracks)
    vid_info = {}
    for r in v024_recs:
        vid = r['video_id']
        if vid not in vid_info:
            vid_info[vid] = {
                'split': r['split'],
                'group_id': r['group_id'],
                'dataset': r['source_dataset'],
                'impact_frames': set(),
                'colliding_tracks': set(),
            }
        if r['label'] == 1:
            vid_info[vid]['impact_frames'].add(int(r['frame']))
            vid_info[vid]['colliding_tracks'].update(int(x) for x in r['track_ids'])

    near_miss_records = []
    mine_stats = Counter()
    existing_keys = {(r['video_id'], r['frame'], tuple(sorted(r['track_ids']))) for r in v024_recs}

    for vid, vinf in sorted(vid_info.items()):
        if vinf['dataset'] not in ('ACCIDENT v9', 'CADP'):
            continue
        sp = sig_paths.get(vid)
        if not sp or not sp.is_file():
            continue
        rows = [json.loads(line) for line in sp.open(encoding='utf-8')]
        min_imp = min(vinf['impact_frames']) if vinf['impact_frames'] else 999999
        max_imp = max(vinf['impact_frames']) if vinf['impact_frames'] else -1

        picked_for_vid = 0
        for f_idx in range(8, len(rows)):
            # Strictly pre-event (>= 45 frames before earliest impact) OR well after aftermath? Only pre-event!
            if f_idx > min_imp - 45:
                continue
            obs = {int(t['track_id']): t for t in rows[f_idx]['b2_details']['tracks'] if t.get('observed', True)}
            for c in rows[f_idx]['b2_details']['candidates']:
                mine_stats['candidates_scanned'] += 1
                tids = sorted(int(x) for x in c['track_ids'])
                if set(tids) & vinf['colliding_tracks']:
                    mine_stats['skipped_shares_colliding_track'] += 1
                    continue
                if tids[0] not in obs or tids[1] not in obs:
                    continue
                if min(int(obs[tids[0]].get('track_age', 1)), int(obs[tids[1]].get('track_age', 1))) < 6:
                    mine_stats['skipped_short_track_age'] += 1
                    continue
                if (vid, f_idx, tuple(tids)) in existing_keys:
                    continue
                # Near-miss signal: high approach or perspective overlap without collision
                if float(c.get('iou') or 0.0) > 0.0 or float(c.get('approach_per_frame') or 0.0) >= 0.015:
                    nwins = extract_pair_windows(vid, rows, tids, {f_idx}, window_frames=8)
                    if not nwins or sum(nwins[0]['observation_mask']) < 6:
                        mine_stats['skipped_low_obs'] += 1
                        continue
                    nw = nwins[0]
                    t0_agg = aggregate_window_features(nw['features'], nw['observation_mask'], nw.get('window_pts_s'))
                    near_miss_records.append({
                        'split': vinf['split'],
                        'label': 0,
                        'label_status': 'verified',
                        'label_provenance': 'near_miss_negative',
                        'label_source': 'accident_pre_event_near_miss_safe_zone',
                        'group_id': vinf['group_id'],
                        'video_id': vid,
                        'camera_id': vinf['group_id'],
                        'source_event_id': None,
                        'source_dataset': vinf['dataset'],
                        'track_ids': tids,
                        'scenario': 'near_miss_overlap_or_fast_approach',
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
                    existing_keys.add((vid, f_idx, tuple(tids)))
                    mine_stats['accepted_near_miss'] += 1
                    picked_for_vid += 1
                    break
            if picked_for_vid >= 2:
                break

    # Save v026_hardneg_release if we found near_miss_records
    rel_dir = output_path(ROOT, 'data_audit', 'v026_hardneg_release')
    rel_dir.mkdir(parents=True, exist_ok=True)
    merged_recs = v024_recs + near_miss_records
    balanced, reb_stats = rebalance_windows_by_event(merged_recs, max_pos_per_event=3, min_obs_preferred=4)
    split_counts = validate_records(balanced, window_frames=8)

    (rel_dir / 'temporal_data.json').write_text(json.dumps({
        'window_frames': 8,
        'feature_names': v024_bundle['feature_names'],
        't0_aggregate_feature_names': v024_bundle['t0_aggregate_feature_names'],
        'records': balanced,
    }, ensure_ascii=False), encoding='utf-8')
    report = {
        'pre_classifier_18_failures_count': len(pre_clf_fails),
        'candidate_coverage_orig': f'{cand_cov_orig}/{pos_total} ({cand_cov_orig/max(1,pos_total):.2%})',
        'candidate_coverage_recovered': f'{cand_cov_rec}/{pos_total} ({cand_cov_rec/max(1,pos_total):.2%})',
        'mean_cands_per_frame_orig': round(sum(cands_per_frame_orig) / max(1, len(cands_per_frame_orig)), 3),
        'mean_cands_per_frame_recovered': round(sum(cands_per_frame_rec) / max(1, len(cands_per_frame_rec)), 3),
        'candidate_recovery_event_eval_at_0_60': recovery_eval,
        'near_miss_mining_stats': dict(mine_stats),
        'near_miss_added': len(near_miss_records),
        'v026_split_counts': split_counts,
        'v026_provenance_counts': dict(Counter(r['label_provenance'] for r in balanced)),
    }
    (rel_dir / 'near_miss_and_recovery_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
