"""Phase 5: Root Cause Analysis of Event-Level Failures (FN) on 75 Held-Out Pilot Videos."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_precision import load_video
from scripts.score_expanded_development import scene_edges
from src.expanded_event_evaluator import REFERENCE_ROLES, score_episode_window
from src.learned_verifier_inference import LearnedVerifierAdapter
from src.storage_paths import output_path


def main() -> None:
    v021_records = json.loads(
        (ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready/temporal_data.json').read_text(encoding='utf-8')
    )['records']
    train_vids = {r['video_id'] for r in v021_records if r['split'] == 'train'}

    v011 = json.loads((output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json').read_text(encoding='utf-8'))
    policy = v011['policy']

    rev_decisions = json.loads((ROOT / 'data/reviews/b2_pair_visual_review_batch_v1.json').read_text(encoding='utf-8'))['decisions']
    human_by_vid = {d.get('raw_video_id') or d['video']: d for d in rev_decisions}

    t0_dir = output_path(ROOT, 'baseline', 'v001_exploratory_pilot', baseline='T0')
    b3_dir = output_path(ROOT, 'baseline', 'v001_exploratory_pilot', baseline='B3')
    adapters = {
        'T0-agg MLP': LearnedVerifierAdapter('t0_agg', t0_dir / 't0_agg_best.pt', t0_dir / 't0_agg_scaler.json'),
        'B3-GRU (8-frame)': LearnedVerifierAdapter('b3_gru', b3_dir / 'b3_gru_best.pt', b3_dir / 'b3_gru_scaler.json'),
    }

    heldout_pos = [
        v for v in v011['videos']
        if not (v.get('duplicate_of') or v.get('role') in REFERENCE_ROLES or v.get('scoring_note'))
        and v['id'] not in train_vids
        and v['label'] != 'negative'
    ]

    fn_timelines = []
    cause_counts = {m: Counter() for m in ('B2 Motion Rules', *adapters.keys())}

    for v in heldout_pos:
        info, rows, pts = load_video(v)
        quiet = info.get('scene_rearm_quiet_frames', 30)
        onset = int(v['onset'])
        t_onset = pts[onset]
        t_end = t_onset + policy['impact_detection_post_s'] if v['label'] == 'point' else pts[v['end']] + policy['interval_post_grace_s']
        win_frames = [f for f, t in enumerate(pts) if t_onset <= t <= t_end + 1e-8]
        win_cands = [c for f in win_frames for c in rows[f]['b2_details']['candidates']]
        win_tracks = [len([tr for tr in rows[f]['b2_details']['tracks'] if tr.get('observed', True)]) for f in win_frames]
        h_rev = human_by_vid.get(v['id'])

        # B2 baseline
        b2_flags = [r['B2']['active'] for r in rows]
        b2_eps = scene_edges(rows, b2_flags, quiet)
        b2_res = score_episode_window(v, pts, b2_flags, b2_eps, policy)
        model_results = {'B2 Motion Rules': (b2_res, b2_flags, b2_eps, None)}

        for m, ad in adapters.items():
            ad.reset()
            flags, pair_traces = [], []
            for row, t in zip(rows, pts, strict=True):
                out = ad.step_frame(v['id'], row['frame_index'], t, row['b2_details'])
                flags.append(out['active'])
                pair_traces.append(out)
            eps = scene_edges(rows, flags, quiet)
            res = score_episode_window(v, pts, flags, eps, policy)
            model_results[m] = (res, flags, eps, pair_traces)

        for m, (res, flags, eps, ptraces) in model_results.items():
            if not res['missed']:
                continue
            preexisting = [a for a in res['alerts'] if a['classification'] in ('preexisting', 'early')]
            late = [a for a in res['alerts'] if a['classification'] == 'unknown' and a.get('classification_detail') == 'outside_window_after']
            if not win_cands:
                cause = 'no_b2_candidate_in_window' if max(win_tracks, default=0) >= 2 else 'detector_or_tracker_insufficient_tracks'
            elif preexisting:
                cause = 'preexisting_or_early_alert_locked_scene_quiet'
            elif late:
                cause = 'late_alert_after_window'
            else:
                cause = 'classifier_or_rule_score_below_threshold'
            cause_counts[m][cause] += 1

            if m == 'T0-agg MLP':
                # Record full timeline for T0-agg FN
                peak_win_score = 0.0
                peak_win_pair = None
                if ptraces:
                    for f in win_frames:
                        for ps in ptraces[f]['pair_scores']:
                            if ps['score'] > peak_win_score:
                                peak_win_score = ps['score']
                                peak_win_pair = ps['track_ids']
                fn_timelines.append({
                    'video': v['id'],
                    'original_onset': onset,
                    'original_onset_s': round(t_onset, 3),
                    'human_actual_onset': h_rev.get('actual_impact_frame') if h_rev else None,
                    'human_verified_pair': h_rev.get('track_ids') if h_rev else None,
                    'human_status': h_rev.get('status') if h_rev else 'unreviewed',
                    'root_cause': cause,
                    'win_frames': [win_frames[0], win_frames[-1]] if win_frames else [],
                    'win_candidate_count': len(win_cands),
                    'peak_t0_agg_score_in_window': round(peak_win_score, 4),
                    'peak_t0_agg_pair_in_window': peak_win_pair,
                    'scene_alerts': [{'frame': a['frame'], 't_s': round(a['timestamp_s'], 3), 'class': a['classification']} for a in res['alerts']],
                })

    out_dir = output_path(ROOT, 'shared_evaluation', 'v019_event_failure_analysis')
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        'heldout_positive_videos': len(heldout_pos),
        'fn_root_causes_by_method': {m: dict(c) for m, c in cause_counts.items()},
        't0_agg_fn_count': len(fn_timelines),
        't0_agg_fn_timelines': fn_timelines,
    }
    (out_dir / 'event_failure_analysis.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'heldout_positive_videos': len(heldout_pos), 'fn_root_causes_by_method': summary['fn_root_causes_by_method']}, indent=2))


if __name__ == '__main__':
    main()
