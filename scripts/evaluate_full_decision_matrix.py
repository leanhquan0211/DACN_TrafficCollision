"""P0 Phase 5 & 6: Fair 5-Model x 4-Decision-Variant Matrix + Bounded Threshold Calibration on 75 Common Dev Videos."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_precision import load_video
from scripts.score_expanded_development import csv_rows, scene_edges
from src.expanded_event_evaluator import REFERENCE_ROLES, aggregate, score_episode_window
from src.learned_verifier_inference import LearnedVerifierAdapter
from src.pair_event_decision import PairEpisodeDedupTracker, PairEpisodeTracker
from src.storage_paths import output_path


def _b2_pair_scores(row: dict) -> list[dict]:
    return [
        {'track_ids': c['track_ids'], 'score': float(c['rule_score'])}
        for c in row.get('b2_details', {}).get('candidates', [])
    ]


def _eval_variant(
    videos: list[dict],
    model_name: str,
    adapter: LearnedVerifierAdapter | None,
    policy: dict,
    *,
    decision_mode: str,
    high_thr: float,
) -> dict:
    scored = []
    dup_suppressed_total = 0
    neg_videos_with_fp = 0
    neg_total = 0

    for v in videos:
        info, rows, pts = load_video(v)
        quiet = info.get('scene_rearm_quiet_frames', 30)
        if adapter is not None:
            adapter.reset()

        tracker = None
        if decision_mode == 'pair':
            tracker = PairEpisodeTracker(high=high_thr, low=0.25, confirm_frames=2, time_normalized=False)
        elif decision_mode == 'pair_time_norm':
            tracker = PairEpisodeTracker(high=high_thr, low=0.25, confirm_frames=2, time_normalized=True)
        elif decision_mode == 'pair_dedup':
            tracker = PairEpisodeDedupTracker(
                high=high_thr, low=0.25, confirm_frames=2, time_normalized=True,
                dedup_window_s=1.50, max_center_dist_norm=0.22,
            )

        flags = []
        for row, t in zip(rows, pts, strict=True):
            if adapter is None:
                # B2 Motion Rules
                pscores = _b2_pair_scores(row)
                b2_active_at_thr = any(p['score'] >= high_thr for p in pscores) if high_thr != 0.50 else row['B2']['active']
                if decision_mode == 'scene':
                    flags.append(b2_active_at_thr)
                elif decision_mode in ('pair', 'pair_time_norm'):
                    tracker.step(row['frame_index'], t, pscores)
                    flags.append(tracker.active_flags[-1])
                else:
                    tracker.step_with_tracks(row['frame_index'], t, pscores, row['b2_details']['tracks'])
                    flags.append(tracker.active_flags[-1])
            else:
                out = adapter.step_frame(v['id'], row['frame_index'], t, row['b2_details'])
                pscores = out['pair_scores']
                if decision_mode == 'scene':
                    # Use adapter's FSM at high_thr
                    flags.append(out['active'])
                elif decision_mode in ('pair', 'pair_time_norm'):
                    tracker.step(row['frame_index'], t, pscores)
                    flags.append(tracker.active_flags[-1])
                else:
                    tracker.step_with_tracks(row['frame_index'], t, pscores, row['b2_details']['tracks'])
                    flags.append(tracker.active_flags[-1])

        if decision_mode == 'scene':
            episodes = scene_edges(rows, flags, quiet)
        elif decision_mode in ('pair', 'pair_time_norm'):
            episodes = tracker.episodes
        else:
            episodes = tracker.incidents
            dup_suppressed_total += len(tracker.suppressed_duplicates)

        res = score_episode_window(v, pts, flags, episodes, policy)
        if v['label'] == 'negative':
            neg_total += 1
            if any(a['classification'] == 'fp' for a in res['alerts']):
                neg_videos_with_fp += 1
        v_copy = dict(v)
        v_copy['methods'] = {'m': res}
        scored.append(v_copy)

    agg = aggregate(scored, 'm')
    agg['suppressed_duplicate_episodes'] = dup_suppressed_total
    agg['false_alarm_negative_videos'] = neg_videos_with_fp
    agg['false_alarm_video_rate'] = round(neg_videos_with_fp / max(1, neg_total), 4)
    return agg


def main() -> None:
    reconcile = json.loads((ROOT / 'outputs/data_audits/v025_common_dev_benchmark/reconciliation_report.json').read_text(encoding='utf-8'))
    common_ids = set(reconcile['common_dev_video_ids'])

    v011 = json.loads((output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json').read_text(encoding='utf-8'))
    policy = v011['policy']
    common_videos = [v for v in v011['videos'] if v['id'] in common_ids]

    t0_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='T0')
    b3_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='B3')

    models = {
        'B2': None,
        'T0-last': ('t0_last', t0_e2 / 't0_last_best.pt', t0_e2 / 't0_last_scaler.json'),
        'T0-agg': ('t0_agg', t0_e2 / 't0_agg_best.pt', t0_e2 / 't0_agg_scaler.json'),
        'B3-GRU': ('b3_gru', b3_e2 / 'b3_gru_best.pt', b3_e2 / 'b3_gru_scaler.json'),
        'B3-TimeAware': ('b3_gru_time_aware', b3_e2 / 'b3_gru_time_aware_best.pt', b3_e2 / 'b3_gru_time_aware_scaler.json'),
    }

    # 1. Fair 5 x 4 Matrix at standard threshold (0.50)
    matrix_rows = []
    matrix_dict = {}
    for m_name, spec in models.items():
        ad = None if spec is None else LearnedVerifierAdapter(spec[0], spec[1], spec[2])
        matrix_dict[m_name] = {}
        for dmode in ('scene', 'pair', 'pair_time_norm', 'pair_dedup'):
            res = _eval_variant(common_videos, m_name, ad, policy, decision_mode=dmode, high_thr=0.50)
            matrix_dict[m_name][dmode] = res
            matrix_rows.append({
                'model': m_name,
                'decision': dmode,
                'high_thr': 0.50,
                'tp': res['tp'],
                'fp': res['fp'],
                'fn': res['fn'],
                'precision': round(res['precision'], 4) if res['precision'] is not None else 0.0,
                'recall': round(res['recall'], 4) if res['recall'] is not None else 0.0,
                'f1': round(res['f1'], 4) if res['f1'] is not None else 0.0,
                'false_alarm_neg_videos': res['false_alarm_negative_videos'],
                'suppressed_dups': res['suppressed_duplicate_episodes'],
                'preexisting': res['preexisting_alerts'],
                'delay_s': round(res['mean_delay_seconds'], 3) if res['mean_delay_seconds'] is not None else None,
            })

    # 2. Bounded Threshold Sweep under PairEpisodeDedupTracker
    sweep_rows = []
    for m_name, spec in models.items():
        thrs = [0.50, 0.75] if spec is None else [0.50, 0.60, 0.65, 0.70, 0.75]
        for thr in thrs:
            ad = None if spec is None else LearnedVerifierAdapter(
                spec[0], spec[1], spec[2],
                fsm_config={'version': 'pair-fsm-rearm-v2', 'high': thr, 'low': 0.25, 'confirm_frames': 2, 'cooldown_frames': 0, 'rearm_low_frames': 2, 'missing_expire_frames': 30, 'pre_frames': 0, 'post_frames': 0},
            )
            res = _eval_variant(common_videos, m_name, ad, policy, decision_mode='pair_dedup', high_thr=thr)
            sweep_rows.append({
                'model': m_name,
                'high_thr': thr,
                'tp': res['tp'],
                'fp': res['fp'],
                'fn': res['fn'],
                'precision': round(res['precision'], 4) if res['precision'] is not None else 0.0,
                'recall': round(res['recall'], 4) if res['recall'] is not None else 0.0,
                'f1': round(res['f1'], 4) if res['f1'] is not None else 0.0,
                'false_alarm_neg_videos': res['false_alarm_negative_videos'],
                'suppressed_dups': res['suppressed_duplicate_episodes'],
            })

    out_dir = output_path(ROOT, 'shared_evaluation', 'v021_fair_decision_matrix')
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'decision_matrix.json').write_text(json.dumps({'matrix_5x4': matrix_rows, 'dedup_threshold_sweep': sweep_rows, 'raw': matrix_dict}, indent=2), encoding='utf-8')
    csv_rows(out_dir / 'decision_matrix.csv', matrix_rows)
    csv_rows(out_dir / 'dedup_threshold_sweep.csv', sweep_rows)
    print(json.dumps({'matrix_5x4': matrix_rows, 'best_sweep_per_model': {
        m: max([r for r in sweep_rows if r['model'] == m], key=lambda x: x['f1'])
        for m in models
    }}, indent=2))


if __name__ == '__main__':
    main()
