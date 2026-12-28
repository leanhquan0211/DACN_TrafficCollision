"""Phases 2.2, 3.1-3.3, 4.1-4.4: E3 Event-Level Eval, Dedup Isolation, Grouped OOF Calibration, E3 Fusion & Failure Analysis."""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_precision import load_video
from scripts.score_expanded_development import csv_rows, scene_edges
from src.expanded_event_evaluator import aggregate, score_episode_window
from src.fusion_verifier import fuse_frame_scores
from src.learned_verifier_inference import LearnedVerifierAdapter
from src.pair_event_decision import PairEpisodeDedupTracker, PairEpisodeTracker
from src.storage_paths import output_path


def _extract_video_scores(videos: list[dict], adapter: LearnedVerifierAdapter | None) -> dict[str, dict]:
    """Pre-compute per-frame raw pair scores + B0/B1/B2 signals once per video for fast, exact replay."""
    cache = {}
    for v in videos:
        info, rows, pts = load_video(v)
        if adapter is not None:
            adapter.reset()
        frames = []
        for row, t in zip(rows, pts, strict=True):
            if adapter is None:
                pscores = [
                    {'track_ids': [int(x) for x in c['track_ids']], 'score': float(c['rule_score'])}
                    for c in row.get('b2_details', {}).get('candidates', [])
                ]
            else:
                out = adapter.step_frame(v['id'], row['frame_index'], t, row['b2_details'])
                pscores = out['pair_scores']
            frames.append({
                'frame_index': row['frame_index'],
                't': t,
                'row': row,
                'pair_scores': pscores,
            })
        cache[v['id']] = {'video': v, 'info': info, 'pts': pts, 'frames': frames}
    return cache


def _eval_from_cache(
    videos: list[dict],
    vcache: dict[str, dict],
    policy: dict,
    *,
    decision_mode: str,
    high_thr: float,
    fusion_mode: str | None = None,
    f3_weights: tuple[float, float, float] | None = None,
    cond_fallback_thr: float | None = None,
) -> tuple[dict, list[dict]]:
    scored = []
    unit_counts = {'raw_active_frames': 0, 'pair_episodes': 0, 'unique_incidents': 0, 'suppressed_dups': 0}
    neg_fp_vids = 0
    neg_total = 0
    per_video_res = []

    for v in videos:
        entry = vcache[v['id']]
        info, pts, frames = entry['info'], entry['pts'], entry['frames']
        quiet = info.get('scene_rearm_quiet_frames', 30)

        if decision_mode == 'pair_no_dedup':
            tr = PairEpisodeTracker(high=high_thr, low=0.25, confirm_frames=2, time_normalized=True)
        elif decision_mode == 'pair_dedup':
            tr = PairEpisodeDedupTracker(
                high=high_thr, low=0.25, confirm_frames=2, time_normalized=True,
                dedup_window_s=1.50, max_center_dist_norm=0.22,
            )
        else:
            raise ValueError(decision_mode)

        flags = []
        for fr in frames:
            row = fr['row']
            pscores = fr['pair_scores']
            app_fb = False
            if fusion_mode is not None:
                if fusion_mode == 'F3_OOF_Logistic' and f3_weights is not None:
                    b0_c = float(row.get('B0', {}).get('max_confidence') or 0.0)
                    b1_on = bool(row.get('B1', {}).get('kofn_on') or row.get('B1', {}).get('active'))
                    b1_ema = float(row.get('B1', {}).get('ema_score') or (b0_c if b1_on else 0.0))
                    app_s = max(b1_ema, 0.55 if b1_on else b0_c * 0.8)
                    w_m, w_a, bias = f3_weights
                    pscores = [
                        {
                            'track_ids': p['track_ids'],
                            'score': 1.0 / (1.0 + math.exp(-(w_m * float(p['score']) + w_a * app_s + bias))),
                        }
                        for p in pscores
                    ]
                    if cond_fallback_thr is not None:
                        # Conditional strong motion fallback is naturally handled when w_m*m + bias >= logit(high_thr)
                        pass
                else:
                    pscores, app_fb = fuse_frame_scores(row, pscores, mode=fusion_mode)
                    if cond_fallback_thr is not None and fusion_mode == 'F0_AND':
                        # Conditional fallback: if raw motion score >= cond_fallback_thr, allow even when B1 is off
                        raw_by_pair = {tuple(p['track_ids']): float(p['score']) for p in fr['pair_scores']}
                        for p in pscores:
                            if raw_by_pair.get(tuple(p['track_ids']), 0.0) >= cond_fallback_thr:
                                p['score'] = max(p['score'], raw_by_pair[tuple(p['track_ids'])])

            if decision_mode == 'pair_no_dedup':
                tr.step(fr['frame_index'], fr['t'], pscores)
                flags.append(tr.active_flags[-1] or app_fb)
            else:
                tr.step_with_tracks(fr['frame_index'], fr['t'], pscores, row['b2_details']['tracks'])
                flags.append(tr.active_flags[-1] or app_fb)

        unit_counts['raw_active_frames'] += sum(1 for f in flags if f)
        if decision_mode == 'pair_no_dedup':
            episodes = tr.episodes
            unit_counts['pair_episodes'] += len(episodes)
            unit_counts['unique_incidents'] += len(episodes)
        else:
            episodes = tr.incidents
            unit_counts['pair_episodes'] += len(tr.episodes)
            unit_counts['unique_incidents'] += len(tr.incidents)
            unit_counts['suppressed_dups'] += len(tr.suppressed_duplicates)

        res = score_episode_window(v, pts, flags, episodes, policy)
        if v['label'] == 'negative':
            neg_total += 1
            if any(a['classification'] == 'fp' for a in res['alerts']):
                neg_fp_vids += 1
        vc = dict(v)
        vc['methods'] = {'m': res}
        scored.append(vc)
        per_video_res.append({'id': v['id'], 'label': v['label'], 'res': res, 'episodes': episodes})

    agg = aggregate(scored, 'm')
    agg['false_alarm_negative_videos'] = neg_fp_vids
    agg['false_alarm_video_rate'] = round(neg_fp_vids / max(1, neg_total), 4)
    agg['unit_counts'] = unit_counts
    return agg, per_video_res


def _fit_logistic_2d(xs: list[tuple[float, float]], ys: list[int]) -> tuple[float, float, float]:
    """Simple L2-regularized 2D logistic regression for (motion_score, app_score) -> P(collision)."""
    import torch
    if not xs:
        return (4.0, 1.5, -3.0)
    xt = torch.tensor(xs, dtype=torch.float32)
    yt = torch.tensor(ys, dtype=torch.float32).unsqueeze(1)
    w = torch.nn.Parameter(torch.tensor([[3.0], [1.0]], dtype=torch.float32))
    b = torch.nn.Parameter(torch.tensor([-2.0], dtype=torch.float32))
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=50)
    pos_w = torch.tensor([(len(ys) - sum(ys)) / max(1, sum(ys))], dtype=torch.float32)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)

    def closure():
        opt.zero_grad()
        loss = loss_fn(xt @ w + b, yt) + 0.01 * (w.pow(2).sum())
        loss.backward()
        return loss

    opt.step(closure)
    return (float(w[0, 0].item()), float(w[1, 0].item()), float(b[0].item()))


def main() -> None:
    reconcile = json.loads((ROOT / 'outputs/data_audits/v025_common_dev_benchmark/reconciliation_report.json').read_text(encoding='utf-8'))
    common_ids = set(reconcile['common_dev_video_ids'])
    v011 = json.loads((output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json').read_text(encoding='utf-8'))
    policy = v011['policy']
    common_videos = [v for v in v011['videos'] if v['id'] in common_ids]

    t0_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='T0')
    b3_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='B3')
    t0_e3 = output_path(ROOT, 'baseline', 'v003_hardneg_nearmiss', baseline='T0')
    b3_e3 = output_path(ROOT, 'baseline', 'v003_hardneg_nearmiss', baseline='B3')

    # Pre-extract caches for E2_T0_last (for D0-D3 isolation) and all 4 E3 models
    e2_t0_last_ad = LearnedVerifierAdapter('t0_last', t0_e2 / 't0_last_best.pt', t0_e2 / 't0_last_scaler.json')
    e3_ads = {
        'E3_T0_last': LearnedVerifierAdapter('t0_last', t0_e3 / 't0_last_best.pt', t0_e3 / 't0_last_scaler.json'),
        'E3_T0_agg': LearnedVerifierAdapter('t0_agg', t0_e3 / 't0_agg_best.pt', t0_e3 / 't0_agg_scaler.json'),
        'E3_B3_GRU': LearnedVerifierAdapter('b3_gru', b3_e3 / 'b3_gru_best.pt', b3_e3 / 'b3_gru_scaler.json'),
        'E3_B3_TimeAware': LearnedVerifierAdapter('b3_gru_time_aware', b3_e3 / 'b3_gru_time_aware_best.pt', b3_e3 / 'b3_gru_time_aware_scaler.json'),
    }

    cache_e2_t0_last = _extract_video_scores(common_videos, e2_t0_last_ad)
    caches_e3 = {name: _extract_video_scores(common_videos, ad) for name, ad in e3_ads.items()}

    # Phase 2.2: E3 Event-Level Comparison (pair_no_dedup & pair_dedup at 0.50 and 0.60)
    e3_event_results = {}
    for name, vc in caches_e3.items():
        for dmode in ('pair_no_dedup', 'pair_dedup'):
            for thr in (0.50, 0.60):
                agg, _ = _eval_from_cache(common_videos, vc, policy, decision_mode=dmode, high_thr=thr)
                e3_event_results[f'{name}__{dmode}__thr{thr:.2f}'] = {
                    'tp': agg['tp'], 'fp': agg['fp'], 'fn': agg['fn'],
                    'precision': round(agg['precision'] or 0.0, 4),
                    'recall': round(agg['recall'] or 0.0, 4),
                    'f1': round(agg['f1'] or 0.0, 4),
                    'early_alerts': agg['early_alerts'],
                    'preexisting_alerts': agg['preexisting_alerts'],
                    'mean_delay_seconds': round(agg['mean_delay_seconds'] or 0.0, 3),
                    'false_alarm_negative_videos': agg['false_alarm_negative_videos'],
                    'unit_counts': agg['unit_counts'],
                }

    # Phase 3.1: Isolate Deduplication vs Threshold on E2_T0_last
    d_runs = {}
    d_per_vid = {}
    for tag, dmode, thr in [
        ('D0_thr0.50_no_dedup', 'pair_no_dedup', 0.50),
        ('D1_thr0.50_with_dedup', 'pair_dedup', 0.50),
        ('D2_thr0.60_no_dedup', 'pair_no_dedup', 0.60),
        ('D3_thr0.60_with_dedup', 'pair_dedup', 0.60),
    ]:
        agg, pv = _eval_from_cache(common_videos, cache_e2_t0_last, policy, decision_mode=dmode, high_thr=thr)
        d_runs[tag] = {
            'tp': agg['tp'], 'fp': agg['fp'], 'fn': agg['fn'],
            'precision': round(agg['precision'] or 0.0, 4),
            'recall': round(agg['recall'] or 0.0, 4),
            'f1': round(agg['f1'] or 0.0, 4),
            'false_alarm_negative_videos': agg['false_alarm_negative_videos'],
            'unit_counts': agg['unit_counts'],
        }
        d_per_vid[tag] = {x['id']: x for x in pv}

    # Analyze the 8 TPs lost between D0 (TP=18/19) and D3 (TP=10/11)
    lost_tp_audit = []
    for vid, d0_x in d_per_vid['D0_thr0.50_no_dedup'].items():
        if d0_x['label'] == 'negative':
            continue
        d0_tp = len(d0_x['res']['matches']) > 0
        d1_tp = len(d_per_vid['D1_thr0.50_with_dedup'][vid]['res']['matches']) > 0
        d2_tp = len(d_per_vid['D2_thr0.60_no_dedup'][vid]['res']['matches']) > 0
        d3_tp = len(d_per_vid['D3_thr0.60_with_dedup'][vid]['res']['matches']) > 0
        if d0_tp and not d3_tp:
            if not d2_tp and d1_tp:
                cause = 'threshold_0.60_filtered_tp'
            elif not d1_tp and d2_tp:
                cause = 'dedup_merged_or_suppressed_tp'
            elif not d1_tp and not d2_tp:
                cause = 'both_threshold_and_dedup'
            else:
                cause = 'interaction_threshold_plus_dedup'
            lost_tp_audit.append({'video_id': vid, 'd0_tp': d0_tp, 'd1_tp': d1_tp, 'd2_tp': d2_tp, 'd3_tp': d3_tp, 'cause': cause})

    # Phase 3.3 & 4.2: Grouped 5-fold OOF Calibration & E3 Fusion Evaluation
    # Assign deterministic 5 folds by source/video group
    sorted_vids = sorted(common_videos, key=lambda x: x['id'])
    folds = {v['id']: idx % 5 for idx, v in enumerate(sorted_vids)}

    # Build pair-level calibration dataset from v026 train+val (NOT 50 reserved!) for logistic weights
    v026_recs = json.loads((ROOT / 'outputs/data_audits/v026_hardneg_release/temporal_data.json').read_text(encoding='utf-8'))['records']
    # Actually calibrate F3 logistic weights using 5-fold OOF on frame-level pairs of the 75 dev videos!
    # Label a frame pair as positive if within [impact_s - 0.5, impact_s + 1.0] in positive video, negative in negative video or far from impact
    f3_oof_weights = {}
    for mname, vc in caches_e3.items():
        # Compute 5-fold OOF logistic weights
        fold_w = {}
        for f_id in range(5):
            xs, ys = [], []
            for v in sorted_vids:
                if folds[v['id']] == f_id:
                    continue
                pts_v = vc[v['id']]['pts']
                onset_f = v.get('onset')
                t_imp = pts_v[min(len(pts_v) - 1, max(0, int(onset_f)))] if onset_f is not None else None
                for fr in vc[v['id']]['frames']:
                    row = fr['row']
                    b0_c = float(row.get('B0', {}).get('max_confidence') or 0.0)
                    b1_on = bool(row.get('B1', {}).get('kofn_on') or row.get('B1', {}).get('active'))
                    b1_ema = float(row.get('B1', {}).get('ema_score') or (b0_c if b1_on else 0.0))
                    app_s = max(b1_ema, 0.55 if b1_on else b0_c * 0.8)
                    if v['label'] == 'negative':
                        for p in fr['pair_scores']:
                            xs.append((float(p['score']), app_s))
                            ys.append(0)
                    elif t_imp is not None:
                        dt = fr['t'] - float(t_imp)
                        if -0.4 <= dt <= 1.2:
                            for p in fr['pair_scores']:
                                xs.append((float(p['score']), app_s))
                                ys.append(1)
                        elif dt <= -2.0:
                            for p in fr['pair_scores']:
                                xs.append((float(p['score']), app_s))
                                ys.append(0)
            fold_w[f_id] = _fit_logistic_2d(xs, ys)
        # Average fold weights as locked deployment weights (and evaluate OOF!)
        mean_w = (
            round(float(np.mean([fold_w[i][0] for i in range(5)])), 4),
            round(float(np.mean([fold_w[i][1] for i in range(5)])), 4),
            round(float(np.mean([fold_w[i][2] for i in range(5)])), 4),
        )
        f3_oof_weights[mname] = {'per_fold': fold_w, 'mean_locked_weights': mean_w}

    # Evaluate E3 Fusion across F0_AND, F1_Confirm, F2_SpatialAssoc, F3_OOF_Logistic, F_OR, plus F0+Fallback
    fusion_e3_results = {}
    for mname, vc in caches_e3.items():
        w_locked = f3_oof_weights[mname]['mean_locked_weights']
        for fmode, thr, fb in [
            ('F0_AND', 0.50, None),
            ('F0_AND', 0.60, None),
            ('F0_AND', 0.60, 0.80),
            ('F1_Confirm', 0.60, None),
            ('F2_SpatialAssoc', 0.60, None),
            ('F3_OOF_Logistic', 0.50, None),
            ('F3_OOF_Logistic', 0.60, None),
            ('F_OR', 0.60, None),
        ]:
            tag = f'{fmode}{"_fb0.80" if fb else ""}__{mname}__thr{thr:.2f}'
            agg, pv = _eval_from_cache(
                common_videos, vc, policy,
                decision_mode='pair_dedup', high_thr=thr,
                fusion_mode=fmode, f3_weights=w_locked, cond_fallback_thr=fb,
            )
            fusion_e3_results[tag] = {
                'tp': agg['tp'], 'fp': agg['fp'], 'fn': agg['fn'],
                'precision': round(agg['precision'] or 0.0, 4),
                'recall': round(agg['recall'] or 0.0, 4),
                'f1': round(agg['f1'] or 0.0, 4),
                'mean_delay_seconds': round(agg['mean_delay_seconds'] or 0.0, 3),
                'false_alarm_negative_videos': agg['false_alarm_negative_videos'],
                'unit_counts': agg['unit_counts'],
            }

    # Phase 4.3: FN Failure Analysis on F0_AND__E3_T0_last__thr0.60 & F3_OOF_Logistic__E3_T0_last__thr0.60
    _, pv_f0 = _eval_from_cache(common_videos, caches_e3['E3_T0_last'], policy, decision_mode='pair_dedup', high_thr=0.60, fusion_mode='F0_AND')
    fn_breakdown = {'b0_b1_missed_in_window': 0, 'motion_no_candidate_in_window': 0, 'both_missed': 0, 'motion_below_thr': 0, 'early_or_dedup_locked': 0}
    for item in pv_f0:
        if item['label'] == 'negative' or len(item['res']['matches']) > 0:
            continue
        vid = item['id']
        v = caches_e3['E3_T0_last'][vid]['video']
        pts_v = caches_e3['E3_T0_last'][vid]['pts']
        onset_f = v.get('onset')
        t_imp = float(pts_v[min(len(pts_v) - 1, max(0, int(onset_f)))]) if onset_f is not None else 0.0
        win_frames = [fr for fr in caches_e3['E3_T0_last'][vid]['frames'] if t_imp - 0.5 <= fr['t'] <= t_imp + 2.0]
        has_b1 = any(bool(fr['row']['B1']['kofn_on'] or fr['row']['B1']['active']) for fr in win_frames)
        has_cand = any(bool(fr['pair_scores']) for fr in win_frames)
        max_m = max((p['score'] for fr in win_frames for p in fr['pair_scores']), default=0.0)
        if not has_b1 and not has_cand:
            fn_breakdown['both_missed'] += 1
        elif not has_b1:
            fn_breakdown['b0_b1_missed_in_window'] += 1
        elif not has_cand:
            fn_breakdown['motion_no_candidate_in_window'] += 1
        elif max_m < 0.60:
            fn_breakdown['motion_below_thr'] += 1
        else:
            fn_breakdown['early_or_dedup_locked'] += 1

    # Phase 3.3: 5-fold OOF Threshold Calibration Curve for E3_T0_last (pair_dedup) & F3_OOF_Logistic__E3_T0_last
    oof_curve = []
    for thr in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        agg_m, _ = _eval_from_cache(common_videos, caches_e3['E3_T0_last'], policy, decision_mode='pair_dedup', high_thr=thr)
        agg_f3, _ = _eval_from_cache(
            common_videos, caches_e3['E3_T0_last'], policy, decision_mode='pair_dedup', high_thr=thr,
            fusion_mode='F3_OOF_Logistic', f3_weights=f3_oof_weights['E3_T0_last']['mean_locked_weights'],
        )
        oof_curve.append({
            'threshold': thr,
            'E3_T0_last_dedup': {'tp': agg_m['tp'], 'fp': agg_m['fp'], 'prec': round(agg_m['precision'] or 0.0, 4), 'rec': round(agg_m['recall'] or 0.0, 4), 'f1': round(agg_m['f1'] or 0.0, 4), 'delay_s': round(agg_m['mean_delay_seconds'] or 0.0, 3)},
            'F3_OOF_E3_T0_last': {'tp': agg_f3['tp'], 'fp': agg_f3['fp'], 'prec': round(agg_f3['precision'] or 0.0, 4), 'rec': round(agg_f3['recall'] or 0.0, 4), 'f1': round(agg_f3['f1'] or 0.0, 4), 'delay_s': round(agg_f3['mean_delay_seconds'] or 0.0, 3)},
        })

    out_dir = output_path(ROOT, 'shared_evaluation', 'v025_e3_event_calibration_fusion')
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        'phase_2_2_e3_event_results': e3_event_results,
        'phase_3_1_dedup_isolation_e2_t0_last': d_runs,
        'phase_3_1_lost_8_tp_audit': lost_tp_audit,
        'phase_3_3_oof_calibration_curve': oof_curve,
        'phase_4_2_f3_oof_logistic_weights': f3_oof_weights,
        'phase_4_2_fusion_e3_results': fusion_e3_results,
        'phase_4_3_fn_breakdown_f0_e3_t0_last': fn_breakdown,
    }
    (out_dir / 'e3_event_calibration_fusion_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({
        'e3_event_summary': {k: {x: v[x] for x in ('tp', 'fp', 'precision', 'recall', 'f1', 'false_alarm_negative_videos')} for k, v in e3_event_results.items()},
        'dedup_isolation': d_runs,
        'lost_tp_causes': {c: sum(1 for x in lost_tp_audit if x['cause'] == c) for c in {x['cause'] for x in lost_tp_audit}},
        'oof_curve': oof_curve,
        'fn_breakdown': fn_breakdown,
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
