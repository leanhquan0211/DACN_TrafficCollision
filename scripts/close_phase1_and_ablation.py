"""Phase 1 Closeout & Phase 2.3 Ordered/Shuffled Temporal Ablation on v026."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_common_pair_benchmark import _b2_scores, _score_checkpoint_on_records
from scripts.evaluate_precision import load_video
from scripts.score_expanded_development import scene_edges
from scripts.train_and_eval_temporal import DEFAULT_SEEDS, _aggregate_seed_runs, _confusion_and_f1, train_and_eval
from src.expanded_event_evaluator import aggregate, score_episode_window
from src.learned_verifier_inference import LearnedVerifierAdapter
from src.pair_event_decision import PairEpisodeTracker
from src.storage_paths import output_path
from src.temporal_diagnostics import _pr_auc


def _average_precision(labels: list[int], scores: list[float]) -> float:
    """Exact step-wise Average Precision (AP = sum_n (R_n - R_{n-1}) * P_n)."""
    total_pos = sum(1 for y in labels if y == 1)
    if total_pos == 0:
        return 0.0
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    tp = 0
    fp = 0
    prev_r = 0.0
    ap = 0.0
    i = 0
    while i < len(order):
        j = i
        sc = scores[order[i]]
        while j < len(order) and scores[order[j]] == sc:
            if labels[order[j]] == 1:
                tp += 1
            else:
                fp += 1
            j += 1
        r = tp / total_pos
        p = tp / (tp + fp)
        ap += (r - prev_r) * p
        prev_r = r
        i = j
    return round(float(ap), 4)


def _pair_metrics(records: list[dict], probs: list[float]) -> dict:
    ys = [int(r['label']) for r in records]
    ap = _average_precision(ys, probs)
    trap_pr_auc = round(float(_pr_auc(ys, probs)), 4)
    at_0_5 = _confusion_and_f1(ys, probs, 0.50)
    best_thr, best_m = max(
        ((t, _confusion_and_f1(ys, probs, t)) for t in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]),
        key=lambda x: (x[1]['f1'], x[1]['precision']),
    )
    return {
        'n': len(ys),
        'pos': sum(ys),
        'neg': len(ys) - sum(ys),
        'average_precision': ap,
        'trapezoidal_pr_auc': trap_pr_auc,
        'f1_at_0_5': at_0_5['f1'],
        'precision_at_0_5': at_0_5['precision'],
        'recall_at_0_5': at_0_5['recall'],
        'f1_best_non_deployable': best_m['f1'],
        'best_thr_non_deployable': best_thr,
    }


def _load_source_groups_from_b0() -> tuple[set[str], set[str]]:
    """Inspect B0 historical train/val image manifests or dataset YAMLs if present."""
    b0_train, b0_val = set(), set()
    # Check v011 development batch & governance report for B0 exposure
    gov_p = ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready/data_governance_full.json'
    if gov_p.is_file():
        gov = json.loads(gov_p.read_text(encoding='utf-8'))
        for k, v in gov.items():
            if isinstance(v, list) and 'b0' in k.lower() and 'train' in k.lower():
                b0_train.update(str(x) for x in v)
    # Also check accident metadata-real.csv split_geo_aware/split
    v011 = json.loads((output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json').read_text(encoding='utf-8'))
    for v in v011['videos']:
        if v.get('dataset') == 'accident':
            # v011 ACCIDENT clips come from author-train (which B0 image detector also trained on)
            b0_train.add(v['id'])
    return b0_train, b0_val


def main() -> None:
    reconcile = json.loads((ROOT / 'outputs/data_audits/v025_common_dev_benchmark/reconciliation_report.json').read_text(encoding='utf-8'))
    v021_recs = json.loads((ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready/temporal_data.json').read_text(encoding='utf-8'))['records']
    v023_recs = json.loads((ROOT / 'outputs/data_audits/v023_human_verified_release/temporal_data.json').read_text(encoding='utf-8'))['records']
    v024_recs = json.loads((ROOT / 'outputs/data_audits/v024_human_verified_preimpact/temporal_data.json').read_text(encoding='utf-8'))['records']
    v026_data = json.loads((ROOT / 'outputs/data_audits/v026_hardneg_release/temporal_data.json').read_text(encoding='utf-8'))
    v026_recs = v026_data['records']
    v026_manifest = json.loads((ROOT / 'outputs/data_audits/v026_hardneg_release/near_miss_and_recovery_report.json').read_text(encoding='utf-8'))

    # 1.1 Near-miss provenance & motion check
    nm_recs = [r for r in v026_recs if r.get('label_provenance') == 'near_miss_negative']
    nm_videos = sorted({r['video_id'] for r in nm_recs})
    nm_groups = sorted({r['group_id'] for r in nm_recs})
    nm_pairs = sorted({(r['video_id'], tuple(sorted(str(x) for x in (r.get('track_ids') or r.get('pair_track_ids') or [r.get('pair_id', '')])))) for r in nm_recs})
    nm_train = sum(1 for r in nm_recs if r['split'] == 'train')
    nm_val = sum(1 for r in nm_recs if r['split'] == 'val')

    common_dev_ids = set(reconcile['common_dev_video_ids'])
    common_pair_val_groups = set(reconcile['common_pair_val_groups'])
    nm_in_eval_75 = sorted(set(nm_videos) & common_dev_ids)

    # Motion stats of the 143 near-miss windows
    # features order in pair_temporal_dataset:
    # 0: iou, 1: dist_norm, 2: closing_speed, 3: rel_speed, ...
    dists, closings, ious, rule_scores = [], [], [], []
    for r in nm_recs:
        obs_vecs = [v for v, m in zip(r['features'], r['observation_mask']) if m]
        if not obs_vecs:
            continue
        dists.append(min(v[1] for v in obs_vecs))
        closings.append(max(v[2] for v in obs_vecs))
        ious.append(max(v[0] for v in obs_vecs))
        rule_scores.append(max(
            (int(v[2] > 0.0) + int(v[1] >= 0.012) + int(v[5] >= 0.015 or v[6] >= 0.015) + int(v[7] >= 0.008 or v[8] >= 0.008 or v[9] >= 0.08 or v[10] >= 0.08)) / 4.0
            for v in obs_vecs
        ))

    phase1_1 = {
        'near_miss_window_count': len(nm_recs),
        'unique_videos': len(nm_videos),
        'unique_source_groups': len(nm_groups),
        'unique_pairs': len(nm_pairs),
        'train_count': nm_train,
        'val_count': nm_val,
        'eval_75_overlap_videos': nm_in_eval_75,
        'terminology': 'heuristically_mined_hard_negatives (weak near-miss candidates; NOT human-verified negative)',
        'provenance_counts_v026': v026_manifest.get('v026_provenance_counts', {}),
        'motion_distribution_in_143_windows': {
            'min_dist_norm_median': round(float(statistics.median(dists)), 4) if dists else None,
            'min_dist_norm_max': round(float(max(dists)), 4) if dists else None,
            'max_closing_speed_median': round(float(statistics.median(closings)), 4) if closings else None,
            'max_iou_median': round(float(statistics.median(ious)), 4) if ious else None,
            'max_iou_gt_0_count': sum(1 for x in ious if x > 0.0),
            'b2_rule_score_gte_0_5_count': sum(1 for x in rule_scores if x >= 0.50),
        },
    }

    # 1.2 Exact overlap checks across E0, E1, E2, E3
    def _groups(recs: list[dict], split: str) -> set[str]:
        return {r['group_id'] for r in recs if r['split'] == split}

    def _videos(recs: list[dict], split: str) -> set[str]:
        return {r['video_id'] for r in recs if r['split'] == split}

    v026_val_groups = _groups(v026_recs, 'val')
    hr_list = json.loads((ROOT / 'data/reviews/b2_pair_visual_review_batch_v1.json').read_text(encoding='utf-8'))['decisions']
    hr_raw = {d['video']: d for d in hr_list}
    hr_videos = {d.get('raw_video_id') or d['video'].split('__')[0] for d in hr_list}
    b0_train_vids, _ = _load_source_groups_from_b0()

    overlap_report = {}
    for ename, recs in [('E0_v021', v021_recs), ('E1_v023', v023_recs), ('E2_v024', v024_recs), ('E3_v026', v026_recs)]:
        tr_g = _groups(recs, 'train')
        tr_v = _videos(recs, 'train')
        overlap_report[ename] = {
            'train_groups': len(tr_g),
            'train_videos': len(tr_v),
            'overlap_with_35_common_val_groups': sorted(tr_g & common_pair_val_groups),
            'overlap_with_v026_val_groups': sorted(tr_g & v026_val_groups),
            'overlap_with_75_dev_eval_videos': sorted(tr_v & common_dev_ids),
            'overlap_with_human_review_videos_count': len(tr_v & hr_videos),
            'overlap_with_b0_accident_sources_count': len(tr_v & b0_train_vids),
        }

    # Complete E0/E1/E2/E3 pair-level table on identical 35 common val groups (v024 GT) & v026 common val groups
    common_val_v024 = [r for r in v024_recs if r['split'] == 'val' and r['group_id'] in common_pair_val_groups]
    common_val_v026 = [r for r in v026_recs if r['split'] == 'val' and r['group_id'] in common_pair_val_groups]

    t0_e0 = output_path(ROOT, 'baseline', 'v001_exploratory_pilot', baseline='T0')
    b3_e0 = output_path(ROOT, 'baseline', 'v001_exploratory_pilot', baseline='B3')
    t0_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='T0')
    b3_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='B3')
    t0_e3 = output_path(ROOT, 'baseline', 'v003_hardneg_nearmiss', baseline='T0')
    b3_e3 = output_path(ROOT, 'baseline', 'v003_hardneg_nearmiss', baseline='B3')

    # Check if E1 checkpoints exist separately (v002_human_verified stored E2; E1 was in experiment.json)
    pair_models = {
        'B2_Motion_Rules': ('b2', None, None, 'deterministic_rule'),
        'E0_T0_last': ('t0_last', t0_e0 / 't0_last_best.pt', t0_e0 / 't0_last_scaler.json', 'selected_ckpt_3seed_best'),
        'E0_T0_agg': ('t0_agg', t0_e0 / 't0_agg_best.pt', t0_e0 / 't0_agg_scaler.json', 'selected_ckpt_3seed_best'),
        'E0_B3_GRU': ('b3_gru', b3_e0 / 'b3_gru_best.pt', b3_e0 / 'b3_gru_scaler.json', 'selected_ckpt_3seed_best'),
        'E0_B3_TimeAware': ('b3_gru_time_aware', b3_e0 / 'b3_gru_time_aware_best.pt', b3_e0 / 'b3_gru_time_aware_scaler.json', 'selected_ckpt_3seed_best'),
        'E2_T0_last': ('t0_last', t0_e2 / 't0_last_best.pt', t0_e2 / 't0_last_scaler.json', 'selected_ckpt_3seed_best'),
        'E2_T0_agg': ('t0_agg', t0_e2 / 't0_agg_best.pt', t0_e2 / 't0_agg_scaler.json', 'selected_ckpt_3seed_best'),
        'E2_B3_GRU': ('b3_gru', b3_e2 / 'b3_gru_best.pt', b3_e2 / 'b3_gru_scaler.json', 'selected_ckpt_3seed_best'),
        'E2_B3_TimeAware': ('b3_gru_time_aware', b3_e2 / 'b3_gru_time_aware_best.pt', b3_e2 / 'b3_gru_time_aware_scaler.json', 'selected_ckpt_3seed_best'),
        'E3_T0_last': ('t0_last', t0_e3 / 't0_last_best.pt', t0_e3 / 't0_last_scaler.json', 'selected_ckpt_3seed_best'),
        'E3_T0_agg': ('t0_agg', t0_e3 / 't0_agg_best.pt', t0_e3 / 't0_agg_scaler.json', 'selected_ckpt_3seed_best'),
        'E3_B3_GRU': ('b3_gru', b3_e3 / 'b3_gru_best.pt', b3_e3 / 'b3_gru_scaler.json', 'selected_ckpt_3seed_best'),
        'E3_B3_TimeAware': ('b3_gru_time_aware', b3_e3 / 'b3_gru_time_aware_best.pt', b3_e3 / 'b3_gru_time_aware_scaler.json', 'selected_ckpt_3seed_best'),
    }

    pair_table_v024 = {}
    pair_table_v026 = {}
    for name, (mode, ckpt, sc, eval_type) in pair_models.items():
        p24 = _b2_scores(common_val_v024) if mode == 'b2' else _score_checkpoint_on_records(mode, ckpt, sc, common_val_v024)
        p26 = _b2_scores(common_val_v026) if mode == 'b2' else _score_checkpoint_on_records(mode, ckpt, sc, common_val_v026)
        m24 = _pair_metrics(common_val_v024, p24)
        m26 = _pair_metrics(common_val_v026, p26)
        m24['eval_type'] = eval_type
        m26['eval_type'] = eval_type
        if mode == 'b2':
            m24['unique_score_values'] = sorted({round(x, 4) for x in p24})
            m24['tie_count_total'] = len(p24) - len(set(p24))
        pair_table_v024[name] = m24
        pair_table_v026[name] = m26

    # 1.4 Timestamp adjustments full stats + Official vs Corrected GT event check
    adj_items = reconcile.get('timestamp_adjustments_summary', {}).get('items', [])
    if not adj_items:
        # Recompute directly from human_review_queue_decisions.json and queue
        q_items = json.loads((ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready/centralized_review_queue.json').read_text(encoding='utf-8'))
        q_map = {x['video']: x for x in q_items}
        signed_deltas = []
        abs_deltas = []
        for qid, dec in hr_raw.items():
            if dec.get('status') == 'verified_positive' and dec.get('actual_impact_s') is not None and qid in q_map:
                orig_s = q_map[qid].get('onset_s')
                if orig_s is not None:
                    d = float(dec['actual_impact_s']) - float(orig_s)
                    signed_deltas.append(d)
                    abs_deltas.append(abs(d))
    else:
        signed_deltas = [float(x['delta_s']) for x in adj_items if x.get('delta_s') is not None]
        abs_deltas = [abs(d) for d in signed_deltas]

    ts_stats = {
        'count': len(abs_deltas),
        'reported_2_451s_is': 'mean_abs_delta_s',
        'mean_signed_delta_s': round(float(statistics.mean(signed_deltas)), 4) if signed_deltas else 0.0,
        'mean_abs_delta_s': round(float(statistics.mean(abs_deltas)), 4) if abs_deltas else 0.0,
        'median_abs_delta_s': round(float(statistics.median(abs_deltas)), 4) if abs_deltas else 0.0,
        'min_abs_delta_s': round(float(min(abs_deltas)), 4) if abs_deltas else 0.0,
        'max_abs_delta_s': round(float(max(abs_deltas)), 4) if abs_deltas else 0.0,
        'abs_delta_gt_0_5s': sum(1 for x in abs_deltas if x > 0.5),
        'abs_delta_gt_1_0s': sum(1 for x in abs_deltas if x > 1.0),
    }

    # Check how many of the 75 dev videos have human-corrected timestamps
    v011 = json.loads((output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json').read_text(encoding='utf-8'))
    common_videos = [v for v in v011['videos'] if v['id'] in common_dev_ids]
    hr_corrected_by_vid = {}
    for qid, dec in hr_raw.items():
        if dec.get('status') == 'verified_positive' and dec.get('actual_impact_s') is not None:
            hr_corrected_by_vid[qid.split('__')[0]] = float(dec['actual_impact_s'])
    overlap_75_hr_corrected = [v['id'] for v in common_videos if v['id'] in hr_corrected_by_vid]

    # 2.3 Ordered vs Shuffled Temporal Ablation on v026 (3 seeds)
    e3_exp = json.loads((b3_e3 / 'experiment.json').read_text(encoding='utf-8'))['e3']
    shuf_gru_runs = [train_and_eval(v026_recs, 'b3_gru', epochs=40, seed=s, shuffle_time=True) for s in DEFAULT_SEEDS]
    shuf_ta_runs = [train_and_eval(v026_recs, 'b3_gru_time_aware', epochs=40, seed=s, shuffle_time=True) for s in DEFAULT_SEEDS]
    shuf_gru_agg = _aggregate_seed_runs(shuf_gru_runs)
    shuf_ta_agg = _aggregate_seed_runs(shuf_ta_runs)

    temporal_ablation_v026 = {
        'dataset': 'v026_hardneg_release (461 train / 135 val, 111/37 groups, 3 seeds)',
        'T0_last_ordered': {'pr_auc': e3_exp['t0_last']['val_pr_auc'], 'f1_0_5': e3_exp['t0_last']['val_f1_at_0_5']},
        'T0_agg_ordered': {'pr_auc': e3_exp['t0_agg']['val_pr_auc'], 'f1_0_5': e3_exp['t0_agg']['val_f1_at_0_5']},
        'B3_GRU_ordered': {'pr_auc': e3_exp['b3_gru']['val_pr_auc'], 'f1_0_5': e3_exp['b3_gru']['val_f1_at_0_5']},
        'B3_GRU_shuffled': {'pr_auc': shuf_gru_agg['val_pr_auc'], 'f1_0_5': shuf_gru_agg['val_f1_at_0_5']},
        'B3_TimeAware_ordered': {'pr_auc': e3_exp['b3_gru_time_aware']['val_pr_auc'], 'f1_0_5': e3_exp['b3_gru_time_aware']['val_f1_at_0_5']},
        'B3_TimeAware_shuffled': {'pr_auc': shuf_ta_agg['val_pr_auc'], 'f1_0_5': shuf_ta_agg['val_f1_at_0_5']},
    }

    out_dir = output_path(ROOT, 'shared_evaluation', 'v024_phase1_and_temporal_ablation')
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        'phase_1_1_near_miss_provenance': phase1_1,
        'phase_1_2_overlap_verification': overlap_report,
        'phase_1_2_3_common_pair_table_v024_gt': pair_table_v024,
        'phase_1_2_3_common_pair_table_v026_gt': pair_table_v026,
        'phase_1_4_timestamp_adjustments': ts_stats,
        'phase_1_4_hr_corrected_in_75_dev_videos': overlap_75_hr_corrected,
        'phase_2_3_temporal_ablation_v026': temporal_ablation_v026,
    }
    (out_dir / 'phase1_and_ablation_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({
        'phase_1_1': phase1_1,
        'overlap_with_75_dev': {k: v['overlap_with_75_dev_eval_videos'] for k, v in overlap_report.items()},
        'overlap_with_v026_val': {k: v['overlap_with_v026_val_groups'] for k, v in overlap_report.items()},
        'ts_stats': ts_stats,
        'hr_corrected_in_75_dev': len(overlap_75_hr_corrected),
        'temporal_ablation_v026': temporal_ablation_v026,
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
