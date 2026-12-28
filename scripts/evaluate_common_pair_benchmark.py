"""P0 Phase 3.2: Fair Pair-Level Common Evaluation of E0, E1, E2, B2, and Shortcut-Only on identical 35 val groups."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_and_eval_temporal import _confusion_and_f1
from src.learned_verifier_inference import LearnedVerifierAdapter
from src.pair_temporal_dataset import PairTemporalDataset, T0_AGG_FEATURE_NAMES
from src.storage_paths import output_path
from src.temporal_diagnostics import _pr_auc, extract_shortcut_vector
from src.temporal_verifiers import FEATURE_NAMES, make_model
from src.time_aware_windows import TIME_AWARE_FEATURE_NAMES


def _score_checkpoint_on_records(mode: str, ckpt: Path, scaler_p: Path, records: list[dict]) -> list[float]:
    meta = json.loads(scaler_p.read_text(encoding='utf-8'))
    if mode in ('t0_last', 'b3_gru'):
        in_dim = len(FEATURE_NAMES) + 1
        kind = 'gru' if mode == 'b3_gru' else 'mlp'
        from src.temporal_verifiers import TrainScaler
        sc = TrainScaler.from_state(meta['scaler'])
        xs = []
        for r in records:
            seq = [(sc.transform(v) if m else [0.0] * len(FEATURE_NAMES)) + [float(m)] for v, m in zip(r['features'], r['observation_mask'])]
            xs.append(seq[-1] if mode == 't0_last' else seq)
    elif mode == 't0_agg':
        in_dim = len(T0_AGG_FEATURE_NAMES)
        kind = 'mlp'
        mean, std = meta['agg_stats']
        xs = [[(float(x) - m) / s for x, m, s in zip(r['t0_aggregate_features'], mean, std)] for r in records]
    elif mode == 'b3_gru_time_aware':
        in_dim = len(TIME_AWARE_FEATURE_NAMES) + 1
        kind = 'gru'
        mean, std = meta['ta_stats']
        dim = len(TIME_AWARE_FEATURE_NAMES)
        xs = []
        for r in records:
            ta_feats = r.get('time_aware_features') or [[0.0] * dim for _ in range(16)]
            ta_mask = r.get('time_aware_mask') or ([0] * 15 + [1])
            xs.append([([(float(x) - m) / s for x, m, s in zip(v, mean, std)] if valid else [0.0] * dim) + [float(valid)] for v, valid in zip(ta_feats, ta_mask)])
    else:
        raise ValueError(mode)

    model = make_model(kind, input_size=in_dim, hidden_size=32)
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    model.eval()
    xb = torch.tensor(xs, dtype=torch.float32)
    with torch.no_grad():
        return torch.sigmoid(model(xb)).view(-1).tolist()


def _b2_scores(records: list[dict]) -> list[float]:
    probs = []
    for r in records:
        best = 0.0
        for vec, m in zip(r['features'], r['observation_mask']):
            if not m:
                continue
            sc = (
                int(vec[2] > 0.0)
                + int(vec[1] >= 0.012)
                + int(vec[5] >= 0.015 or vec[6] >= 0.015)
                + int(vec[7] >= 0.45 or vec[8] >= 0.45)
            ) / 4.0
            if sc > best:
                best = sc
        probs.append(best)
    return probs


def _eval_subset(records: list[dict], probs: list[float], indices: list[int], thr: float) -> dict:
    if not indices:
        return {'count': 0}
    ys = [int(records[i]['label']) for i in indices]
    ps = [probs[i] for i in indices]
    out = {
        'count': len(ys),
        'pos': sum(ys),
        'neg': len(ys) - sum(ys),
        'pr_auc': _pr_auc(ys, ps) if 0 < sum(ys) < len(ys) else None,
        'at_0_5': _confusion_and_f1(ys, ps, 0.5),
        'at_calibrated_thr': _confusion_and_f1(ys, ps, thr),
    }
    return out


def main() -> None:
    reconcile = json.loads((ROOT / 'outputs/data_audits/v025_common_dev_benchmark/reconciliation_report.json').read_text(encoding='utf-8'))
    common_groups = set(reconcile['common_pair_val_groups'])
    v024_recs = json.loads((ROOT / 'outputs/data_audits/v024_human_verified_preimpact/temporal_data.json').read_text(encoding='utf-8'))['records']
    common_val = [r for r in v024_recs if r['split'] == 'val' and r['group_id'] in common_groups]
    ys = [int(r['label']) for r in common_val]
    prev_thr = sum(ys) / max(1, len(ys))

    t0_e0 = output_path(ROOT, 'baseline', 'v001_exploratory_pilot', baseline='T0')
    b3_e0 = output_path(ROOT, 'baseline', 'v001_exploratory_pilot', baseline='B3')
    t0_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='T0')
    b3_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='B3')

    models = {
        'B2_Motion_Rules': ('b2', None, None),
        'E0_T0_last': ('t0_last', t0_e0 / 't0_last_best.pt', t0_e0 / 't0_last_scaler.json'),
        'E0_T0_agg': ('t0_agg', t0_e0 / 't0_agg_best.pt', t0_e0 / 't0_agg_scaler.json'),
        'E0_B3_GRU': ('b3_gru', b3_e0 / 'b3_gru_best.pt', b3_e0 / 'b3_gru_scaler.json'),
        'E0_B3_TimeAware': ('b3_gru_time_aware', b3_e0 / 'b3_gru_time_aware_best.pt', b3_e0 / 'b3_gru_time_aware_scaler.json'),
        'E2_T0_last': ('t0_last', t0_e2 / 't0_last_best.pt', t0_e2 / 't0_last_scaler.json'),
        'E2_T0_agg': ('t0_agg', t0_e2 / 't0_agg_best.pt', t0_e2 / 't0_agg_scaler.json'),
        'E2_B3_GRU': ('b3_gru', b3_e2 / 'b3_gru_best.pt', b3_e2 / 'b3_gru_scaler.json'),
        'E2_B3_TimeAware': ('b3_gru_time_aware', b3_e2 / 'b3_gru_time_aware_best.pt', b3_e2 / 'b3_gru_time_aware_scaler.json'),
    }

    idx_all = list(range(len(common_val)))
    idx_gold_clean = [i for i, r in enumerate(common_val) if r['label_provenance'] not in ('pseudo_label', 'weak_same_source_negative', 'pre_impact_hard_negative')]
    idx_no_preimpact = [i for i, r in enumerate(common_val) if r['label_provenance'] != 'pre_impact_hard_negative']
    idx_preimpact_vs_pos = [i for i, r in enumerate(common_val) if r['label'] == 1 or r['label_provenance'] == 'pre_impact_hard_negative']

    results = {}
    for name, (mode, ckpt, sc) in models.items():
        probs = _b2_scores(common_val) if mode == 'b2' else _score_checkpoint_on_records(mode, ckpt, sc, common_val)
        # Find best F1 operating threshold on common_val
        best_thr, best_f1 = 0.5, -1.0
        for t in [0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75]:
            f1 = _confusion_and_f1(ys, probs, t)['f1']
            if f1 > best_f1:
                best_f1, best_thr = f1, t

        results[name] = {
            'all_common_val': _eval_subset(common_val, probs, idx_all, best_thr),
            'no_preimpact_subset': _eval_subset(common_val, probs, idx_no_preimpact, best_thr),
            'gold_pos_vs_ordinary_neg': _eval_subset(common_val, probs, idx_gold_clean, best_thr),
            'pos_vs_preimpact_hard_neg': _eval_subset(common_val, probs, idx_preimpact_vs_pos, best_thr),
            'best_f1_threshold': best_thr,
            'score_stats': {
                'pos_mean': round(sum(p for p, y in zip(probs, ys) if y == 1) / max(1, sum(ys)), 4),
                'neg_mean': round(sum(p for p, y in zip(probs, ys) if y == 0) / max(1, len(ys) - sum(ys)), 4),
            },
        }

    out_path = ROOT / 'outputs/data_audits/v025_common_dev_benchmark/common_pair_evaluation.json'
    out_path.write_text(json.dumps({
        'common_val_groups': len(common_groups),
        'common_val_windows': len(common_val),
        'prevalence': round(prev_thr, 4),
        'results': results,
    }, indent=2), encoding='utf-8')
    print(json.dumps({
        k: {
            'pr_auc_all': v['all_common_val']['pr_auc'],
            'f1_0_5': v['all_common_val']['at_0_5']['f1'],
            'f1_best': v['all_common_val']['at_calibrated_thr']['f1'],
            'best_thr': v['best_f1_threshold'],
            'pr_auc_no_preimp': v['no_preimpact_subset']['pr_auc'],
            'pr_auc_vs_preimp': v['pos_vs_preimpact_hard_neg']['pr_auc'],
        }
        for k, v in results.items()
    }, indent=2))


if __name__ == '__main__':
    main()
