"""P1 Phase 8: E3 Targeted Retraining on v026_hardneg_release (with 143 near-miss negatives) & Common Eval."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_common_pair_benchmark import _b2_scores, _eval_subset, _score_checkpoint_on_records
from scripts.train_and_eval_temporal import DEFAULT_SEEDS, _aggregate_seed_runs, _confusion_and_f1, train_and_eval
from src.storage_paths import output_path


def main() -> None:
    v026_recs = json.loads((ROOT / 'outputs/data_audits/v026_hardneg_release/temporal_data.json').read_text(encoding='utf-8'))['records']
    reconcile = json.loads((ROOT / 'outputs/data_audits/v025_common_dev_benchmark/reconciliation_report.json').read_text(encoding='utf-8'))
    common_groups = set(reconcile['common_pair_val_groups'])

    modes = ['t0_last', 't0_agg', 'b3_gru', 'b3_gru_time_aware']
    e3_results = {}
    best_e3 = {}
    for m in modes:
        sruns = [train_and_eval(v026_recs, m, epochs=40, seed=s) for s in DEFAULT_SEEDS]
        e3_results[m] = _aggregate_seed_runs(sruns)
        best_e3[m] = max(sruns, key=lambda r: (r['val_pr_auc'], -r['best_val_bce']))

    # Save canonical v003_hardneg_nearmiss checkpoints
    t0_dir = output_path(ROOT, 'baseline', 'v003_hardneg_nearmiss', baseline='T0')
    b3_dir = output_path(ROOT, 'baseline', 'v003_hardneg_nearmiss', baseline='B3')
    t0_dir.mkdir(parents=True, exist_ok=True)
    b3_dir.mkdir(parents=True, exist_ok=True)

    for m in ('t0_last', 't0_agg'):
        br = best_e3[m]
        torch.save(br['_state_dict'], t0_dir / f'{m}_best.pt')
        (t0_dir / f'{m}_scaler.json').write_text(json.dumps(br['_scaler_state'], indent=2), encoding='utf-8')
    for m in ('b3_gru', 'b3_gru_time_aware'):
        br = best_e3[m]
        torch.save(br['_state_dict'], b3_dir / f'{m}_best.pt')
        (b3_dir / f'{m}_scaler.json').write_text(json.dumps(br['_scaler_state'], indent=2), encoding='utf-8')

    # Fair evaluation of E2 vs E3 vs B2 on v026 common val groups (including near_miss_negative subset!)
    common_val_v026 = [r for r in v026_recs if r['split'] == 'val' and r['group_id'] in common_groups]
    ys = [int(r['label']) for r in common_val_v026]
    idx_all = list(range(len(common_val_v026)))
    idx_nearmiss_vs_pos = [i for i, r in enumerate(common_val_v026) if r['label'] == 1 or r['label_provenance'] == 'near_miss_negative']

    t0_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='T0')
    b3_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='B3')

    compare_models = {
        'B2_Motion_Rules': ('b2', None, None),
        'E2_T0_agg': ('t0_agg', t0_e2 / 't0_agg_best.pt', t0_e2 / 't0_agg_scaler.json'),
        'E2_B3_GRU': ('b3_gru', b3_e2 / 'b3_gru_best.pt', b3_e2 / 'b3_gru_scaler.json'),
        'E3_T0_last': ('t0_last', t0_dir / 't0_last_best.pt', t0_dir / 't0_last_scaler.json'),
        'E3_T0_agg': ('t0_agg', t0_dir / 't0_agg_best.pt', t0_dir / 't0_agg_scaler.json'),
        'E3_B3_GRU': ('b3_gru', b3_dir / 'b3_gru_best.pt', b3_dir / 'b3_gru_scaler.json'),
        'E3_B3_TimeAware': ('b3_gru_time_aware', b3_dir / 'b3_gru_time_aware_best.pt', b3_dir / 'b3_gru_time_aware_scaler.json'),
    }

    common_eval = {}
    for name, (mode, ckpt, sc) in compare_models.items():
        probs = _b2_scores(common_val_v026) if mode == 'b2' else _score_checkpoint_on_records(mode, ckpt, sc, common_val_v026)
        common_eval[name] = {
            'all_v026_common': _eval_subset(common_val_v026, probs, idx_all, 0.50),
            'pos_vs_near_miss_neg': _eval_subset(common_val_v026, probs, idx_nearmiss_vs_pos, 0.50),
        }

    out = {
        'schema_version': 'e3-hardneg-retrain-v1',
        'e3_3seed_results': {m: {'val_pr_auc': v['val_pr_auc'], 'val_f1_0_5': v['val_f1_at_0_5']} for m, v in e3_results.items()},
        'e2_vs_e3_on_v026_common_val': {
            k: {
                'pr_auc_all': v['all_v026_common']['pr_auc'],
                'f1_0_5_all': v['all_v026_common']['at_0_5']['f1'],
                'pr_auc_vs_near_miss': v['pos_vs_near_miss_neg']['pr_auc'],
                'f1_0_5_vs_near_miss': v['pos_vs_near_miss_neg']['at_0_5']['f1'],
            }
            for k, v in common_eval.items()
        },
    }
    (t0_dir / 'experiment.json').write_text(json.dumps({'e3': e3_results, 'common_eval': common_eval}, indent=2), encoding='utf-8')
    (b3_dir / 'experiment.json').write_text(json.dumps({'e3': e3_results, 'common_eval': common_eval}, indent=2), encoding='utf-8')
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
