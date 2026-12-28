"""Phase 8: Controlled Retraining (E1, E2) and Ablations on Human-Verified Dataset."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_and_eval_temporal import (
    DEFAULT_SEEDS,
    _aggregate_seed_runs,
    _evaluate_b2_heuristic_on_val,
    train_and_eval,
)
from src.storage_paths import output_path


def main() -> None:
    v024_path = ROOT / 'outputs/data_audits/v024_human_verified_preimpact/temporal_data.json'
    v024_records = json.loads(v024_path.read_text(encoding='utf-8'))['records']

    # E1: Human-Verified labels WITHOUT pre_impact_hard_negative (clean comparison to v021 E0)
    e1_records = [r for r in v024_records if r.get('label_provenance') != 'pre_impact_hard_negative']

    modes = ['shortcut_only', 't0_last', 't0_agg', 'b3_gru', 'b3_gru_time_aware']
    e1_results = {}
    for m in modes:
        sruns = [train_and_eval(e1_records, m, epochs=40, seed=s) for s in DEFAULT_SEEDS]
        e1_results[m] = _aggregate_seed_runs(sruns)
    e1_results['b2_motion_rules'] = _evaluate_b2_heuristic_on_val(e1_records)

    # E2: Human-Verified labels WITH pre_impact_hard_negative
    e2_results = {}
    best_e2 = {}
    for m in modes:
        sruns = [train_and_eval(v024_records, m, epochs=40, seed=s) for s in DEFAULT_SEEDS]
        e2_results[m] = _aggregate_seed_runs(sruns)
        best_e2[m] = max(sruns, key=lambda r: (r['val_pr_auc'], -r['best_val_bce']))
    e2_results['b2_motion_rules'] = _evaluate_b2_heuristic_on_val(v024_records)

    # Save canonical v002_human_verified checkpoints
    t0_dir = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='T0')
    b3_dir = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='B3')
    t0_dir.mkdir(parents=True, exist_ok=True)
    b3_dir.mkdir(parents=True, exist_ok=True)

    for m in ('t0_last', 't0_agg'):
        br = best_e2[m]
        torch.save(br['_state_dict'], t0_dir / f'{m}_best.pt')
        (t0_dir / f'{m}_scaler.json').write_text(json.dumps(br['_scaler_state'], indent=2), encoding='utf-8')
    torch.save(best_e2['t0_agg']['_state_dict'], t0_dir / 'best.pt')
    (t0_dir / 'scaler.json').write_text(json.dumps(best_e2['t0_agg']['_scaler_state'], indent=2), encoding='utf-8')

    for m in ('b3_gru', 'b3_gru_time_aware'):
        br = best_e2[m]
        torch.save(br['_state_dict'], b3_dir / f'{m}_best.pt')
        (b3_dir / f'{m}_scaler.json').write_text(json.dumps(br['_scaler_state'], indent=2), encoding='utf-8')
    torch.save(best_e2['b3_gru']['_state_dict'], b3_dir / 'best.pt')
    (b3_dir / 'scaler.json').write_text(json.dumps(best_e2['b3_gru']['_scaler_state'], indent=2), encoding='utf-8')

    # Ablation A: Gold-only (51 gold events!) vs Gold + Pseudo-label (114 events)
    gold_only_records = [
        r for r in v024_records
        if not (r['split'] == 'train' and r.get('label_provenance') == 'pseudo_label')
    ]
    ablation_gold_only = {}
    for m in ('t0_last', 't0_agg', 'b3_gru', 'b3_gru_time_aware'):
        sruns = [train_and_eval(gold_only_records, m, epochs=40, seed=s) for s in DEFAULT_SEEDS]
        ablation_gold_only[m] = _aggregate_seed_runs(sruns)

    # Ablation B: Without weak_same_source_negative
    no_ss_records = [
        r for r in v024_records
        if not (r['split'] == 'train' and r.get('label_provenance') == 'weak_same_source_negative')
    ]
    ablation_no_weak_ss = {}
    for m in ('t0_agg', 'b3_gru'):
        sruns = [train_and_eval(no_ss_records, m, epochs=40, seed=s) for s in DEFAULT_SEEDS]
        ablation_no_weak_ss[m] = _aggregate_seed_runs(sruns)

    # Ablation C: Temporal-order shuffle on B3-GRU (8-frame and time-aware)
    ablation_shuffle = {}
    for m in ('b3_gru', 'b3_gru_time_aware'):
        sruns = [train_and_eval(v024_records, m, epochs=40, seed=s, shuffle_time=True) for s in DEFAULT_SEEDS]
        ablation_shuffle[m] = _aggregate_seed_runs(sruns)

    report = {
        'schema_version': 'temporal-retrain-experiment-v2',
        'dataset_path': str(v024_path.relative_to(ROOT)).replace('\\', '/'),
        'e1_human_verified_no_preimpact': e1_results,
        'e2_human_verified_with_preimpact': e2_results,
        'ablation_gold_only_51_events': ablation_gold_only,
        'ablation_without_weak_same_source': ablation_no_weak_ss,
        'ablation_temporal_order_shuffle': ablation_shuffle,
    }
    for b_id, b_dir, b_name in [
        ('T0', t0_dir, 'T0 Windowed MLP Pair Verifier (Human-Verified v002)'),
        ('B3', b3_dir, 'B3 Causal GRU Pair Verifier (Human-Verified v002)'),
    ]:
        (b_dir / 'experiment.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        (b_dir / 'artifact_identity.json').write_text(
            json.dumps({
                'run_id': f'{b_id.lower()}_v002_human_verified',
                'baseline': b_id,
                'version': b_dir.name,
                'name': b_name,
                'category': 'baseline',
                'status': 'RETRAINED_HUMAN_VERIFIED',
            }, indent=2, ensure_ascii=False),
            encoding='utf-8',
        )

    summary = {
        'E1_no_preimpact': {
            m: {'val_pr_auc': v.get('val_pr_auc'), 'val_f1_0_5': v.get('val_f1_at_0_5') or v.get('at_threshold_0_5', {}).get('f1'), 'clean_pr_auc': v.get('clean_val_pr_auc')}
            for m, v in e1_results.items()
        },
        'E2_with_preimpact': {
            m: {'val_pr_auc': v.get('val_pr_auc'), 'val_f1_0_5': v.get('val_f1_at_0_5') or v.get('at_threshold_0_5', {}).get('f1'), 'clean_pr_auc': v.get('clean_val_pr_auc')}
            for m, v in e2_results.items()
        },
        'ablation_gold_only_51_events': {
            m: {'val_pr_auc': v['val_pr_auc'], 'val_f1_0_5': v['val_f1_at_0_5']}
            for m, v in ablation_gold_only.items()
        },
        'ablation_shuffle': {
            m: {'val_pr_auc': v['val_pr_auc'], 'val_f1_0_5': v['val_f1_at_0_5']}
            for m, v in ablation_shuffle.items()
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
