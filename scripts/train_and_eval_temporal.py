"""Phase 6: Comprehensive 3-Seed Exploratory Pilot Training & Ablations for T0-MLP and B3-GRU.

Implements `configs/temporal_eval_protocol_v1.json` and Phase 6 requirements:
- Models: `shortcut_only`, `t0_last`, `t0_agg`, `b3_gru` (8-frame), `b3_gru_time_aware` (16x14 PTS-normalized), and `b2_motion_rules` (heuristic score baseline).
- Multi-seed runs (`20261125`, `20261126`, `20261127`) with mean ± std reporting.
- Early stopping strictly starting at epoch >= 21 (`early_stopping_start_epoch = 21`, `patience = 10`).
- Metrics at both threshold `0.5` and prevalence-calibrated threshold (`~0.2727`), confusion matrix, PR-AUC, event-level positive recall, and breakdown by `label_provenance` (specifically isolating `gold + verified_negative` vs `pseudo_label` and `weak_same_source_negative`).
- Ablations:
  1. With vs. Without `weak_same_source_negative` (evaluated on the identical clean validation subset so both are directly comparable).
  2. Temporal-order shuffle (`b3_gru` and `b3_gru_time_aware`).
  3. Gold-only vs. Gold + Pseudo-label (`--gold-only`, explicitly noting the small-sample limitation of 7 gold events).
  4. Learning curve by fraction of independent training positive events (`25%`, `50%`, `75%`, `100%`).
- Saves canonical pilot checkpoints, scalers, and experiment reports to:
  - `outputs/baselines/04_t0_mlp/v001_exploratory_pilot/`
  - `outputs/baselines/05_b3_gru/v001_exploratory_pilot/`
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pair_temporal_dataset import PairTemporalDataset, T0_AGG_FEATURE_NAMES
from src.storage_paths import output_path
from src.temporal_diagnostics import _pr_auc, extract_shortcut_vector
from src.temporal_verifiers import FEATURE_NAMES, make_model
from src.time_aware_windows import TIME_AWARE_FEATURE_NAMES

DEFAULT_SEEDS = (20261125, 20261126, 20261127)


def _confusion_and_f1(labels: list[int], probs: list[float], threshold: float) -> dict:
    preds = [1 if p >= threshold else 0 for p in probs]
    tp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 1)
    fp = sum(1 for p, y in zip(preds, labels) if p == 1 and y == 0)
    tn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 0)
    fn = sum(1 for p, y in zip(preds, labels) if p == 0 and y == 1)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        'threshold': round(threshold, 4),
        'tp': tp,
        'fp': fp,
        'tn': tn,
        'fn': fn,
        'precision': round(prec, 4),
        'recall': round(rec, 4),
        'f1': round(f1, 4),
    }


def _subset_metrics(rows: list[dict], labels: list[int], probs: list[float], prev_thr: float) -> dict:
    # 1. Clean Val Subset (excludes weak_same_source_negative so with/without ablations compare on identical val samples)
    clean_idx = [i for i, r in enumerate(rows) if r.get('label_provenance') != 'weak_same_source_negative']
    clean_y = [labels[i] for i in clean_idx]
    clean_p = [probs[i] for i in clean_idx]

    # 2. Gold Positive + Verified/Sampled Negative Subset (no pseudo-labels, no weak same-source negatives)
    gold_idx = [
        i for i, r in enumerate(rows)
        if r.get('label_provenance') not in ('pseudo_label', 'weak_same_source_negative')
    ]
    gold_y = [labels[i] for i in gold_idx]
    gold_p = [probs[i] for i in gold_idx]

    # 3. Event-level positive recall on validation (an event is detected if any of its windows >= threshold)
    events = {}
    for r, y, p in zip(rows, labels, probs):
        if y == 1:
            eid = r.get('source_event_id') or f"{r['video_id']}:{r['track_ids']}"
            events[eid] = max(events.get(eid, 0.0), p)
    ev_hit_05 = sum(1 for sc in events.values() if sc >= 0.5)
    ev_hit_prev = sum(1 for sc in events.values() if sc >= prev_thr)

    # 4. False positive rate on weak_same_source_negative vs verified/sampled negatives
    ss_idx = [i for i, r in enumerate(rows) if r.get('label_provenance') == 'weak_same_source_negative']
    ext_neg_idx = [i for i, r in enumerate(rows) if r['label'] == 0 and r.get('label_provenance') != 'weak_same_source_negative']

    return {
        'clean_val_no_weak_ss': {
            'count': len(clean_y),
            'pos_count': sum(clean_y),
            'neg_count': len(clean_y) - sum(clean_y),
            'pr_auc': _pr_auc(clean_y, clean_p),
            'at_0_5': _confusion_and_f1(clean_y, clean_p, 0.5),
            'at_prevalence': _confusion_and_f1(clean_y, clean_p, prev_thr),
        },
        'gold_only_val_subset': {
            'count': len(gold_y),
            'pos_count': sum(gold_y),
            'neg_count': len(gold_y) - sum(gold_y),
            'pr_auc': _pr_auc(gold_y, gold_p),
            'at_0_5': _confusion_and_f1(gold_y, gold_p, 0.5),
            'at_prevalence': _confusion_and_f1(gold_y, gold_p, prev_thr),
        },
        'event_level_val_recall': {
            'distinct_val_pos_events': len(events),
            'events_detected_at_0_5': ev_hit_05,
            'event_recall_at_0_5': round(ev_hit_05 / max(1, len(events)), 4),
            'events_detected_at_prevalence': ev_hit_prev,
            'event_recall_at_prevalence': round(ev_hit_prev / max(1, len(events)), 4),
        },
        'negative_provenance_fp_breakdown': {
            'weak_same_source_neg_count': len(ss_idx),
            'weak_same_source_fp_at_0_5': sum(1 for i in ss_idx if probs[i] >= 0.5),
            'weak_same_source_fp_at_prev': sum(1 for i in ss_idx if probs[i] >= prev_thr),
            'verified_sampled_neg_count': len(ext_neg_idx),
            'verified_sampled_fp_at_0_5': sum(1 for i in ext_neg_idx if probs[i] >= 0.5),
            'verified_sampled_fp_at_prev': sum(1 for i in ext_neg_idx if probs[i] >= prev_thr),
        },
    }


def _evaluate_b2_heuristic_on_val(records: list[dict]) -> dict:
    """Evaluate B2 Motion Rules heuristic score directly on the validation windows."""
    va_rows = [r for r in records if r['split'] == 'val']
    labels = [int(r['label']) for r in va_rows]
    prev_thr = sum(labels) / max(1, len(labels))
    probs = []
    for r in va_rows:
        # Reconstruct peak B2 4-signal heuristic score across valid observations in the 8-frame causal window
        best_score = 0.0
        for vec, m in zip(r['features'], r['observation_mask']):
            if not m:
                continue
            # FEATURE_NAMES: 0:distance, 1:approach, 2:iou, 3:speed_a, 4:speed_b, 5:speed_change_a, 6:speed_change_b, 7:dir_a, 8:dir_b
            overlap = vec[2] > 0.0
            approaching = vec[1] >= 0.012
            speed_chg = (vec[5] >= 0.015) or (vec[6] >= 0.015)
            dir_chg = (vec[7] >= 0.45) or (vec[8] >= 0.45)
            sc = (int(overlap) + int(approaching) + int(speed_chg) + int(dir_chg)) / 4.0
            if sc > best_score:
                best_score = sc
        probs.append(best_score)

    return {
        'mode': 'b2_motion_rules',
        'val_pr_auc': _pr_auc(labels, probs),
        'at_threshold_0_5': _confusion_and_f1(labels, probs, 0.5),
        'at_prevalence_threshold': _confusion_and_f1(labels, probs, prev_thr),
        'subsets': _subset_metrics(va_rows, labels, probs, prev_thr),
    }


def _build_tensors(records: list[dict], mode: str, *, shuffle_time: bool = False, seed: int = 42):
    if mode == 'shortcut_only':
        x_tr = [extract_shortcut_vector(r) for r in records if r['split'] == 'train']
        dim = len(x_tr[0])
        mean = [sum(row[i] for row in x_tr) / len(x_tr) for i in range(dim)]
        std = [(sum((row[i] - mean[i]) ** 2 for row in x_tr) / len(x_tr)) ** 0.5 or 1.0 for i in range(dim)]
        scaler_state = {'mode': mode, 'mean': mean, 'std': std}

        def to_ds(split_name):
            rows = [r for r in records if r['split'] == split_name]
            xs = [[(v - m) / s for v, m, s in zip(extract_shortcut_vector(r), mean, std)] for r in rows]
            ys = [[float(r['label'])] for r in rows]
            ws = [float(r.get('event_balance_weight', 1.0)) for r in rows]
            return (
                TensorDataset(
                    torch.tensor(xs, dtype=torch.float32),
                    torch.tensor(ys, dtype=torch.float32),
                    torch.tensor(ws, dtype=torch.float32),
                ),
                rows,
            )

        return to_ds('train'), to_ds('val'), dim, scaler_state

    train_ds = PairTemporalDataset(records, split='train', mode=mode)
    val_ds = PairTemporalDataset(
        records,
        split='val',
        mode=mode,
        scaler=train_ds.scaler,
        agg_stats=getattr(train_ds, 'agg_stats', None),
    )

    if mode == 't0_agg':
        in_dim = len(T0_AGG_FEATURE_NAMES)
        scaler_state = {'mode': mode, 'feature_names': list(T0_AGG_FEATURE_NAMES), 'agg_stats': train_ds.agg_stats}
    elif mode == 'b3_gru_time_aware':
        in_dim = len(TIME_AWARE_FEATURE_NAMES) + 1
        scaler_state = {'mode': mode, 'feature_names': list(TIME_AWARE_FEATURE_NAMES), 'ta_stats': train_ds.agg_stats}
    else:
        in_dim = len(FEATURE_NAMES) + 1
        scaler_state = {'mode': mode, 'scaler': train_ds.scaler.state()}

    def convert(ds):
        xs, ys, ws = [], [], []
        rng = random.Random(seed)
        for i in range(len(ds)):
            x, y = ds[i]
            if shuffle_time and mode in ('b3_gru', 'b3_gru_time_aware'):
                mask = x[:, -1] > 0.5
                valid_idx = torch.where(mask)[0].tolist()
                perm = valid_idx[:]
                rng.shuffle(perm)
                x = x.clone()
                x[valid_idx] = x[perm]
            xs.append(x)
            ys.append(y)
            ws.append(float(ds.rows[i].get('event_balance_weight', 1.0)))
        return TensorDataset(torch.stack(xs), torch.stack(ys), torch.tensor(ws, dtype=torch.float32)), ds.rows

    return convert(train_ds), convert(val_ds), in_dim, scaler_state


def train_and_eval(
    records: list[dict],
    mode: str,
    *,
    epochs: int = 40,
    early_stopping_start: int = 21,
    patience: int = 10,
    lr: float = 1e-3,
    batch_size: int = 32,
    seed: int = 20261125,
    event_balanced: bool = True,
    shuffle_time: bool = False,
    out_dir: Path | None = None,
    save_prefix: str | None = None,
    epoch_callback=None,
) -> dict:
    from src.training_platform_guard import require_kaggle_training
    require_kaggle_training()
    if early_stopping_start <= 20:
        raise ValueError('early_stopping_start must be > 20 per AGENTS.md')

    random.seed(seed)
    torch.manual_seed(seed)
    t0 = time.perf_counter()

    (tr_ds, _), (va_ds, va_rows), in_dim, scaler_state = _build_tensors(
        records, mode, shuffle_time=shuffle_time, seed=seed
    )
    tr_loader = DataLoader(
        tr_ds, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed)
    )
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    if mode in ('b3_gru', 'b3_gru_time_aware'):
        model = make_model('gru', input_size=in_dim, hidden_size=32)
    elif mode in ('t0_last', 't0_agg'):
        model = make_model('mlp', input_size=in_dim, hidden_size=32)
    elif mode == 'shortcut_only':
        model = nn.Linear(in_dim, 1)
    else:
        raise ValueError(f'Unsupported mode: {mode}')

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss = float('inf')
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb, wb in tr_loader:
            opt.zero_grad()
            logits = model(xb)
            losses = nn.functional.binary_cross_entropy_with_logits(logits, yb, reduction='none').view(-1)
            loss = (losses * wb).mean() if event_balanced else losses.mean()
            loss.backward()
            opt.step()

        model.eval()
        vlosses = []
        with torch.no_grad():
            for xb, yb, _ in va_loader:
                logits = model(xb)
                vlosses.extend(
                    nn.functional.binary_cross_entropy_with_logits(logits, yb, reduction='none').view(-1).tolist()
                )
        vloss = sum(vlosses) / len(vlosses)
        if vloss < best_loss:
            best_loss, best_epoch, stale = vloss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch >= early_stopping_start:
            stale += 1
        if epoch_callback is not None:
            epoch_callback({'epoch':epoch,'val_bce':vloss,'best_epoch':best_epoch,'stale':stale})
        if epoch >= early_stopping_start and stale >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    t_inf0 = time.perf_counter()
    probs, labels = [], []
    with torch.no_grad():
        for xb, yb, _ in va_loader:
            probs.extend(torch.sigmoid(model(xb)).view(-1).tolist())
            labels.extend(int(y) for y in yb.view(-1).tolist())
    inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(1, len(labels))

    prev_thr = sum(labels) / max(1, len(labels))
    cm_05 = _confusion_and_f1(labels, probs, 0.5)
    cm_prev = _confusion_and_f1(labels, probs, prev_thr)
    pr_auc = _pr_auc(labels, probs)
    subsets = _subset_metrics(va_rows, labels, probs, prev_thr)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = save_prefix or f'{mode}_seed{seed}'
        torch.save(best_state, out_dir / f'{tag}.pt')
        (out_dir / f'{tag}_scaler.json').write_text(
            json.dumps(scaler_state, indent=2, ensure_ascii=False), encoding='utf-8'
        )

    return {
        'mode': mode,
        'seed': seed,
        'input_dim': in_dim,
        'shuffle_time': shuffle_time,
        'event_balanced': event_balanced,
        'best_epoch': best_epoch,
        'best_val_bce': round(best_loss, 4),
        'val_precision': cm_05['precision'],
        'val_recall': cm_05['recall'],
        'val_f1': cm_05['f1'],
        'val_pr_auc': pr_auc,
        'at_threshold_0_5': cm_05,
        'at_prevalence_threshold': cm_prev,
        'subsets': subsets,
        'total_seconds': round(time.perf_counter() - t0, 3),
        'inference_ms_per_window': round(inf_ms, 4),
        '_state_dict': best_state,
        '_scaler_state': scaler_state,
    }


def _aggregate_seed_runs(runs: list[dict]) -> dict:
    def _ms(vals: list[float]) -> dict:
        m = statistics.mean(vals)
        s = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return {'mean': round(m, 4), 'std': round(s, 4)}

    clean_runs = []
    for r in runs:
        rc = {k: v for k, v in r.items() if not k.startswith('_')}
        clean_runs.append(rc)

    return {
        'mode': runs[0]['mode'],
        'input_dim': runs[0]['input_dim'],
        'shuffle_time': runs[0]['shuffle_time'],
        'seeds': [r['seed'] for r in runs],
        'val_bce': _ms([r['best_val_bce'] for r in runs]),
        'val_pr_auc': _ms([r['val_pr_auc'] for r in runs]),
        'val_f1_at_0_5': _ms([r['at_threshold_0_5']['f1'] for r in runs]),
        'val_precision_at_0_5': _ms([r['at_threshold_0_5']['precision'] for r in runs]),
        'val_recall_at_0_5': _ms([r['at_threshold_0_5']['recall'] for r in runs]),
        'val_f1_at_prevalence': _ms([r['at_prevalence_threshold']['f1'] for r in runs]),
        'val_precision_at_prevalence': _ms([r['at_prevalence_threshold']['precision'] for r in runs]),
        'val_recall_at_prevalence': _ms([r['at_prevalence_threshold']['recall'] for r in runs]),
        'clean_val_pr_auc': _ms([r['subsets']['clean_val_no_weak_ss']['pr_auc'] for r in runs]),
        'clean_val_f1_at_0_5': _ms([r['subsets']['clean_val_no_weak_ss']['at_0_5']['f1'] for r in runs]),
        'clean_val_f1_at_prevalence': _ms([r['subsets']['clean_val_no_weak_ss']['at_prevalence']['f1'] for r in runs]),
        'gold_subset_pr_auc': _ms([r['subsets']['gold_only_val_subset']['pr_auc'] for r in runs]),
        'event_recall_at_0_5': _ms([r['subsets']['event_level_val_recall']['event_recall_at_0_5'] for r in runs]),
        'event_recall_at_prevalence': _ms([r['subsets']['event_level_val_recall']['event_recall_at_prevalence'] for r in runs]),
        'inference_ms_per_window': _ms([r['inference_ms_per_window'] for r in runs]),
        'per_seed': clean_runs,
    }


def _subsample_train_events(records: list[dict], frac: float, seed: int) -> list[dict]:
    tr_pos_events = sorted({
        r.get('source_event_id') or f"{r['video_id']}:{r['track_ids']}"
        for r in records
        if r['split'] == 'train' and r['label'] == 1
    })
    rng = random.Random(seed)
    k = max(1, int(round(len(tr_pos_events) * frac)))
    chosen = set(rng.sample(tr_pos_events, k))
    out = []
    for r in records:
        if r['split'] == 'train' and r['label'] == 1:
            eid = r.get('source_event_id') or f"{r['video_id']}:{r['track_ids']}"
            if eid not in chosen:
                continue
        out.append(r)
    return out


def run_full_pilot_suite(data_path: Path, t0_dir: Path, b3_dir: Path, *, epochs: int = 40) -> dict:
    payload = json.loads(data_path.read_text(encoding='utf-8'))
    records = payload['records']

    modes = ['shortcut_only', 't0_last', 't0_agg', 'b3_gru', 'b3_gru_time_aware']
    main_comparison = {}
    best_by_mode = {}

    for m in modes:
        seed_runs = [train_and_eval(records, m, epochs=epochs, seed=s) for s in DEFAULT_SEEDS]
        main_comparison[m] = _aggregate_seed_runs(seed_runs)
        # Pick best seed by validation PR-AUC (tie-break lowest val BCE) to save canonical pilot checkpoint
        best_run = max(seed_runs, key=lambda r: (r['val_pr_auc'], -r['best_val_bce']))
        best_by_mode[m] = best_run

    main_comparison['b2_motion_rules'] = _evaluate_b2_heuristic_on_val(records)

    # Save canonical T0 checkpoints (t0_last, t0_agg) & B3 checkpoints (b3_gru, b3_gru_time_aware)
    t0_dir.mkdir(parents=True, exist_ok=True)
    b3_dir.mkdir(parents=True, exist_ok=True)

    for m in ('t0_last', 't0_agg'):
        br = best_by_mode[m]
        torch.save(br['_state_dict'], t0_dir / f'{m}_best.pt')
        (t0_dir / f'{m}_scaler.json').write_text(json.dumps(br['_scaler_state'], indent=2), encoding='utf-8')
    # Also save default best.pt & scaler.json for T0 (using t0_agg as primary T0)
    torch.save(best_by_mode['t0_agg']['_state_dict'], t0_dir / 'best.pt')
    (t0_dir / 'scaler.json').write_text(json.dumps(best_by_mode['t0_agg']['_scaler_state'], indent=2), encoding='utf-8')

    for m in ('b3_gru', 'b3_gru_time_aware'):
        br = best_by_mode[m]
        torch.save(br['_state_dict'], b3_dir / f'{m}_best.pt')
        (b3_dir / f'{m}_scaler.json').write_text(json.dumps(br['_scaler_state'], indent=2), encoding='utf-8')
    # Save default best.pt & scaler.json for B3 (using b3_gru as primary 8-frame B3, plus time_aware alongside)
    torch.save(best_by_mode['b3_gru']['_state_dict'], b3_dir / 'best.pt')
    (b3_dir / 'scaler.json').write_text(json.dumps(best_by_mode['b3_gru']['_scaler_state'], indent=2), encoding='utf-8')

    # Ablation 1: Without weak_same_source_negative in training (evaluated on the exact same val split and clean_val_no_weak_ss subset)
    no_ss_records = [
        r for r in records
        if not (r['split'] == 'train' and r.get('label_provenance') == 'weak_same_source_negative')
    ]
    ablation_no_weak_ss = {}
    for m in ('shortcut_only', 't0_agg', 'b3_gru', 'b3_gru_time_aware'):
        sruns = [train_and_eval(no_ss_records, m, epochs=epochs, seed=s) for s in DEFAULT_SEEDS]
        ablation_no_weak_ss[m] = _aggregate_seed_runs(sruns)

    # Ablation 2: Temporal-order shuffle on B3-GRU (8-frame) and B3-GRU (time-aware)
    ablation_shuffle = {}
    for m in ('b3_gru', 'b3_gru_time_aware'):
        sruns = [train_and_eval(records, m, epochs=epochs, seed=s, shuffle_time=True) for s in DEFAULT_SEEDS]
        ablation_shuffle[m] = _aggregate_seed_runs(sruns)

    # Ablation 3: Gold-only training (no pseudo-labels in training)
    gold_train_records = [
        r for r in records
        if not (r['split'] == 'train' and r.get('label_provenance') == 'pseudo_label')
    ]
    ablation_gold_only = {
        'limitation_note': 'Only 7 gold positive events total (5 in train, 2 in val); underpowered for standalone training, reported strictly as reference baseline.',
    }
    for m in ('t0_agg', 'b3_gru', 'b3_gru_time_aware'):
        sruns = [train_and_eval(gold_train_records, m, epochs=epochs, seed=s) for s in DEFAULT_SEEDS]
        ablation_gold_only[m] = _aggregate_seed_runs(sruns)

    # Ablation 4: Learning curve by fraction of independent training positive events (25%, 50%, 75%, 100%)
    learning_curve = {}
    for frac_label, frac in [('25pct', 0.25), ('50pct', 0.50), ('75pct', 0.75), ('100pct', 1.0)]:
        learning_curve[frac_label] = {}
        for m in ('t0_agg', 'b3_gru', 'b3_gru_time_aware'):
            sruns = [
                train_and_eval(_subsample_train_events(records, frac, s), m, epochs=epochs, seed=s)
                for s in DEFAULT_SEEDS
            ]
            learning_curve[frac_label][m] = {
                'val_pr_auc': _aggregate_seed_runs(sruns)['val_pr_auc'],
                'clean_val_pr_auc': _aggregate_seed_runs(sruns)['clean_val_pr_auc'],
                'val_f1_at_prevalence': _aggregate_seed_runs(sruns)['val_f1_at_prevalence'],
            }

    suite_report = {
        'schema_version': 'temporal-pilot-experiment-v1',
        'scope_disclaimer': 'EXPLORATORY PILOT ONLY: Validation includes 74 Kaggle + 22 local 4-gate pseudo-labels and 7 manually verified gold events. Does not claim full generalization or resolution of RQ1/RQ2 prior to expanding human-verified gold labels.',
        'dataset_path': str(data_path.resolve().relative_to(ROOT)).replace('\\', '/'),
        'hyperparameters': {
            'optimizer': 'Adam',
            'lr': 1e-3,
            'batch_size': 32,
            'hidden_size': 32,
            'max_epochs': epochs,
            'early_stopping_start_epoch': 21,
            'patience': 10,
            'event_balanced_loss': True,
            'seeds': list(DEFAULT_SEEDS),
        },
        'main_comparison_3_seeds': main_comparison,
        'ablation_1_without_weak_same_source_negatives': ablation_no_weak_ss,
        'ablation_2_temporal_order_shuffle': ablation_shuffle,
        'ablation_3_gold_only_training': ablation_gold_only,
        'ablation_4_learning_curve_by_positive_events': learning_curve,
    }

    # Write experiment.json and artifact_identity.json to both T0 and B3 canonical baseline folders
    for b_id, b_dir, b_name in [
        ('T0', t0_dir, 'T0 Windowed MLP Pair Verifier (Exploratory Pilot v001)'),
        ('B3', b3_dir, 'B3 Causal GRU Pair Verifier (Exploratory Pilot v001)'),
    ]:
        (b_dir / 'experiment.json').write_text(json.dumps(suite_report, indent=2, ensure_ascii=False), encoding='utf-8')
        (b_dir / 'artifact_identity.json').write_text(
            json.dumps(
                {
                    'run_id': f'{b_id.lower()}_v001_exploratory_pilot',
                    'baseline': b_id,
                    'version': b_dir.name,
                    'name': b_name,
                    'category': 'baseline',
                    'status': 'EXPLORATORY_PILOT_COMPLETED',
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding='utf-8',
        )

    return suite_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--modes', nargs='+', default=['shortcut_only', 't0_last', 't0_agg', 'b3_gru', 'b3_gru_time_aware'])
    parser.add_argument('--gold-only', action='store_true')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--out-dir', type=Path, default=None)
    parser.add_argument('--full-pilot-suite', action='store_true', help='Run full 3-seed pilot suite + ablations and save canonical T0/B3 artifacts')
    args = parser.parse_args()

    if args.full_pilot_suite:
        t0_dir = output_path(ROOT, 'baseline', 'v001_exploratory_pilot', baseline='T0')
        b3_dir = output_path(ROOT, 'baseline', 'v001_exploratory_pilot', baseline='B3')
        report = run_full_pilot_suite(args.data, t0_dir, b3_dir, epochs=args.epochs)
        summary = {
            m: {
                'val_pr_auc': v.get('val_pr_auc'),
                'val_f1_at_0_5': v.get('val_f1_at_0_5') or v.get('at_threshold_0_5', {}).get('f1'),
                'val_f1_at_prevalence': v.get('val_f1_at_prevalence') or v.get('at_prevalence_threshold', {}).get('f1'),
                'clean_val_pr_auc': v.get('clean_val_pr_auc'),
                'event_recall_at_prevalence': v.get('event_recall_at_prevalence'),
            }
            for m, v in report['main_comparison_3_seeds'].items()
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    records = json.loads(args.data.read_text(encoding='utf-8'))['records']
    if args.gold_only:
        records = [r for r in records if r.get('label_provenance') != 'pseudo_label']

    results = []
    for m in args.modes:
        r = train_and_eval(records, m, epochs=args.epochs, out_dir=args.out_dir)
        results.append({k: v for k, v in r.items() if not k.startswith('_')})
    print(json.dumps({'gold_only': args.gold_only, 'results': results}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
