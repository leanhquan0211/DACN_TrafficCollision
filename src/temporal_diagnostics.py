"""Phase 3: Shortcut diagnostic, time-aware window metrics, and event-balanced weighting."""
from __future__ import annotations

from collections import Counter
import math
from typing import Any

SHORTCUT_FEATURE_NAMES = (
    'valid_obs_count',
    'padding_ratio',
    'mean_track_age',
    'fps_est',
    'window_duration_s',
    'missing_obs_ratio',
)


def extract_shortcut_vector(record: dict[str, Any]) -> list[float]:
    mask = record['observation_mask']
    t_len = max(1, len(mask))
    valid_idx = [i for i, m in enumerate(mask) if m == 1]
    valid_obs = float(len(valid_idx))
    padding_ratio = (t_len - valid_obs) / t_len

    ages = [
        0.5 * (float(record['features'][i][9]) + float(record['features'][i][10]))
        for i in valid_idx
    ]
    mean_age = sum(ages) / len(ages) if ages else 0.0

    pts = [
        float(record['window_pts_s'][i])
        for i in valid_idx
        if record.get('window_pts_s') and record['window_pts_s'][i] is not None
    ]
    if len(pts) >= 2:
        dur = max(0.0, pts[-1] - pts[0])
        dts = [b - a for a, b in zip(pts, pts[1:]) if b > a]
        fps_est = (len(dts) / sum(dts)) if dts and sum(dts) > 0 else 25.0
    else:
        dur = 0.0
        fps_est = 25.0

    missing_ratio = padding_ratio
    return [valid_obs, padding_ratio, mean_age, fps_est, dur, missing_ratio]


def _pr_auc(labels: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    total_pos = sum(labels)
    if total_pos == 0:
        return 0.0
    tp = 0
    fp = 0
    prev_recall = 0.0
    auc = 0.0
    for _, y in pairs:
        if y == 1:
            tp += 1
        else:
            fp += 1
        recall = tp / total_pos
        precision = tp / (tp + fp)
        auc += precision * (recall - prev_recall)
        prev_recall = recall
    return round(auc, 4)


def run_shortcut_diagnostic(records: list[dict[str, Any]], *, epochs: int = 80) -> dict[str, Any]:
    """Train a linear classifier on shortcut-only features (grouped train->val) to detect leakage."""
    import torch
    import torch.nn as nn

    train_rows = [r for r in records if r['split'] == 'train']
    val_rows = [r for r in records if r['split'] == 'val']
    if not train_rows or not val_rows:
        return {'status': 'skipped', 'reason': 'empty_train_or_val'}

    x_tr = [extract_shortcut_vector(r) for r in train_rows]
    y_tr = [float(r['label']) for r in train_rows]
    x_va = [extract_shortcut_vector(r) for r in val_rows]
    y_va = [int(r['label']) for r in val_rows]

    dim = len(SHORTCUT_FEATURE_NAMES)
    mean = [sum(row[i] for row in x_tr) / len(x_tr) for i in range(dim)]
    std = [(sum((row[i] - mean[i]) ** 2 for row in x_tr) / len(x_tr)) ** 0.5 or 1.0 for i in range(dim)]

    def norm(rows):
        return torch.tensor([[(v - m) / s for v, m, s in zip(row, mean, std)] for row in rows], dtype=torch.float32)

    tx = norm(x_tr)
    ty = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
    vx = norm(x_va)

    torch.manual_seed(42)
    clf = nn.Linear(dim, 1)
    opt = torch.optim.Adam(clf.parameters(), lr=0.05, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        opt.zero_grad()
        loss_fn(clf(tx), ty).backward()
        opt.step()

    with torch.no_grad():
        probs = torch.sigmoid(clf(vx)).squeeze(1).tolist()

    def _cm_and_f1(thresh: float) -> dict[str, Any]:
        preds = [1 if p >= thresh else 0 for p in probs]
        tp = sum(1 for p, y in zip(preds, y_va) if p == 1 and y == 1)
        fp = sum(1 for p, y in zip(preds, y_va) if p == 1 and y == 0)
        tn = sum(1 for p, y in zip(preds, y_va) if p == 0 and y == 0)
        fn = sum(1 for p, y in zip(preds, y_va) if p == 0 and y == 1)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        return {'threshold': round(thresh, 4), 'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
                'precision': round(prec, 4), 'recall': round(rec, 4), 'f1': round(f1, 4)}

    pos_rate = sum(y_va) / len(y_va)
    cm_05 = _cm_and_f1(0.5)
    cm_prev = _cm_and_f1(pos_rate)
    pos_scores = [p for p, y in zip(probs, y_va) if y == 1]
    neg_scores = [p for p, y in zip(probs, y_va) if y == 0]
    pr_auc_val = _pr_auc(y_va, probs)

    return {
        'feature_names': list(SHORTCUT_FEATURE_NAMES),
        'val_count': len(val_rows),
        'val_pos_count': sum(y_va),
        'val_neg_count': len(y_va) - sum(y_va),
        'class_prevalence': round(pos_rate, 4),
        'majority_baseline_f1': 0.0 if pos_rate < 0.5 else round(2 * pos_rate / (1 + pos_rate), 4),
        'random_baseline_pr_auc': round(pos_rate, 4),
        'val_pr_auc': pr_auc_val,
        'val_f1': cm_05['f1'],
        'at_threshold_0_5': cm_05,
        'at_prevalence_threshold': cm_prev,
        'score_distribution': {
            'pos_mean': round(sum(pos_scores) / max(1, len(pos_scores)), 4),
            'pos_min': round(min(pos_scores, default=0.0), 4),
            'pos_max': round(max(pos_scores, default=0.0), 4),
            'neg_mean': round(sum(neg_scores) / max(1, len(neg_scores)), 4),
            'neg_min': round(min(neg_scores, default=0.0), 4),
            'neg_max': round(max(neg_scores, default=0.0), 4),
        },
        'source_identity_shortcut': source_identity_shortcut_check(records),
        'shortcut_risk': 'HIGH' if pr_auc_val > max(0.5, 2.0 * pos_rate) else ('MODERATE' if pr_auc_val > 1.25 * pos_rate else 'LOW'),
        'scope': 'Diagnostic on validation split; F1=0 at 0.5 threshold can occur when scores < 0.5 while PR-AUC > random_baseline_pr_auc still indicates residual metadata/domain separation.',
    }


def source_identity_shortcut_check(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure how strongly source_dataset alone separates positive vs negative classes."""
    pos_sources = Counter(r.get('source_dataset', 'unknown') for r in records if r['label'] == 1)
    neg_sources = Counter(r.get('source_dataset', 'unknown') for r in records if r['label'] == 0)
    overlap = set(pos_sources) & set(neg_sources)
    return {
        'positive_sources': dict(pos_sources),
        'negative_sources': dict(neg_sources),
        'overlapping_sources': sorted(overlap),
        'disjoint_source_warning': len(overlap) == 0,
    }


def compute_event_weights(records: list[dict[str, Any]]) -> list[float]:
    """Inverse-frequency weights so every independent video/event contributes equally."""
    counts = Counter(r['video_id'] for r in records)
    raw = [1.0 / max(1, counts[r['video_id']]) for r in records]
    mean_w = sum(raw) / max(1, len(raw))
    return [round(w / mean_w, 6) for w in raw]


def rebalance_windows_by_event(
    records: list[dict[str, Any]],
    *,
    max_pos_per_event: int = 3,
    min_obs_preferred: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Cap dominant events (e.g. CADP_001407) and prefer >=min_obs_preferred to reduce shortcuts."""
    pos_by_vid: dict[str, list[dict[str, Any]]] = {}
    neg_rows: list[dict[str, Any]] = []
    for r in records:
        if r['label'] == 1:
            pos_by_vid.setdefault(r['video_id'], []).append(r)
        else:
            neg_rows.append(r)

    balanced_pos: list[dict[str, Any]] = []
    for vid, rows in sorted(pos_by_vid.items()):
        rows_sorted = sorted(rows, key=lambda x: x['frame'])
        if len(rows_sorted) <= max_pos_per_event:
            balanced_pos.extend(rows_sorted)
        else:
            # Uniformly space indices across the labeled interval
            step = (len(rows_sorted) - 1) / (max_pos_per_event - 1)
            idxs = sorted({round(i * step) for i in range(max_pos_per_event)})
            balanced_pos.extend(rows_sorted[i] for i in idxs)

    # For negatives, keep verified_negative and prefer windows with >= min_obs_preferred when available
    balanced_neg = [
        r for r in neg_rows
        if sum(r['observation_mask']) >= min_obs_preferred or r.get('scenario') == 'b2_false_positive'
    ]
    combined = balanced_pos + balanced_neg
    weights = compute_event_weights(combined)
    for r, w in zip(combined, weights):
        r['event_balance_weight'] = w

    before_events = len({r['video_id'] for r in records})
    after_events = len({r['video_id'] for r in combined})
    before_groups = len({r['group_id'] for r in records})
    after_groups = len({r['group_id'] for r in combined})
    stats = {
        'before_pos': sum(1 for r in records if r['label'] == 1),
        'before_neg': sum(1 for r in records if r['label'] == 0),
        'after_pos': len(balanced_pos),
        'after_neg': len(balanced_neg),
        'events_lost': before_events - after_events,
        'groups_lost': before_groups - after_groups,
        'max_pos_per_event': max_pos_per_event,
        'min_obs_preferred': min_obs_preferred,
    }
    return combined, stats
