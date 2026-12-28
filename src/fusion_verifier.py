"""Phase 9: Controlled Appearance (B0/B1) + Motion (T0/B3) Fusion Verifiers.

Implements interpretable, strictly causal fusion variants:
- F0: Historical AND fusion (B1 active AND motion active)
- F1: Appearance + Motion Confirmation (strong motion >= 0.70 OR (moderate motion >= 0.45 AND B1 active))
- F2: Spatial-Temporal Association (aligns B0/B1 accident boxes with motion pair union bbox)
- F3: Calibrated Score Fusion (weighted linear combination of B1 EMA/B0 confidence and motion prob)
- F_OR: Recall-oriented OR baseline (B1 active OR motion active)
"""
from __future__ import annotations

from typing import Any


def _box_iou(a: list[float], b: list[float]) -> float:
    x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = x * y
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _normalize_b0_boxes(row: dict[str, Any]) -> list[list[float]]:
    b0_boxes = row.get('B0', {}).get('boxes') or row.get('B1', {}).get('boxes_at_frame') or []
    out = []
    for b in b0_boxes:
        if isinstance(b, dict):
            if 'bbox_norm' in b:
                out.append([float(v) for v in b['bbox_norm']])
        elif isinstance(b, (list, tuple)) and len(b) == 4:
            out.append([float(v) for v in b])
    return out


def fuse_frame_scores(
    row: dict[str, Any],
    pair_scores: list[dict[str, Any]],
    *,
    mode: str,
    w_motion: float = 0.70,
    w_app: float = 0.30,
) -> tuple[list[dict[str, Any]], bool]:
    """Compute fused per-pair scores and appearance-only fallback flag for one frame."""
    b0_conf = float(row.get('B0', {}).get('max_confidence') or 0.0)
    b1_on = bool(row.get('B1', {}).get('kofn_on') or row.get('B1', {}).get('active'))
    b1_ema = float(row.get('B1', {}).get('ema_score') or (b0_conf if b1_on else 0.0))
    app_score = max(b1_ema, 0.55 if b1_on else b0_conf * 0.8)

    tracks_by_id = {int(t['track_id']): t for t in row.get('b2_details', {}).get('tracks', []) if t.get('observed', True)}
    b0_boxes = _normalize_b0_boxes(row)

    fused_pairs: list[dict[str, Any]] = []
    for ps in pair_scores:
        m_score = float(ps['score'])
        tids = [int(x) for x in ps['track_ids']]

        if mode == 'F0_AND':
            f_score = m_score if b1_on else 0.0
        elif mode == 'F1_Confirm':
            if m_score >= 0.70:
                f_score = m_score
            elif m_score >= 0.45 and (b1_on or b0_conf >= 0.27):
                f_score = max(m_score, 0.55)
            else:
                f_score = m_score * 0.5
        elif mode == 'F2_SpatialAssoc':
            spatial_hit = False
            if b0_boxes and tids[0] in tracks_by_id and tids[1] in tracks_by_id:
                ba, bb = tracks_by_id[tids[0]]['bbox_norm'], tracks_by_id[tids[1]]['bbox_norm']
                ub = [min(ba[0], bb[0]), min(ba[1], bb[1]), max(ba[2], bb[2]), max(ba[3], bb[3])]
                spatial_hit = any(_box_iou(ub, b0b) > 0.05 for b0b in b0_boxes)
            if m_score >= 0.70:
                f_score = m_score
            elif spatial_hit and m_score >= 0.40:
                f_score = min(1.0, m_score + 0.20)
            elif b1_on and m_score >= 0.50:
                f_score = m_score
            else:
                f_score = m_score * 0.65
        elif mode == 'F3_CalibratedScore':
            f_score = w_motion * m_score + w_app * min(1.0, app_score)
        elif mode == 'F_OR':
            f_score = max(m_score, 0.60 if b1_on else 0.0)
        else:
            raise ValueError(f'Unknown fusion mode: {mode}')

        fused_pairs.append({'track_ids': tids, 'score': float(max(0.0, min(1.0, f_score)))})

    app_only_active = (mode == 'F_OR' and b1_on and not fused_pairs)
    return fused_pairs, app_only_active
