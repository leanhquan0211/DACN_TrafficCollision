"""Conservative pseudo-labeler for vehicle collision pairs from author_bbox + impact + tracks.

Never treats any nearby candidate as positive: requires spatial dominance over
runner-up candidates, individual track overlap with author_bbox_norm, physical
closing/contact evidence, and minimum track age. Ambiguous/crowded cases are
explicitly routed to `uncertain` instead of `pseudo_label`.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

from src.data_preparation import sha256_file
from src.motion_features import _iou


def _point_in_box(pt: list[float], box: list[float], margin: float = 0.03) -> bool:
    return (box[0] - margin) <= pt[0] <= (box[2] + margin) and (box[1] - margin) <= pt[1] <= (box[3] + margin)


def score_candidate_against_author(
    cand: dict[str, Any],
    tracks_by_id: dict[int, dict[str, Any]],
    author_bbox: list[float],
) -> dict[str, Any]:
    ids = cand['track_ids']
    ta, tb = tracks_by_id.get(ids[0]), tracks_by_id.get(ids[1])
    if not ta or not tb:
        return {'valid': False, 'reason': 'missing_track'}
    ba, bb = ta['bbox_norm'], tb['bbox_norm']
    env = [min(ba[0], bb[0]), min(ba[1], bb[1]), max(ba[2], bb[2]), max(ba[3], bb[3])]
    env_iou = _iou(env, author_bbox)
    iou_a = _iou(ba, author_bbox)
    iou_b = _iou(bb, author_bbox)
    in_a = iou_a >= 0.05 or _point_in_box(ta['center_norm'], author_bbox)
    in_b = iou_b >= 0.05 or _point_in_box(tb['center_norm'], author_bbox)
    return {
        'valid': True,
        'track_ids': sorted(int(x) for x in ids),
        'env_iou': env_iou,
        'iou_a': iou_a,
        'iou_b': iou_b,
        'both_in_zone': bool(in_a and in_b),
        'min_age': min(int(ta.get('track_age', 0)), int(tb.get('track_age', 0))),
        'pair_iou': float(cand.get('iou') or 0.0),
        'distance_norm': float(cand.get('distance_norm') or 9.9),
        'approach_per_frame': float(cand.get('approach_per_frame') or 0.0),
    }


def pseudo_label_event(
    video: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    min_env_iou: float = 0.25,
    min_dominance_margin: float = 0.12,
    min_track_age: int = 3,
) -> dict[str, Any]:
    """Attempt high-precision pseudo-labeling for a single positive event."""
    vid = video['id']
    onset = int(video['onset'])
    author_bbox = video.get('author_bbox_norm')
    if not author_bbox or len(author_bbox) != 4:
        return {'video': vid, 'status': 'uncertain', 'reason': 'no_author_bbox_norm'}

    b2 = rows[onset]['b2_details']
    tracks_by_id = {int(t['track_id']): t for t in b2['tracks'] if t.get('observed', True)}
    if len(tracks_by_id) < 2:
        return {'video': vid, 'status': 'uncertain', 'reason': 'insufficient_tracks_at_onset'}
    if not b2['candidates']:
        return {'video': vid, 'status': 'uncertain', 'reason': 'no_candidate_at_onset'}

    scored = [
        score_candidate_against_author(c, tracks_by_id, author_bbox)
        for c in b2['candidates']
    ]
    scored = [s for s in scored if s['valid']]
    if not scored:
        return {'video': vid, 'status': 'uncertain', 'reason': 'no_valid_candidate'}

    scored.sort(key=lambda s: (s['both_in_zone'], s['env_iou'], s['pair_iou']), reverse=True)
    best = scored[0]
    runner_up = scored[1] if len(scored) > 1 else None

    if not best['both_in_zone']:
        return {'video': vid, 'status': 'uncertain', 'reason': 'tracks_not_both_in_author_zone', 'best': best}
    if best['env_iou'] < min_env_iou:
        return {'video': vid, 'status': 'uncertain', 'reason': 'low_author_zone_iou', 'best': best}
    if runner_up and runner_up['both_in_zone'] and (best['env_iou'] - runner_up['env_iou']) < min_dominance_margin:
        return {'video': vid, 'status': 'uncertain', 'reason': 'crowded_ambiguous_candidates', 'best': best, 'runner_up': runner_up}
    if best['min_age'] < min_track_age:
        return {'video': vid, 'status': 'uncertain', 'reason': 'short_track_age_at_onset', 'best': best}

    # Check physical interaction (contact or closing) in [onset-4, onset+2]
    target = best['track_ids']
    has_physical = False
    for f_idx in range(max(0, onset - 4), min(len(rows), onset + 3)):
        for c in rows[f_idx]['b2_details']['candidates']:
            if sorted(int(x) for x in c['track_ids']) == target:
                if (c.get('iou') or 0.0) > 0.0 or ((c.get('distance_norm') or 9.9) <= 0.65 and (c.get('approach_per_frame') or 0.0) > 0.0):
                    has_physical = True
                    break
        if has_physical:
            break

    if not has_physical:
        return {'video': vid, 'status': 'uncertain', 'reason': 'no_physical_closing_or_contact', 'best': best}

    return {
        'video': vid,
        'status': 'pseudo_label',
        'label_provenance': 'pseudo_label',
        'track_ids': target,
        'reviewed_frames': [onset, onset],
        'env_iou': round(best['env_iou'], 4),
        'iou_a': round(best['iou_a'], 4),
        'iou_b': round(best['iou_b'], 4),
        'min_age': best['min_age'],
        'pair_iou': round(best['pair_iou'], 4),
        'distance_norm': round(best['distance_norm'], 4),
        'approach_per_frame': round(best['approach_per_frame'], 4),
        'reason': 'passed_4_gate_pseudo_label',
    }


def render_spot_check_sheet(
    root: Path,
    pseudo_items: list[dict[str, Any]],
    video_meta: dict[str, dict[str, Any]],
    out_path: Path,
    max_items: int = 8,
) -> dict[str, Any]:
    """Render a compact contact sheet of pseudo-labeled pairs for quick human spot-check."""
    import cv2
    import numpy as np

    sample = pseudo_items[:max_items]
    if not sample:
        return {'rendered': 0}

    tiles = []
    tile_w, tile_h = 480, 270
    for item in sample:
        vid = item['video']
        v = video_meta[vid]
        onset = int(v['onset'])
        cap = cv2.VideoCapture(str(root / v['path']))
        cap.set(cv2.CAP_PROP_POS_FRAMES, onset)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            continue
        frame = cv2.resize(frame, (tile_w, tile_h))
        sig_path = root / 'outputs/system_evidence' / v['run'] / 'signals.jsonl'
        row = None
        with sig_path.open(encoding='utf-8') as f:
            for idx, line in enumerate(f):
                if idx == onset:
                    row = json.loads(line)
                    break
        zone = v.get('author_bbox_norm')
        if zone:
            x1, y1, x2, y2 = int(zone[0] * tile_w), int(zone[1] * tile_h), int(zone[2] * tile_w), int(zone[3] * tile_h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
        if row:
            tids = set(item['track_ids'])
            for t in row['b2_details']['tracks']:
                tid = int(t['track_id'])
                if tid not in tids:
                    continue
                bx = t['bbox_norm']
                x1, y1, x2, y2 = int(bx[0] * tile_w), int(bx[1] * tile_h), int(bx[2] * tile_w), int(bx[3] * tile_h)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f'#{tid}', (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        label = f'{vid} f{onset} pair={item["track_ids"]} iou={item["env_iou"]:.2f}'
        cv2.rectangle(frame, (0, 0), (tile_w, 22), (15, 23, 42), -1)
        cv2.putText(frame, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(frame)

    if not tiles:
        return {'rendered': 0}
    cols = 2
    rows_n = (len(tiles) + cols - 1) // cols
    while len(tiles) < rows_n * cols:
        tiles.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows_n)])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok_enc, buf = cv2.imencode('.jpg', grid, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok_enc:
        raise RuntimeError(f'Failed to encode spot-check sheet: {out_path}')
    out_path.write_bytes(buf.tobytes())
    return {'rendered': len(tiles), 'path': out_path.relative_to(root).as_posix(), 'sha256': sha256_file(out_path)}
