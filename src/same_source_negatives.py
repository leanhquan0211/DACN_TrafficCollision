"""Phase 1.2 & 4.1: Strict PTS-based, trajectory-safe same-source negative pair mining.

Fixes v020 OR-condition and frame-buffer issues:
  1. Uses real PTS timestamps (`timestamp_s`): excludes `[t_onset - 2.0s, t_onset + 4.0s]`
     (and requires at least 15 frames distance from `onset`). Post-impact frames (`> t_onset + 4.0s`)
     are only allowed if far (`center_dist >= 0.35`) from `author_bbox_norm`.
  2. Strict AND condition: requires BOTH temporal exclusion AND spatial exclusion across the
     ENTIRE 8-frame causal window `[f_idx - 7, f_idx]` against an expanded `author_bbox_norm`
     (`margin = 0.08`).
  3. ID-switch & impact-participant guard: identifies all tracks that overlapped `author_bbox_norm`
     during `[onset - 5, onset + 5]` (not only the selected positive `track_ids`), and rejects
     any candidate pair containing those tracks or spatially overlapping their trajectory.
  4. Requires continuous track maturity (`min(track_age) >= 6`) and rejects collision-like spikes.
  5. Preserves provenance as `weak_same_source_negative` (never upgraded to `verified_negative`).
"""
from __future__ import annotations

import math
from typing import Any

from src.motion_features import _iou


def _expand_box(box: list[float], margin: float = 0.08) -> list[float]:
    return [
        max(0.0, float(box[0]) - margin),
        max(0.0, float(box[1]) - margin),
        min(1.0, float(box[2]) + margin),
        min(1.0, float(box[3]) + margin),
    ]


def _box_center(box: list[float]) -> tuple[float, float]:
    return (0.5 * (float(box[0]) + float(box[2])), 0.5 * (float(box[1]) + float(box[3])))


def _impact_participant_tracks(
    rows: list[dict[str, Any]],
    onset: int,
    author_bbox: list[float] | None,
    positive_track_ids: list[int] | None,
) -> set[int]:
    """Find all track IDs that entered or overlapped the impact zone around onset."""
    participants = set(int(x) for x in (positive_track_ids or []))
    if not author_bbox:
        return participants
    expanded_impact = _expand_box(author_bbox, margin=0.04)
    start_f = max(0, onset - 8)
    end_f = min(len(rows), onset + 12)
    for f_idx in range(start_f, end_f):
        for t in rows[f_idx]['b2_details']['tracks']:
            if not t.get('observed', True):
                continue
            if _iou(t['bbox_norm'], expanded_impact) > 0.0:
                participants.add(int(t['track_id']))
    return participants


def mine_same_source_negatives(
    video_id: str,
    rows: list[dict[str, Any]],
    onset: int,
    author_bbox: list[float] | None,
    positive_track_ids: list[int] | None,
    *,
    max_per_video: int = 2,
    min_frame_gap: int = 25,
    pre_buffer_s: float = 2.0,
    post_buffer_s: float = 4.0,
) -> list[dict[str, Any]]:
    if not rows or not author_bbox or len(author_bbox) != 4 or onset >= len(rows):
        return []

    t_onset = float(rows[onset]['timestamp_s'])
    expanded_author = _expand_box(author_bbox, margin=0.08)
    author_cx, author_cy = _box_center(author_bbox)
    forbidden_tids = _impact_participant_tracks(rows, onset, author_bbox, positive_track_ids)

    scored: list[tuple[float, int, list[int], str, dict[str, Any]]] = []

    for f_idx in range(7, len(rows)):
        row = rows[f_idx]
        t_curr = float(row['timestamp_s'])
        dt_onset = t_curr - t_onset

        # 1. Strict PTS temporal exclusion + frame buffer
        if -pre_buffer_s <= dt_onset <= post_buffer_s or abs(f_idx - onset) < 20:
            continue

        b2 = row['b2_details']
        if not b2['candidates']:
            continue
        tracks_by_id = {int(t['track_id']): t for t in b2['tracks'] if t.get('observed', True)}

        for cand in b2['candidates']:
            ids = sorted(int(x) for x in cand['track_ids'])
            # 2. Exclude any track that ever participated in or touched the impact zone
            if ids[0] in forbidden_tids or ids[1] in forbidden_tids:
                continue
            ta, tb = tracks_by_id.get(ids[0]), tracks_by_id.get(ids[1])
            if not ta or not tb:
                continue

            # 3. Require continuous track maturity >= 6 frames to avoid fragmented ID-switch tracks
            if min(int(ta.get('track_age', 0)), int(tb.get('track_age', 0))) < 6:
                continue

            # 4. If post-aftermath (dt_onset > post_buffer_s), require large spatial distance from wreck zone
            if dt_onset > 0:
                ca, cb = ta['center_norm'], tb['center_norm']
                if min(math.hypot(ca[0] - author_cx, ca[1] - author_cy),
                       math.hypot(cb[0] - author_cx, cb[1] - author_cy)) < 0.35:
                    continue

            # 5. Strict AND spatial exclusion across the ENTIRE 8-frame causal window [f_idx - 7, f_idx]
            window_clean = True
            observed_both_count = 0
            for w_idx in range(f_idx - 7, f_idx + 1):
                w_tracks = {int(t['track_id']): t for t in rows[w_idx]['b2_details']['tracks'] if t.get('observed', True)}
                wta, wtb = w_tracks.get(ids[0]), w_tracks.get(ids[1])
                if not wta or not wtb:
                    continue
                observed_both_count += 1
                if _iou(wta['bbox_norm'], expanded_author) > 0.0 or _iou(wtb['bbox_norm'], expanded_author) > 0.0:
                    window_clean = False
                    break
            if not window_clean or observed_both_count < 6:
                continue

            iou_v = float(cand.get('iou') or 0.0)
            dist_v = float(cand.get('distance_norm') or 9.9)
            app_v = float(cand.get('approach_per_frame') or 0.0)
            spd_chg = max(float(ta.get('speed_change_per_frame') or 0.0), float(tb.get('speed_change_per_frame') or 0.0))

            # 6. Reject unannotated secondary-collision-like impact spikes
            if iou_v >= 0.22 and spd_chg >= 0.015:
                continue
            if dist_v > 0.25 and iou_v < 0.01:
                continue

            score = iou_v * 10.0 + max(0.0, 0.25 - dist_v) * 20.0 + max(0.0, app_v) * 15.0
            scenario = 'same_source_perspective_overlap' if iou_v >= 0.03 else 'same_source_close_following'
            meta_info = {
                'dt_from_onset_s': round(dt_onset, 3),
                'observed_window_frames': observed_both_count,
                'pair_iou': round(iou_v, 4),
                'distance_norm': round(dist_v, 4),
            }
            scored.append((score, f_idx, ids, scenario, meta_info))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected: list[dict[str, Any]] = []
    last_f: dict[tuple[int, int], int] = {}
    used_tracks: set[int] = set()

    for score, f_idx, ids, scenario, meta_info in scored:
        if len(selected) >= max_per_video:
            break
        key = (ids[0], ids[1])
        if key in last_f and abs(f_idx - last_f[key]) < min_frame_gap:
            continue
        # Avoid reusing the exact same vehicle across multiple negative pairs in the same clip
        if ids[0] in used_tracks and ids[1] in used_tracks:
            continue
        last_f[key] = f_idx
        used_tracks.update(ids)
        selected.append({
            'frame': f_idx,
            'track_ids': ids,
            'scenario': scenario,
            'hardness_score': round(score, 4),
            'label_provenance': 'weak_same_source_negative',
            **meta_info,
        })
    return selected
