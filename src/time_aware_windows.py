"""Phase 2: Time-aware causal windows using actual PTS/dt_s for variable-FPS videos.

Default horizon_s=0.40s (~8 frames @ 20 FPS, ~10 @ 25 FPS, ~2-3 @ 5 FPS),
max_gap_s=0.25s (no fake interpolation across long track gaps), max_steps=16.
Strictly causal: online streaming step(frame_idx, pts_s, record) never sees future frames.
Target is collision detection at/after impact, never arbitrary pre-impact frames.
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

DEFAULT_TIME_HORIZON_S = 0.40
DEFAULT_MAX_GAP_S = 0.25
DEFAULT_MAX_STEPS = 16

TIME_AWARE_FEATURE_NAMES = (
    'distance_norm',
    'approach_per_sec',
    'iou',
    'speed_a_per_sec',
    'speed_b_per_sec',
    'accel_a_per_sec2',
    'accel_b_per_sec2',
    'direction_change_a',
    'direction_change_b',
    'confidence_a',
    'confidence_b',
    'dt_s',
    'motion_valid',
)


def _safe_float(val: Any, default: float = 0.0) -> float:
    return float(val) if val is not None and math.isfinite(float(val)) else default


class TimeAwareCausalWindows:
    """Streaming time-horizon window builder normalized by real PTS delta-time."""

    def __init__(
        self,
        horizon_s: float = DEFAULT_TIME_HORIZON_S,
        max_gap_s: float = DEFAULT_MAX_GAP_S,
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> None:
        if horizon_s <= 0 or max_gap_s <= 0 or max_steps < 1:
            raise ValueError('Invalid horizon_s, max_gap_s, or max_steps')
        self.horizon_s = float(horizon_s)
        self.max_gap_s = float(max_gap_s)
        self.max_steps = int(max_steps)
        self.video_id: str | None = None
        self.last_pts_s: float | None = None
        self.history: dict[tuple[int, int], deque[dict[str, Any]]] = {}

    def step(self, frame_idx: int, pts_s: float, record: dict[str, Any]) -> list[dict[str, Any]]:
        if not math.isfinite(pts_s) or pts_s < 0:
            raise ValueError(f'Non-finite or negative PTS: {pts_s}')

        vid = record['video_id']
        if vid != self.video_id:
            self.history.clear()
            self.video_id = vid
            self.last_pts_s = None

        if self.last_pts_s is not None and pts_s <= self.last_pts_s:
            # Anomalous non-increasing PTS: reset history rather than computing negative/zero dt
            self.history.clear()
        self.last_pts_s = pts_s

        tracks_by_id = {int(t['track_id']): t for t in record.get('tracks', []) if t.get('observed', True)}
        active_keys: set[tuple[int, int]] = set()
        outputs: list[dict[str, Any]] = []

        for cand in record.get('candidates', []):
            key = tuple(sorted(int(x) for x in cand['track_ids']))
            if len(key) != 2 or key in active_keys:
                continue
            if key[0] not in tracks_by_id or key[1] not in tracks_by_id:
                continue
            active_keys.add(key)
            ta, tb = tracks_by_id[key[0]], tracks_by_id[key[1]]

            hist = self.history.setdefault(key, deque(maxlen=self.max_steps))
            if hist and (pts_s - hist[-1]['pts_s']) > self.max_gap_s:
                hist.clear()

            dist = _safe_float(cand.get('distance_norm'))
            iou_v = _safe_float(cand.get('iou'))
            ca, cb = ta.get('center_norm', [0.0, 0.0]), tb.get('center_norm', [0.0, 0.0])

            if hist:
                prev = hist[-1]
                dt = pts_s - prev['pts_s']
                if dt <= 0:
                    hist.clear()
                    dt = 0.0
                    motion_valid = 0.0
                    app_s = spd_a_s = spd_b_s = acc_a_s = acc_b_s = 0.0
                else:
                    motion_valid = 1.0
                    app_s = (prev['dist'] - dist) / dt
                    spd_a_s = math.hypot(ca[0] - prev['ca'][0], ca[1] - prev['ca'][1]) / dt
                    spd_b_s = math.hypot(cb[0] - prev['cb'][0], cb[1] - prev['cb'][1]) / dt
                    acc_a_s = (spd_a_s - prev['spd_a_s']) / dt if prev['motion_valid'] else 0.0
                    acc_b_s = (spd_b_s - prev['spd_b_s']) / dt if prev['motion_valid'] else 0.0
            else:
                dt = 0.0
                motion_valid = 0.0
                app_s = spd_a_s = spd_b_s = acc_a_s = acc_b_s = 0.0

            vec = [
                dist,
                app_s,
                iou_v,
                spd_a_s,
                spd_b_s,
                acc_a_s,
                acc_b_s,
                _safe_float(ta.get('direction_change_radians')),
                _safe_float(tb.get('direction_change_radians')),
                _safe_float(ta.get('confidence')),
                _safe_float(tb.get('confidence')),
                dt,
                motion_valid,
            ]
            hist.append({
                'frame': frame_idx,
                'pts_s': pts_s,
                'dist': dist,
                'ca': ca,
                'cb': cb,
                'spd_a_s': spd_a_s,
                'spd_b_s': spd_b_s,
                'motion_valid': motion_valid,
                'vec': vec,
            })

            while hist and (pts_s - hist[0]['pts_s']) > self.horizon_s + 1e-9:
                hist.popleft()

            pad = self.max_steps - len(hist)
            feats = [[0.0] * len(TIME_AWARE_FEATURE_NAMES) for _ in range(pad)] + [h['vec'] for h in hist]
            mask = [0] * pad + [1] * len(hist)
            pts_seq = [None] * pad + [h['pts_s'] for h in hist]
            frame_seq = [None] * pad + [h['frame'] for h in hist]
            outputs.append({
                'video_id': vid,
                'frame': frame_idx,
                'pts_s': pts_s,
                'track_ids': list(key),
                'features': feats,
                'observation_mask': mask,
                'window_pts_s': pts_seq,
                'window_frame_indices': frame_seq,
                'physical_duration_s': round(hist[-1]['pts_s'] - hist[0]['pts_s'], 6),
            })

        self.history = {k: v for k, v in self.history.items() if k in active_keys}
        return outputs
