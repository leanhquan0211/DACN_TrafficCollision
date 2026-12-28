"""Phase 7: Experimental Pair-Level & Time-Normalized Event Decision Modules.

Separates:
1. Pair-level classification (raw score per candidate pair)
2. Pair-level FSM (confirmation / rearm / missing-track expiration)
3. Pair-level episode tracking (each pair emits its own incident episode without being blocked by other pairs)
4. Scene-level aggregation / optional notification deduplication

Preserves historical SceneAlerts untouched for fair A/B/C comparison under the locked onset window.
"""
from __future__ import annotations

from typing import Any


class PairEpisodeTracker:
    """Tracks independent incident episodes per vehicle pair (A, B).

    Unlike SceneAlerts (which merges all pairs into one boolean and blocks new pairs
    for quiet_frames=30), each pair has its own confirmation edge so a wrong pair
    firing early never suppresses the true colliding pair at impact.
    """

    def __init__(
        self,
        *,
        high: float = 0.50,
        low: float = 0.25,
        confirm_frames: int = 2,
        rearm_low_s: float = 0.15,
        missing_expire_s: float = 1.0,
        time_normalized: bool = True,
        min_confirm_s: float = 0.04,
        require_confirm_elapsed: bool = False,
    ) -> None:
        self.high = float(high)
        self.low = float(low)
        self.confirm_frames = int(confirm_frames)
        self.rearm_low_s = float(rearm_low_s)
        self.missing_expire_s = float(missing_expire_s)
        self.time_normalized = bool(time_normalized)
        self.min_confirm_s = float(min_confirm_s)
        self.require_confirm_elapsed = bool(require_confirm_elapsed)
        self.reset()

    def reset(self) -> None:
        self.states: dict[tuple[int, int], dict[str, Any]] = {}
        self.episodes: list[dict[str, Any]] = []
        self.active_flags: list[bool] = []
        self.active_pairs_per_frame: list[list[dict[str, Any]]] = []

    def step(self, frame_idx: int, pts_s: float, pair_scores: list[dict[str, Any]]) -> list[dict[str, Any]]:
        norm_scores: dict[tuple[int, int], float] = {}
        for ps in pair_scores:
            tids = tuple(sorted(int(x) for x in ps['track_ids']))
            if len(tids) == 2 and tids[0] != tids[1]:
                norm_scores[tids] = float(ps['score'])

        emitted_now: list[dict[str, Any]] = []
        active_now: list[dict[str, Any]] = []

        for pair in sorted(set(self.states) | set(norm_scores)):
            score = norm_scores.get(pair, 0.0)
            st = self.states.setdefault(
                pair,
                {
                    'state': 'idle',
                    'hits': 0,
                    'first_high_s': None,
                    'low_start_s': None,
                    'low_frames': 0,
                    'missing_start_s': None,
                    'missing_frames': 0,
                    'episode_idx': None,
                },
            )

            if st['state'] == 'cooldown':
                if pair not in norm_scores:
                    st['missing_frames'] += 1
                    if st['missing_start_s'] is None:
                        st['missing_start_s'] = pts_s
                    st['low_frames'] = 0
                    st['low_start_s'] = None
                    expired = (
                        (pts_s - st['missing_start_s'] >= self.missing_expire_s)
                        if self.time_normalized
                        else (st['missing_frames'] >= 30)
                    )
                    if expired:
                        self.states.pop(pair, None)
                    continue

                st['missing_frames'] = 0
                st['missing_start_s'] = None
                if score <= self.low:
                    st['low_frames'] += 1
                    if st['low_start_s'] is None:
                        st['low_start_s'] = pts_s
                else:
                    st['low_frames'] = 0
                    st['low_start_s'] = None
                    if st['episode_idx'] is not None:
                        self.episodes[st['episode_idx']]['last_signal_frame'] = frame_idx
                        self.episodes[st['episode_idx']]['last_signal_timestamp_s'] = pts_s

                rearmed = (
                    (st['low_start_s'] is not None and (pts_s - st['low_start_s']) >= self.rearm_low_s and st['low_frames'] >= 2)
                    if self.time_normalized
                    else (st['low_frames'] >= 2)
                )
                if rearmed:
                    st.update(state='idle', hits=0, first_high_s=None, low_frames=0, low_start_s=None, episode_idx=None)
                else:
                    if score >= self.high:
                        active_now.append({'track_ids': list(pair), 'score': score})
                    continue

            if score >= self.high:
                if st['hits'] == 0:
                    st['first_high_s'] = pts_s
                st['hits'] += 1
                st['state'] = 'suspected'
            elif score < self.low:
                st.update(state='idle', hits=0, first_high_s=None)
            else:
                st['hits'] = 0
                st['first_high_s'] = None
                if st['state'] != 'idle':
                    st['state'] = 'suspected'

            confirmed = st['hits'] >= self.confirm_frames
            if confirmed and self.time_normalized and st['first_high_s'] is not None:
                # Legacy policy allowed the frame count alone to confirm. Keep
                # it explicit for frozen replay; new runtimes can require both.
                if self.require_confirm_elapsed:
                    confirmed = (pts_s - st['first_high_s']) + 1e-9 >= self.min_confirm_s

            if confirmed:
                ep = {
                    'id': len(self.episodes) + 1,
                    'frame_index': frame_idx,
                    'timestamp_s': pts_s,
                    'last_signal_frame': frame_idx,
                    'last_signal_timestamp_s': pts_s,
                    'track_ids': list(pair),
                    'score': score,
                }
                self.episodes.append(ep)
                emitted_now.append(ep)
                active_now.append({'track_ids': list(pair), 'score': score})
                st.update(
                    state='cooldown',
                    hits=0,
                    first_high_s=None,
                    low_frames=0,
                    low_start_s=None,
                    missing_frames=0,
                    missing_start_s=None,
                    episode_idx=len(self.episodes) - 1,
                )
            elif st['state'] == 'idle' and pair not in norm_scores:
                self.states.pop(pair, None)

        self.active_flags.append(len(active_now) > 0)
        self.active_pairs_per_frame.append(active_now)
        return emitted_now


class PairEpisodeDedupTracker(PairEpisodeTracker):
    """Experimental Variant D: PairEpisodeTracker + Causal Spatial-Temporal Incident Association & Dedup.

    Separates pair-level episodes from scene-level user notifications:
    - Each pair still tracks its own confirmation FSM independently.
    - When a pair confirms, we associate it to an active incident ONLY if:
      1. They share a track ID AND are within `dedup_window_s` (handles ID-switch / 3-car chain), OR
      2. Their spatial centers/regions are within `max_center_dist_norm` (0.20) AND within `dedup_window_s` (1.5s).
    - Distinct nearby incidents (farther apart spatially or temporally) remain separate incidents!
    - Never uses author_bbox or future frames.
    """

    def __init__(
        self,
        *,
        high: float = 0.50,
        low: float = 0.25,
        confirm_frames: int = 2,
        rearm_low_s: float = 0.15,
        missing_expire_s: float = 1.0,
        time_normalized: bool = True,
        min_confirm_s: float = 0.04,
        dedup_window_s: float = 1.50,
        max_center_dist_norm: float = 0.22,
        require_confirm_elapsed: bool = False,
    ) -> None:
        self.dedup_window_s = float(dedup_window_s)
        self.max_center_dist_norm = float(max_center_dist_norm)
        super().__init__(
            high=high,
            low=low,
            confirm_frames=confirm_frames,
            rearm_low_s=rearm_low_s,
            missing_expire_s=missing_expire_s,
            time_normalized=time_normalized,
            min_confirm_s=min_confirm_s,
            require_confirm_elapsed=require_confirm_elapsed,
        )

    def reset(self) -> None:
        super().reset()
        self.incidents: list[dict[str, Any]] = []
        self.suppressed_duplicates: list[dict[str, Any]] = []

    @staticmethod
    def _pair_center(tracks_by_id: dict[int, dict[str, Any]], pair: list[int]) -> tuple[float, float] | None:
        ta = tracks_by_id.get(int(pair[0]))
        tb = tracks_by_id.get(int(pair[1]))
        if not ta or not tb:
            return None
        ca, cb = ta.get('center_norm'), tb.get('center_norm')
        if not ca or not cb:
            return None
        return ((float(ca[0]) + float(cb[0])) * 0.5, (float(ca[1]) + float(cb[1])) * 0.5)

    def step_with_tracks(
        self,
        frame_idx: int,
        pts_s: float,
        pair_scores: list[dict[str, Any]],
        tracks: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        emitted_pairs = super().step(frame_idx, pts_s, pair_scores)
        if not emitted_pairs:
            return []

        tracks_by_id = {int(t['track_id']): t for t in (tracks or []) if t.get('observed', True)}
        new_incidents: list[dict[str, Any]] = []

        for ep in emitted_pairs:
            pair = ep['track_ids']
            center = self._pair_center(tracks_by_id, pair)
            matched_inc = None
            for inc in reversed(self.incidents):
                if (pts_s - inc['last_timestamp_s']) > self.dedup_window_s:
                    continue
                shared_track = bool(set(pair) & inc['track_ids_union'])
                spatially_close = False
                if center is not None and inc.get('center_norm') is not None:
                    ic = inc['center_norm']
                    dist = ((center[0] - ic[0]) ** 2 + (center[1] - ic[1]) ** 2) ** 0.5
                    spatially_close = dist <= self.max_center_dist_norm
                # Associate if sharing a track OR spatially close within temporal window
                if shared_track or spatially_close:
                    matched_inc = inc
                    break

            if matched_inc is not None:
                matched_inc['last_timestamp_s'] = pts_s
                matched_inc['last_signal_frame'] = frame_idx
                matched_inc['track_ids_union'].update(pair)
                matched_inc['associated_pairs'].append(pair)
                self.suppressed_duplicates.append(ep)
            else:
                inc = {
                    'id': len(self.incidents) + 1,
                    'frame_index': frame_idx,
                    'timestamp_s': pts_s,
                    'last_signal_frame': frame_idx,
                    'last_timestamp_s': pts_s,
                    'track_ids': list(pair),
                    'track_ids_union': set(pair),
                    'associated_pairs': [list(pair)],
                    'center_norm': center,
                    'score': ep['score'],
                }
                self.incidents.append(inc)
                new_incidents.append(inc)
        return new_incidents
