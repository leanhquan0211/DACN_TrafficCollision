"""Phase 6 & 7: Causal learned-verifier inference, with explicit history policy.

Connects trained pair-level temporal verifiers (`t0_last`, `t0_agg`, `b3_gru`, `b3_gru_time_aware`)
to the B2 streaming pipeline. Maintains a strictly causal ring buffer of past observed
tracks so any B2 candidate pair receives the exact same continuous causal history as offline
`extract_pair_windows` even if B2 candidate gating flickers across frames. Historical default
is 16; new time-aware runtimes must request 18 to retain derivative predecessors at high FPS.
"""
from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import time
from typing import Any

import torch

from src.alert_fsm import AlertFSM
from src.pair_temporal_dataset import T0_AGG_FEATURE_NAMES, _synthesize_candidate, aggregate_window_features
from src.temporal_verifiers import CausalWindows, FEATURE_NAMES, TrainScaler, make_model
from src.time_aware_windows import TIME_AWARE_FEATURE_NAMES, TimeAwareCausalWindows


class LearnedVerifierAdapter:
    """Streaming causal pair verifier that scores B2 candidates frame-by-frame."""

    def __init__(
        self,
        mode: str,
        checkpoint_path: Path,
        scaler_path: Path,
        *,
        window_frames: int = 8,
        hidden_size: int = 32,
        fsm_config: dict[str, Any] | None = None,
        history_context_frames: int = 16,
    ) -> None:
        if mode not in ('t0_last', 't0_agg', 'b3_gru', 'b3_gru_time_aware'):
            raise ValueError(f'Unsupported learned verifier mode: {mode}')
        self.mode = mode
        self.window_frames = int(window_frames)
        if history_context_frames < self.window_frames:
            raise ValueError('History context must cover the frame window')
        self.history_context_frames = int(history_context_frames)
        self.scaler_meta = json.loads(scaler_path.read_text(encoding='utf-8'))

        if mode in ('t0_last', 'b3_gru'):
            self.in_dim = len(FEATURE_NAMES) + 1
            self.scaler = TrainScaler.from_state(self.scaler_meta['scaler'])
            self.mean = None
            self.std = None
        elif mode == 't0_agg':
            self.in_dim = len(T0_AGG_FEATURE_NAMES)
            self.scaler = None
            self.mean, self.std = self.scaler_meta['agg_stats']
        else:
            self.in_dim = len(TIME_AWARE_FEATURE_NAMES) + 1
            self.scaler = None
            self.mean, self.std = self.scaler_meta['ta_stats']

        kind = 'gru' if mode in ('b3_gru', 'b3_gru_time_aware') else 'mlp'
        self.model = make_model(kind, input_size=self.in_dim, hidden_size=hidden_size)
        state_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.fsm_cfg = fsm_config or {
            'version': 'pair-fsm-rearm-v2',
            'high': 0.50,
            'low': 0.25,
            'confirm_frames': 2,
            'cooldown_frames': 0,
            'rearm_low_frames': 2,
            'missing_expire_frames': 30,
            'pre_frames': 0,
            'post_frames': 0,
        }
        self.reset()

    def reset(self) -> None:
        self.fsm = AlertFSM(self.fsm_cfg)
        # Historical replays retain 16. New time-aware runtimes use 18: 16
        # retained steps plus two predecessors needed by velocity/acceleration.
        self.frame_ring: deque[dict[str, Any]] = deque(maxlen=self.history_context_frames)
        self.last_video_id: str | None = None

    def _build_causal_window_for_pair(self, video_id: str, pair: list[int]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Reconstruct exact causal 8-frame and 16-step time-aware windows from past+current ring."""
        cw = CausalWindows(self.window_frames)
        ta_cw = TimeAwareCausalWindows() if self.mode == 'b3_gru_time_aware' else None
        win_out = None
        ta_out = None
        a_id, b_id = int(pair[0]), int(pair[1])

        ring_list = list(self.frame_ring)
        for idx, entry in enumerate(ring_list):
            obs_map = entry['obs_map']
            if a_id not in obs_map or b_id not in obs_map:
                # Gap in track observation: reset causal builders cleanly (no interpolation)
                cw = CausalWindows(self.window_frames)
                ta_cw = TimeAwareCausalWindows() if self.mode == 'b3_gru_time_aware' else None
                continue
            prev_row = ring_list[idx - 1]['raw_row'] if idx > 0 else None
            cand = _synthesize_candidate(entry['raw_row'], prev_row, [a_id, b_id])
            if cand is None:
                continue
            rec = {
                'video_id': video_id,
                'frame': entry['frame'],
                'tracks': [obs_map[a_id], obs_map[b_id]],
                'candidates': [cand],
            }
            win_out = cw.step(rec)[0]
            if ta_cw is not None:
                ta_out = ta_cw.step(entry['frame'], entry['pts_s'], rec)[0]
        return win_out, ta_out

    def _window_to_tensor(self, win: dict[str, Any], ta_win: dict[str, Any] | None) -> torch.Tensor:
        if self.mode == 't0_last':
            v = win['features'][-1]
            m = win['observation_mask'][-1]
            vec = (self.scaler.transform(v) if m else [0.0] * len(FEATURE_NAMES)) + [float(m)]
            return torch.tensor(vec, dtype=torch.float32)

        if self.mode == 'b3_gru':
            seq = [
                (self.scaler.transform(v) if m else [0.0] * len(FEATURE_NAMES)) + [float(m)]
                for v, m in zip(win['features'], win['observation_mask'])
            ]
            return torch.tensor(seq, dtype=torch.float32)

        if self.mode == 't0_agg':
            pts_by_f = {e['frame']: e['pts_s'] for e in self.frame_ring}
            pts_seq = [
                pts_by_f.get(f) if f is not None else None
                for f in win['window_frame_indices']
            ]
            agg = aggregate_window_features(win['features'], win['observation_mask'], pts_seq)
            scaled = [(float(x) - m) / s for x, m, s in zip(agg, self.mean, self.std)]
            return torch.tensor(scaled, dtype=torch.float32)

        # b3_gru_time_aware
        dim = len(TIME_AWARE_FEATURE_NAMES)
        ta_feats = ta_win['features'] if ta_win else [[0.0] * dim for _ in range(16)]
        ta_mask = ta_win['observation_mask'] if ta_win else ([0] * 15 + [1])
        seq = [
            ([(float(x) - m) / s for x, m, s in zip(v, self.mean, self.std)] if valid else [0.0] * dim) + [float(valid)]
            for v, valid in zip(ta_feats, ta_mask)
        ]
        return torch.tensor(seq, dtype=torch.float32)

    def step_frame(self, video_id: str, frame_idx: int, pts_s: float, b2_details: dict[str, Any]) -> dict[str, Any]:
        """Score all B2 candidates in a single frame and update the pair AlertFSM."""
        t0 = time.perf_counter()
        if video_id != self.last_video_id or (self.frame_ring and frame_idx != self.frame_ring[-1]['frame'] + 1):
            self.frame_ring.clear()
            self.last_video_id = video_id

        obs_map = {int(t['track_id']): t for t in b2_details.get('tracks', []) if t.get('observed', True)}
        cand_list = b2_details.get('candidates', [])
        cand_map = {tuple(sorted(int(x) for x in c['track_ids'])): c for c in cand_list}
        self.frame_ring.append({
            'frame': int(frame_idx),
            'pts_s': float(pts_s),
            'obs_map': obs_map,
            'cand_map': cand_map,
            'raw_row': {'b2_details': {'tracks': b2_details.get('tracks', []), 'candidates': cand_list}},
        })

        pair_scores = []
        tensors = []
        valid_pairs = []
        for cand in cand_list:
            pair = sorted(int(x) for x in cand['track_ids'])
            if len(pair) != 2 or pair[0] not in obs_map or pair[1] not in obs_map:
                continue
            win_out, ta_out = self._build_causal_window_for_pair(video_id, pair)
            if win_out is None:
                continue
            tensors.append(self._window_to_tensor(win_out, ta_out))
            valid_pairs.append(pair)

        if tensors:
            xb = torch.stack(tensors, dim=0)
            with torch.no_grad():
                probs = torch.sigmoid(self.model(xb)).view(-1).tolist()
            for pair, p in zip(valid_pairs, probs):
                pair_scores.append({'track_ids': pair, 'score': float(p)})

        fsm_out = self.fsm.step(video_id, frame_idx, pair_scores)
        active_pairs = [
            p for p in pair_scores
            if fsm_out['states'].get(str(tuple(sorted(p['track_ids'])))) in ('cooldown', 'confirmed')
            or any(e['track_ids'] == p['track_ids'] for e in fsm_out['emitted'])
        ]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            'frame_index': frame_idx,
            'timestamp_s': pts_s,
            'pair_scores': pair_scores,
            'emitted': fsm_out['emitted'],
            'states': fsm_out['states'],
            'active': len(active_pairs) > 0 or len(fsm_out['emitted']) > 0,
            'active_pairs': active_pairs,
            'classifier_ms': elapsed_ms,
        }
