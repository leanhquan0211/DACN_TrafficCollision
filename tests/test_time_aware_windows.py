"""Unit tests for TimeAwareCausalWindows: variable FPS, gaps, anomalous PTS, and causality."""
from __future__ import annotations

import unittest

from src.time_aware_windows import TimeAwareCausalWindows, TIME_AWARE_FEATURE_NAMES


def _rec(vid: str, cx1: float, cx2: float) -> dict:
    return {
        'video_id': vid,
        'tracks': [
            {'track_id': 1, 'observed': True, 'center_norm': [cx1, 0.5], 'confidence': 0.9, 'direction_change_radians': 0.05},
            {'track_id': 2, 'observed': True, 'center_norm': [cx2, 0.5], 'confidence': 0.9, 'direction_change_radians': 0.05},
        ],
        'candidates': [
            {'track_ids': [1, 2], 'distance_norm': abs(cx2 - cx1) / 0.1, 'iou': 0.05},
        ],
    }


class TimeAwareWindowTests(unittest.TestCase):
    def test_variable_fps_consistent_velocity_per_sec(self):
        # 5 FPS (dt=0.2s) vs 20 FPS (dt=0.05s) moving at identical 0.20 norm/sec
        cw5 = TimeAwareCausalWindows(horizon_s=0.40, max_gap_s=0.25, max_steps=16)
        cw20 = TimeAwareCausalWindows(horizon_s=0.40, max_gap_s=0.25, max_steps=16)

        cw5.step(0, 0.0, _rec('v5', 0.30, 0.70))
        out5 = cw5.step(1, 0.20, _rec('v5', 0.34, 0.66))[0]

        for i in range(5):
            out20 = cw20.step(i, i * 0.05, _rec('v20', 0.30 + i * 0.01, 0.70 - i * 0.01))[0]

        idx_spd_a = TIME_AWARE_FEATURE_NAMES.index('speed_a_per_sec')
        self.assertAlmostEqual(out5['features'][-1][idx_spd_a], 0.20, places=4)
        self.assertAlmostEqual(out20['features'][-1][idx_spd_a], 0.20, places=4)
        self.assertEqual(out5['physical_duration_s'], 0.2)
        self.assertEqual(out20['physical_duration_s'], 0.2)

    def test_long_gap_resets_history_no_fake_interpolation(self):
        cw = TimeAwareCausalWindows(horizon_s=0.40, max_gap_s=0.25, max_steps=8)
        cw.step(0, 0.0, _rec('v', 0.30, 0.70))
        cw.step(1, 0.05, _rec('v', 0.31, 0.69))
        # Gap of 0.30s > max_gap_s=0.25s -> history must reset
        out = cw.step(2, 0.35, _rec('v', 0.40, 0.60))[0]
        self.assertEqual(sum(out['observation_mask']), 1)
        self.assertEqual(out['features'][-1][TIME_AWARE_FEATURE_NAMES.index('motion_valid')], 0.0)

    def test_anomalous_non_increasing_pts_resets_cleanly(self):
        cw = TimeAwareCausalWindows(horizon_s=0.40, max_gap_s=0.25, max_steps=8)
        cw.step(0, 0.10, _rec('v', 0.30, 0.70))
        out = cw.step(1, 0.08, _rec('v', 0.31, 0.69))[0]
        self.assertEqual(sum(out['observation_mask']), 1)

    def test_strictly_causal_no_future_leakage(self):
        cw = TimeAwareCausalWindows(horizon_s=0.40, max_gap_s=0.25, max_steps=8)
        out_t1 = cw.step(1, 0.04, _rec('v', 0.31, 0.69))[0]
        # Verify window_frame_indices only contains <= current frame
        observed_frames = [f for f in out_t1['window_frame_indices'] if f is not None]
        self.assertTrue(all(f <= 1 for f in observed_frames))


if __name__ == '__main__':
    unittest.main()
