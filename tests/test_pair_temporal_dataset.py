"""Unit tests for Pair & Temporal Dataset builder, leak-free features, and loaders."""
from __future__ import annotations

import unittest

from src.pair_temporal_dataset import (
    PairTemporalDataset,
    T0_AGG_FEATURE_NAMES,
    aggregate_window_features,
    extract_pair_windows,
)
from src.pseudo_label_pairs import pseudo_label_event
from src.temporal_diagnostics import extract_shortcut_vector, rebalance_windows_by_event, run_shortcut_diagnostic
from src.temporal_training import validate_records
from src.temporal_verifiers import FEATURE_NAMES


def _track(tid: int, cx: float, speed: float = 0.02, age: int = 5) -> dict:
    return {
        'track_id': tid,
        'class_name': 'car',
        'confidence': 0.9,
        'bbox_norm': [cx - 0.05, 0.4, cx + 0.05, 0.6],
        'center_norm': [cx, 0.5],
        'size_norm': 0.15,
        'observed': True,
        'velocity_valid': True,
        'history_valid': True,
        'vx_per_frame': speed,
        'vy_per_frame': 0.0,
        'speed_per_frame': abs(speed),
        'speed_change_per_frame': 0.001,
        'direction_change_radians': 0.05,
        'track_age': age,
    }


def _rows(count: int, gap_at: int | None = None) -> list[dict]:
    out = []
    for i in range(count):
        if i == gap_at:
            tracks = [_track(1, 0.3 + i * 0.01)]
        else:
            tracks = [_track(1, 0.3 + i * 0.01), _track(2, 0.7 - i * 0.01)]
        out.append({
            'frame_index': i,
            'timestamp_s': i * 0.04,
            'b2_details': {
                'frame': i,
                'tracks': tracks,
                'candidates': [],
            },
        })
    return out


class PairTemporalDatasetTests(unittest.TestCase):
    def test_causal_windows_no_fake_motion_across_gap(self):
        rows = _rows(8, gap_at=4)
        wins = extract_pair_windows('v1', rows, [1, 2], {3, 6}, window_frames=5)
        self.assertEqual([w['frame'] for w in wins], [3, 6])
        # Frame 3 has 4 contiguous observations (0..3), left-padded with 1 zero
        self.assertEqual(wins[0]['observation_mask'], [0, 1, 1, 1, 1])
        self.assertEqual(wins[0]['window_frame_indices'], [None, 0, 1, 2, 3])
        # Frame 6 restarts after gap at frame 4 -> only frames 5 and 6 observed
        self.assertEqual(wins[1]['observation_mask'], [0, 0, 0, 1, 1])
        self.assertEqual(wins[1]['window_frame_indices'], [None, None, None, 5, 6])

    def test_t0_aggregate_features_finite_and_causal(self):
        rows = _rows(6)
        win = extract_pair_windows('v1', rows, [1, 2], {5}, window_frames=4)[0]
        agg = aggregate_window_features(win['features'], win['observation_mask'], win['window_pts_s'])
        self.assertEqual(len(agg), len(T0_AGG_FEATURE_NAMES))
        self.assertAlmostEqual(agg[-2], 1.0)
        self.assertAlmostEqual(agg[-1], 0.12, places=5)

    def test_dataset_loader_modes_and_group_validation(self):
        rows = _rows(6)
        win_a = extract_pair_windows('va', rows, [1, 2], {5}, window_frames=4)[0]
        win_b = extract_pair_windows('vb', rows, [1, 2], {5}, window_frames=4)[0]
        agg_a = aggregate_window_features(win_a['features'], win_a['observation_mask'], win_a['window_pts_s'])
        agg_b = aggregate_window_features(win_b['features'], win_b['observation_mask'], win_b['window_pts_s'])

        def make_rec(split, label, vid, gid, cid, ev, win, agg):
            return {
                'split': split,
                'label': label,
                'label_status': 'verified',
                'label_source': 'test',
                'group_id': gid,
                'video_id': vid,
                'camera_id': cid,
                'source_event_id': ev,
                'frame': 5,
                'label_frame_interval': [5, 5],
                'window_frame_indices': win['window_frame_indices'],
                'observation_mask': win['observation_mask'],
                'features': win['features'],
                't0_aggregate_features': agg,
            }

        recs = [
            make_rec('train', 1, 'v_tp', 'g_tp', 'c_tp', 'e1', win_a, agg_a),
            make_rec('train', 0, 'v_tn', 'g_tn', 'c_tn', None, win_b, agg_b),
            make_rec('val', 1, 'v_vp', 'g_vp', 'c_vp', 'e2', win_a, agg_a),
            make_rec('val', 0, 'v_vn', 'g_vn', 'c_vn', None, win_b, agg_b),
        ]
        counts = validate_records(recs, 4)
        self.assertEqual(counts['train_records'], 2)
        self.assertEqual(counts['val_records'], 2)

        for mode, exp_shape in [
            ('b3_gru', (4, len(FEATURE_NAMES) + 1)),
            ('b3_gru_time_aware', (16, 14)),
            ('t0_last', (len(FEATURE_NAMES) + 1,)),
            ('t0_agg', (len(T0_AGG_FEATURE_NAMES),)),
        ]:
            ds = PairTemporalDataset(recs, split='train', mode=mode)
            x, y = ds[0]
            self.assertEqual(tuple(x.shape), exp_shape)
            self.assertEqual(tuple(y.shape), (1,))

    def test_strict_same_source_negative_exclusion(self):
        from src.same_source_negatives import mine_same_source_negatives
        t1 = _track(1, 0.45, age=8)
        t2 = _track(2, 0.50, age=8)
        t3 = _track(10, 0.15, age=8)
        t4 = _track(11, 0.20, age=8)
        rows = []
        for i in range(60):
            rows.append({
                'frame_index': i,
                'timestamp_s': i * 0.10,
                'b2_details': {
                    'frame': i,
                    'tracks': [t1, t2, t3, t4],
                    'candidates': [
                        {'track_ids': [1, 2], 'iou': 0.15, 'distance_norm': 0.05, 'approach_per_frame': 0.02, 'rule_score': 0.75},
                        {'track_ids': [10, 11], 'iou': 0.02, 'distance_norm': 0.05, 'approach_per_frame': 0.01, 'rule_score': 0.50},
                    ],
                },
            })
        # Onset at frame 40 (t=4.0s), author_bbox around [0.35, 0.35, 0.65, 0.65], positive pair [1, 2]
        negs = mine_same_source_negatives('v_ss', rows, 40, [0.35, 0.35, 0.65, 0.65], [1, 2], max_per_video=2)
        self.assertTrue(len(negs) >= 1)
        for n in negs:
            # Must not touch positive tracks 1 or 2, and must be outside [onset-2.0s, onset+4.0s] -> frame <= 20
            self.assertEqual(n['track_ids'], [10, 11])
            self.assertLessEqual(n['frame'], 20)

    def test_pseudo_label_rejects_crowded_and_accepts_clear_pair(self):
        v = {'id': 'test_vid', 'onset': 3, 'author_bbox_norm': [0.35, 0.35, 0.65, 0.65]}
        t1 = _track(1, 0.45, age=5)
        t1['bbox_norm'] = [0.38, 0.4, 0.52, 0.6]
        t2 = _track(2, 0.55, age=5)
        t2['bbox_norm'] = [0.48, 0.4, 0.62, 0.6]
        t3 = _track(3, 0.50, age=5)
        t3['bbox_norm'] = [0.40, 0.42, 0.60, 0.58]

        def mk_rows(cands):
            return [{
                'frame_index': i,
                'timestamp_s': i * 0.04,
                'b2_details': {'frame': i, 'tracks': [t1, t2, t3], 'candidates': cands},
            } for i in range(5)]

        clear_cands = [{'track_ids': [1, 2], 'iou': 0.12, 'distance_norm': 0.3, 'approach_per_frame': 0.05}]
        res_clear = pseudo_label_event(v, mk_rows(clear_cands))
        self.assertEqual(res_clear['status'], 'pseudo_label')
        self.assertEqual(res_clear['track_ids'], [1, 2])

        crowded_cands = [
            {'track_ids': [1, 2], 'iou': 0.12, 'distance_norm': 0.3, 'approach_per_frame': 0.05},
            {'track_ids': [1, 3], 'iou': 0.10, 'distance_norm': 0.3, 'approach_per_frame': 0.05},
        ]
        res_crowded = pseudo_label_event(v, mk_rows(crowded_cands))
        self.assertEqual(res_crowded['status'], 'uncertain')
        self.assertEqual(res_crowded['reason'], 'crowded_ambiguous_candidates')

    def test_shortcut_diagnostic_and_event_rebalance(self):
        rows = _rows(6)
        win = extract_pair_windows('v_cadp', rows, [1, 2], {5}, window_frames=4)[0]
        recs = []
        for f_idx in range(6):
            r = {
                'split': 'train' if f_idx < 4 else 'val',
                'label': 1,
                'label_status': 'verified',
                'label_source': 'test',
                'group_id': 'g1' if f_idx < 4 else 'g2',
                'video_id': 'v_cadp' if f_idx < 4 else 'v_val_pos',
                'camera_id': 'c1' if f_idx < 4 else 'c2',
                'source_event_id': 'e1' if f_idx < 4 else 'e2',
                'frame': f_idx,
                'label_frame_interval': [0, 5],
                'window_frame_indices': win['window_frame_indices'],
                'window_pts_s': win['window_pts_s'],
                'observation_mask': win['observation_mask'],
                'features': win['features'],
            }
            recs.append(r)
        for idx, sp in enumerate(('train', 'val')):
            recs.append({
                'split': sp,
                'label': 0,
                'label_status': 'verified',
                'label_source': 'test',
                'group_id': f'gn_{idx}',
                'video_id': f'vn_{idx}',
                'camera_id': f'cn_{idx}',
                'source_event_id': None,
                'frame': 5,
                'label_frame_interval': [0, 5],
                'window_frame_indices': win['window_frame_indices'],
                'window_pts_s': win['window_pts_s'],
                'observation_mask': win['observation_mask'],
                'features': win['features'],
            })
        sv = extract_shortcut_vector(recs[0])
        self.assertEqual(len(sv), 6)
        bal, stats = rebalance_windows_by_event(recs, max_pos_per_event=2, min_obs_preferred=4)
        self.assertEqual(stats['after_pos'], 4)
        diag = run_shortcut_diagnostic(bal, epochs=5)
        self.assertIn('val_pr_auc', diag)


if __name__ == '__main__':
    unittest.main()
