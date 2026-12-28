"""Targeted unit tests verifying v033 evaluation correctness on synthetic cases."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.aggregate_v033_final_results import CONFIGS_9, eval_strict_event, eval_video_level
from src.expanded_event_evaluator import aggregate, score_episode_window


def _make_pred(vid: str, frames: int, fps: float, events_by_cfg: dict[str, list[dict]]) -> dict:
    return {
        "video_id": vid,
        "frames": frames,
        "source_fps": fps,
        "configs": {c: {"events": events_by_cfg.get(c, [])} for c in CONFIGS_9},
    }


def test_strict_event_tp_duplicate_early_late_and_negative_fp() -> None:
    policy = {"post_impact_tolerance_s": 0.5, "pre_impact_strict_zero": True}
    # 100 frames @ 20 fps = 5.0s; impact at frame 40 (2.0s), window [2.0s, 2.5s]
    items = [
        {"video_id": "pos_ontime", "scope_class": "car_to_car_collision", "strict_event_eligible": True, "gt_events": [{"corrected_impact_frame": 40}]},
        {"video_id": "pos_before", "scope_class": "car_to_car_collision", "strict_event_eligible": True, "gt_events": [{"corrected_impact_frame": 40}]},
        {"video_id": "pos_late", "scope_class": "car_to_car_collision", "strict_event_eligible": True, "gt_events": [{"corrected_impact_frame": 40}]},
        {"video_id": "neg_multi", "scope_class": "normal_traffic", "strict_event_eligible": False, "gt_events": []},
    ]
    preds = {
        # 1 on-time + 1 duplicate inside window -> 1 TP, 1 duplicate, 0 FN
        "pos_ontime": _make_pred("pos_ontime", 100, 20.0, {"B0": [
            {"frame_index": 42, "confidence": 0.8, "track_ids": [1, 2]},
            {"frame_index": 48, "confidence": 0.7, "track_ids": [1, 2]},
        ]}),
        # Alert at frame 30 (1.5s < 2.0s) -> outside_window_before -> 0 TP, 1 FN, 0 FP
        "pos_before": _make_pred("pos_before", 100, 20.0, {"B0": [
            {"frame_index": 30, "confidence": 0.9, "track_ids": [3, 4]},
        ]}),
        # Alert at frame 55 (2.75s > 2.5s) -> outside_window_after -> 0 TP, 1 FN, 0 FP
        "pos_late": _make_pred("pos_late", 100, 20.0, {"B0": [
            {"frame_index": 55, "confidence": 0.9, "track_ids": [5, 6]},
        ]}),
        # 3 alerts on 5.0s negative video -> 3 FP
        "neg_multi": _make_pred("neg_multi", 100, 20.0, {"B0": [
            {"frame_index": 10, "confidence": 0.6, "track_ids": [1, 2]},
            {"frame_index": 50, "confidence": 0.6, "track_ids": [3, 4]},
            {"frame_index": 80, "confidence": 0.6, "track_ids": [1, 2]},
        ]}),
    }

    res = eval_strict_event(items, preds, "B0", policy)
    assert res["tp"] == 1
    assert res["fn"] == 2
    assert res["fp"] == 4  # 3 FP on neg + 1 duplicate on pos_ontime in aggregate()
    assert res["false_alerts"] == 3
    assert res["duplicates"] == 1
    assert res["unknown_alerts"] == 2
    assert res["censored"] == 0
    assert res["evaluable_events"] == 3

    vres = eval_video_level(items, preds, "B0")
    assert vres["tp"] == 3  # video-level counts any alert on positive as TP!
    assert vres["fp"] == 1
    assert vres["fn"] == 0


def test_censored_positive_near_end_of_clip() -> None:
    policy = {"post_impact_tolerance_s": 0.5, "pre_impact_strict_zero": True}
    # 50 frames @ 20 fps = 2.5s (last pts = 2.45s); impact at frame 45 (2.25s), end = 2.75s > 2.45s -> censored
    items = [
        {"video_id": "pos_end", "scope_class": "car_to_car_collision", "strict_event_eligible": True, "gt_events": [{"corrected_impact_frame": 45}]},
    ]
    preds = {
        "pos_end": _make_pred("pos_end", 50, 20.0, {"B0": []}),
    }
    res = eval_strict_event(items, preds, "B0", policy)
    assert res["censored"] == 1
    assert res["fn"] == 0
    assert res["tp"] == 0
    assert res["evaluable_events"] == 0
