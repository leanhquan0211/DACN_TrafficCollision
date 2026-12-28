"""Synthetic parity tests for Phase A B0/B1 scene_edges vs 1-event cap."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.kaggle_b0_b1_parity_worker import compute_b0_b1_episodes  # noqa: E402
from src.expanded_event_evaluator import aggregate, score_episode_window  # noqa: E402


def test_scene_edges_recovers_second_episode_after_early_false_alarm() -> None:
    # 120 frames @ 20 fps = 6.0s
    # Early FA at frames 5..7 (0.25s..0.35s), quiet for 35 frames (> quiet_frames=30),
    # then true impact at frames 60..64 (3.0s..3.2s)
    rows = []
    for i in range(120):
        early = 5 <= i <= 7
        impact = 60 <= i <= 64
        conf = 0.45 if (early or impact) else 0.05
        on = early or impact
        rows.append({
            "frame_index": i,
            "timestamp_s": i / 20.0,
            "b0_max_conf": conf,
            "b0_active": on,
            "b1_kofn_on": on,
            "b1_ema": conf,
        })

    eps = compute_b0_b1_episodes(rows, quiet_frames=30)
    b0_eps = eps["B0_scene_quiet30"]
    assert len(b0_eps) == 2
    assert b0_eps[0]["frame_index"] == 5
    assert b0_eps[1]["frame_index"] == 60
    assert b0_eps[1]["last_signal_frame"] == 64

    # Score against strict protocol [3.0s, 3.5s]
    pts = [r["timestamp_s"] for r in rows]
    flags = [False] * 120
    for ep in b0_eps:
        for f in range(ep["frame_index"], ep["last_signal_frame"] + 1):
            flags[f] = True
    policy = {"impact_detection_post_s": 0.5, "early_window_s": 0.0}
    spec = {"id": "syn_pos", "label": "point", "onset": 60, "event_id": "syn_pos_ev0"}
    res = score_episode_window(spec, pts, flags, b0_eps, policy)
    agg = aggregate([{"id": "syn_pos", "label": "point", "duration_seconds": 6.0, "verified_fps": True, "methods": {"m": res}}], "m")
    assert agg["tp"] == 1
    assert agg["fn"] == 0
    assert agg["unknown_alerts"] == 1  # early FA before impact


def test_negative_video_counts_all_rearmed_episodes_as_fp() -> None:
    # 100 frames @ 20 fps = 5.0s; 2 separate FA bursts separated by 40 quiet frames (> 30)
    rows = []
    for i in range(100):
        on = (5 <= i <= 7) or (50 <= i <= 52)
        rows.append({
            "frame_index": i,
            "timestamp_s": i / 20.0,
            "b0_max_conf": 0.40 if on else 0.05,
            "b0_active": on,
            "b1_kofn_on": on,
            "b1_ema": 0.40 if on else 0.05,
        })
    eps = compute_b0_b1_episodes(rows, quiet_frames=30)
    assert len(eps["B0_scene_quiet30"]) == 2
    pts = [r["timestamp_s"] for r in rows]
    flags = [r["b0_active"] for r in rows]
    policy = {"impact_detection_post_s": 0.5, "early_window_s": 0.0}
    spec = {"id": "syn_neg", "label": "negative", "onset": None, "event_id": None}
    res = score_episode_window(spec, pts, flags, eps["B0_scene_quiet30"], policy)
    agg = aggregate([{"id": "syn_neg", "label": "negative", "duration_seconds": 5.0, "verified_fps": True, "methods": {"m": res}}], "m")
    assert agg["fp"] == 2
    assert agg["false_alerts"] == 2


def test_isolated_kaggle_bundle_imports_without_full_scripts_tree() -> None:
    """Regression test: isolated work_repo with only parity bundle + src/ must import & run --help."""
    import shutil
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "work_repo"
        (work / "scripts").mkdir(parents=True)
        shutil.copytree(ROOT / "src", work / "src")
        shutil.copy2(ROOT / "scripts/kaggle_b0_b1_parity_worker.py", work / "scripts/kaggle_b0_b1_parity_worker.py")
        shutil.copy2(ROOT / "scripts/run_collision_mvp.py", work / "scripts/run_collision_mvp.py")
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", str(work / "scripts/kaggle_b0_b1_parity_worker.py"), "--help"],
            cwd=str(work),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"Isolated import/CLI failed: {proc.stderr}"
