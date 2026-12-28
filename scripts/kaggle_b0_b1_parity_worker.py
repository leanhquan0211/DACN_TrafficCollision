"""Phase A: Targeted B0/B1 Parity Worker for Cohort C (107 videos).

Runs B0 (yolov8s@960, FP32, conf=0.27, iou=0.70, max_det=100) ONCE per frame,
computes B1 (k=3 of n=5, ema_alpha=0.40), and recovers full alert episodes using
the shared `scene_edges(..., quiet=30)` implementation from `score_expanded_development.py`.
Exports ONLY output artifacts (episodes JSONL + compressed per-frame scores + summary).
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path
import sys

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_collision_mvp import SceneAlerts  # noqa: E402


def scene_edges(rows: list[dict], signal: list[bool], quiet: int) -> list[dict]:
    """Reuse shared SceneAlerts('b1-only', quiet) edge grouping matching score_expanded_development.py."""
    merger = SceneAlerts("b1-only", quiet)
    for row, on in zip(rows, signal, strict=True):
        merger.step({"frame_index": row["frame_index"], "timestamp_s": row["timestamp_s"], "B1": {"active": on}, "B2": {"active": False}})
    return merger.events


def compute_b0_b1_episodes(
    frame_rows: list[dict],
    *,
    quiet_frames: int = 30,
) -> dict[str, list[dict]]:
    """Compute B0 and B1 alert episodes from per-frame appearance scores using shared scene_edges."""
    b0_sig = [bool(r["b0_active"]) for r in frame_rows]
    b1_sig = [bool(r["b1_kofn_on"]) for r in frame_rows]
    b0_eps = scene_edges(frame_rows, b0_sig, quiet_frames)
    b1_eps = scene_edges(frame_rows, b1_sig, quiet_frames)

    def _fmt(eps: list[dict], score_key: str) -> list[dict]:
        out = []
        for ep in eps:
            fi = int(ep["frame_index"])
            last_fi = int(ep.get("last_signal_frame", fi))
            out.append({
                "frame_index": fi,
                "last_signal_frame": last_fi,
                "timestamp_s": round(float(ep["timestamp_s"]), 6),
                "last_signal_timestamp_s": round(float(ep.get("last_signal_timestamp_s", ep["timestamp_s"])), 6),
                "track_ids": [],
                "confidence": round(float(frame_rows[fi][score_key]), 6),
            })
        return out

    return {
        "B0_scene_quiet30": _fmt(b0_eps, "b0_max_conf"),
        "B1_scene_quiet30": _fmt(b1_eps, "b1_ema"),
    }


def run_video_b0_b1(
    video_path: Path,
    app_model,
    base_cfg: dict,
    device: str,
    *,
    quiet_frames: int = 30,
) -> tuple[list[dict], dict]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    b0_conf = float(base_cfg["b0_conf"])
    b0_imgsz = int(base_cfg["b0_imgsz"])
    b0_iou = float(base_cfg["b0_nms_iou"])
    b0_max_det = int(base_cfg["b0_max_det"])
    win_n = int(base_cfg["b1_window_n"])
    win_k = int(base_cfg["b1_k"])
    ema_alpha = float(base_cfg["b1_ema_alpha"])

    b1_hist: list[bool] = []
    b1_ema = 0.0
    frame_rows: list[dict] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_s = idx / fps
        res = app_model.predict(
            frame,
            imgsz=b0_imgsz,
            conf=b0_conf,
            iou=b0_iou,
            max_det=b0_max_det,
            device=device,
            verbose=False,
        )
        max_c = 0.0
        n_boxes = 0
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            confs = res[0].boxes.conf.cpu().tolist()
            n_boxes = len(confs)
            max_c = max(float(c) for c in confs)
        b0_on = max_c >= b0_conf
        b1_hist.append(b0_on)
        if len(b1_hist) > win_n:
            b1_hist.pop(0)
        b1_ema = ema_alpha * max_c + (1.0 - ema_alpha) * b1_ema
        b1_on = sum(1 for x in b1_hist if x) >= win_k
        frame_rows.append({
            "frame_index": idx,
            "timestamp_s": round(t_s, 6),
            "b0_max_conf": round(max_c, 6),
            "b0_active": b0_on,
            "b0_n_boxes": n_boxes,
            "b1_kofn_on": b1_on,
            "b1_ema": round(b1_ema, 6),
        })
        idx += 1
    cap.release()
    episodes = compute_b0_b1_episodes(frame_rows, quiet_frames=quiet_frames)
    meta = {"frames": idx, "source_fps": fps}
    return frame_rows, {"episodes": episodes, **meta}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--media-roots", type=Path, nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--part-tag", default="part1")
    ap.add_argument("--quiet-frames", type=int, default=30)
    args = ap.parse_args()

    from ultralytics import YOLO

    base_cfg = json.loads((ROOT / "configs/final_fusion_system_v1.json").read_text(encoding="utf-8"))
    device = "0" if torch.cuda.is_available() else "cpu"
    app_model = YOLO(str(ROOT / base_cfg["b0_checkpoint"]))

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    videos = manifest["videos"]

    # Index MP4 files across attached Kaggle media roots
    mp4_index: dict[str, Path] = {}
    for mr in args.media_roots:
        if mr.exists():
            for p in mr.rglob("*.mp4"):
                mp4_index[p.stem] = p
                mp4_index[p.name] = p

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ep_path = args.out_dir / f"b0_b1_parity_{args.part_tag}.jsonl"
    fr_path = args.out_dir / f"b0_b1_frame_scores_{args.part_tag}.jsonl.gz"

    t0 = time.perf_counter()
    total_frames = 0
    processed = 0
    with ep_path.open("w", encoding="utf-8") as ep_f, gzip.open(fr_path, "wt", encoding="utf-8") as fr_f:
        for it in videos:
            vid = it["video_id"]
            vp = mp4_index.get(vid) or mp4_index.get(Path(it["mp4_rel_path"]).name)
            if vp is None or not vp.is_file():
                raise FileNotFoundError(f"Missing MP4 for {vid}")
            frows, res = run_video_b0_b1(vp, app_model, base_cfg, device, quiet_frames=args.quiet_frames)
            total_frames += res["frames"]
            processed += 1
            ep_f.write(json.dumps({
                "video_id": vid,
                "source_fps": res["source_fps"],
                "frames": res["frames"],
                "configs": {
                    "B0_scene_quiet30": {"events": res["episodes"]["B0_scene_quiet30"]},
                    "B1_scene_quiet30": {"events": res["episodes"]["B1_scene_quiet30"]},
                },
            }) + "\n")
            fr_f.write(json.dumps({"video_id": vid, "source_fps": res["source_fps"], "frames": frows}) + "\n")

    elapsed = time.perf_counter() - t0
    summary = {
        "part_tag": args.part_tag,
        "videos": processed,
        "total_frames": total_frames,
        "elapsed_s": round(elapsed, 2),
        "throughput_fps": round(total_frames / max(1e-6, elapsed), 2),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "quiet_frames": args.quiet_frames,
    }
    (args.out_dir / f"parity_summary_{args.part_tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("PARITY_DONE:", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
