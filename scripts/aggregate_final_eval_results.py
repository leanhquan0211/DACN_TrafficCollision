"""Section 7 & 8: Final Evaluation Aggregator (Video-Level & Strict Event-Level, v032 Scope-Locked)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.expanded_event_evaluator import aggregate, score_episode_window


def prepare_eval_records(manifest_path: Path, preds_jsonl_path: Path) -> list[dict]:
    """Join v032 manifest GT (human/author/normal/multiple events) with 9-config predictions."""
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    preds = {}
    for ln in preds_jsonl_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            preds[obj["video_id"]] = obj

    entries = man.get("positives_video_level") or man.get("positives") or []
    entries = entries + man.get("negatives", []) + man.get("items", [])
    seen = set()
    records = []
    for it in entries:
        vid = it.get("video_id") or it.get("unique_source_id")
        if not vid or vid in seen or vid not in preds:
            continue
        seen.add(vid)
        pr = preds[vid]
        scope_cls = it.get("scope_class", "car_to_car_collision")
        gt_events = it.get("gt_events", [])
        is_pos = scope_cls == "car_to_car_collision"
        is_neg = scope_cls in ("normal_traffic", "near_miss")
        if not (is_pos or is_neg):
            continue
        first_frame = int(gt_events[0]["corrected_impact_frame"]) if gt_events else None
        records.append({
            "video_id": vid,
            "source_root": it.get("source_root", vid),
            "exposure_stratum": it.get("exposure_stratum"),
            "gt_is_positive": is_pos,
            "strict_event_eligible": bool(it.get("strict_event_eligible") and first_frame is not None),
            "gt_events": gt_events,
            "impact_frame": first_frame,
            "source_fps": pr["source_fps"],
            "frames": pr["frames"],
            "configs": pr["configs"],
        })
    return records


def compute_video_level_metrics(records: list[dict], cfg_name: str) -> dict:
    """Clip-level binary detection (at least 1 alert == positive). Explicitly NOT strict Event TP."""
    tp = fp = fn = tn = 0
    for r in records:
        pred_pos = len(r["configs"][cfg_name]["events"]) > 0
        is_pos = r["gt_is_positive"]
        if is_pos and pred_pos:
            tp += 1
        elif not is_pos and pred_pos:
            fp += 1
        elif is_pos and not pred_pos:
            fn += 1
        else:
            tn += 1
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(1, tp + fp + fn + tn)
    return {
        "level": "VIDEO_LEVEL_ONLY",
        "n_videos": len(records),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "f1": round(f1, 4), "accuracy": round(acc, 4),
    }


def compute_strict_event_metrics(records: list[dict], cfg_name: str, policy: dict) -> dict:
    """Strict Event-level evaluation ONLY on records with verified/author impact timestamp GT or verified normal."""
    scored = []
    for r in records:
        if r["gt_is_positive"] and not r.get("strict_event_eligible"):
            continue
        fps = max(1e-6, float(r["source_fps"]))
        pts = [i / fps for i in range(r["frames"])]
        flags = [False] * r["frames"]
        eps = []
        for ev in r["configs"][cfg_name]["events"]:
            fi = int(ev["frame_index"])
            if 0 <= fi < len(flags):
                flags[fi] = True
            eps.append({"frame_index": fi, "last_signal_frame": fi, "score": ev["confidence"], "track_ids": ev["track_ids"]})
        v_spec = {"id": r["video_id"], "label": "interval" if r["gt_is_positive"] else "negative", "onset": r.get("impact_frame")}
        scored.append({"id": r["video_id"], "label": v_spec["label"], "methods": {"m": score_episode_window(v_spec, pts, flags, eps, policy)}})
    agg = aggregate(scored, "m")
    agg["level"] = "STRICT_EVENT_LEVEL"
    agg["eligible_videos"] = len(scored)
    return agg


def main() -> None:
    print("Aggregator module ready: supports v032 manifests (human/author/multi-event/normal) across Video-Level & Strict Event-Level.")


if __name__ == "__main__":
    main()

