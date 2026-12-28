from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.kaggle_manager import _run_kaggle, cmd_monitor, cmd_submit_kernel  # noqa: E402


def wait_for_dataset_ready(dataset_slug: str, timeout_s: int = 120) -> str:
    deadline = time.time() + timeout_s
    last_out = ""
    while time.time() < deadline:
        proc = _run_kaggle(["datasets", "status", dataset_slug], check=False)
        last_out = (proc.stdout or proc.stderr or "").strip()
        if proc.returncode == 0 and "ready" in last_out.lower():
            return last_out
        time.sleep(5)
    return last_out


def compare_parity(local_path: Path, kaggle_path: Path, out_path: Path) -> dict:
    local_data = json.loads(local_path.read_text(encoding="utf-8"))
    kaggle_data = json.loads(kaggle_path.read_text(encoding="utf-8"))

    report = {
        "local_gpu": local_data.get("gpu_name"),
        "kaggle_gpu": kaggle_data.get("gpu_name"),
        "videos": {},
        "all_events_exact_match": True,
        "max_score_diff": 0.0,
    }

    local_videos = local_data.get("videos", {})
    kaggle_videos = kaggle_data.get("videos", {})
    for vid_id in sorted(set(local_videos) | set(kaggle_videos)):
        lv = local_videos.get(vid_id, {})
        kv = kaggle_videos.get(vid_id, {})
        v_rep = {
            "frames_match": lv.get("frames") == kv.get("frames"),
            "local_frames": lv.get("frames"),
            "kaggle_frames": kv.get("frames"),
            "local_b0_active_frames": lv.get("b0_active_frames"),
            "kaggle_b0_active_frames": kv.get("b0_active_frames"),
            "local_b2_cand_frames": lv.get("b2_cand_frames"),
            "kaggle_b2_cand_frames": kv.get("b2_cand_frames"),
            "configs": {},
        }
        l_cfgs = lv.get("configs", {})
        k_cfgs = kv.get("configs", {})
        for cfg_name in sorted(set(l_cfgs) | set(k_cfgs)):
            lc = l_cfgs.get(cfg_name, {})
            kc = k_cfgs.get(cfg_name, {})
            l_ev = lc.get("events", [])
            k_ev = kc.get("events", [])
            events_match = (
                len(l_ev) == len(k_ev)
                and all(
                    e1.get("frame_index") == e2.get("frame_index")
                    and e1.get("track_ids") == e2.get("track_ids")
                    for e1, e2 in zip(l_ev, k_ev)
                )
            )
            if not events_match:
                report["all_events_exact_match"] = False
            score_diff = abs(
                float(lc.get("max_frame_score", 0.0)) - float(kc.get("max_frame_score", 0.0))
            )
            lh10 = lc.get("frame_scores_head10", [])
            kh10 = kc.get("frame_scores_head10", [])
            head10_diff = max((abs(float(a) - float(b)) for a, b in zip(lh10, kh10)), default=0.0)
            report["max_score_diff"] = max(report["max_score_diff"], round(score_diff, 6))
            v_rep["configs"][cfg_name] = {
                "events_match": events_match,
                "local_events": l_ev,
                "kaggle_events": k_ev,
                "peak_score_diff": round(score_diff, 6),
                "head10_max_abs_diff": round(head10_diff, 6),
                "local_max_score": lc.get("max_frame_score"),
                "kaggle_max_score": kc.get("max_frame_score"),
            }
        report["videos"][vid_id] = v_rep

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    dataset_slug = "laqun0211/dacn-final-eval-parity-bundle"
    kernel_dir = ROOT / "kaggle" / "parity_kernel"
    kernel_id = "laqun0211/dacn-final-eval-dev-parity"
    out_dl = ROOT / ".tmp" / "kaggle_parity_out"
    local_json = ROOT / ".tmp" / "parity_local.json"
    comp_out = ROOT / "outputs" / "data_audits" / "v030_kaggle_final_eval_bundle" / "kaggle_parity_comparison.json"

    print(f"Checking dataset readiness: {dataset_slug}")
    ds_status = wait_for_dataset_ready(dataset_slug, timeout_s=120)
    print(f"Dataset status: {ds_status}")

    print(f"Submitting Kaggle kernel from {kernel_dir}")
    sub = cmd_submit_kernel(kernel_dir)
    print("Submit result:", json.dumps(sub, ensure_ascii=False))

    print(f"Monitoring {kernel_id} -> {out_dl}")
    mon = cmd_monitor(kernel_id, out_dl, poll_s=15, max_polls=40)
    print("Monitor result:", json.dumps(mon, ensure_ascii=False))

    kaggle_json = out_dl / "parity_kaggle.json"
    if not kaggle_json.exists():
        print(f"ERROR: Missing {kaggle_json}")
        return 1

    if not local_json.exists():
        print(f"ERROR: Missing {local_json}")
        return 1

    report = compare_parity(local_json, kaggle_json, comp_out)
    print("Comparison summary:", json.dumps({
        "local_gpu": report["local_gpu"],
        "kaggle_gpu": report["kaggle_gpu"],
        "all_events_exact_match": report["all_events_exact_match"],
        "max_score_diff": report["max_score_diff"],
        "comparison_path": str(comp_out),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

