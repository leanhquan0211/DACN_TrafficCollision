"""Download completed Phase A B0/B1 parity outputs, evaluate Cohort C, and compare with v033."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.aggregate_v033_final_results import eval_strict_event, eval_video_level  # noqa: E402
from scripts.kaggle_manager import _run_kaggle  # noqa: E402

KAGGLE_USER = "laqun0211"
V033_DIR = ROOT / "outputs/final_evaluation/v033_locked_final_results"
V036_DIR = ROOT / "outputs/research_planning/v036_parity_and_e4_preparation"
LOCAL_OUT = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local"))) / "DACN_v036_parity/outputs"


def main() -> int:
    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    preds: dict[str, dict] = {}
    summaries = {}
    for part in (1, 2):
        kid = f"{KAGGLE_USER}/dacn-v036-b0-b1-parity-part-{part}"
        pdir = LOCAL_OUT / f"part{part}"
        pdir.mkdir(parents=True, exist_ok=True)
        st = _run_kaggle(["kernels", "status", kid], check=False)
        txt = (st.stdout or st.stderr or "").strip()
        if "complete" not in txt.lower():
            print(f"PART_{part}_NOT_COMPLETE:", txt)
            return 2
        _run_kaggle(["kernels", "output", kid, "-p", str(pdir)], check=True)
        ep_file = pdir / f"b0_b1_parity_part{part}.jsonl"
        for ln in ep_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                preds[obj["video_id"]] = obj
        sum_file = pdir / f"parity_summary_part{part}.json"
        if sum_file.is_file():
            summaries[f"part{part}"] = json.loads(sum_file.read_text(encoding="utf-8"))

    assert len(preds) == 107, f"Expected 107 Cohort C videos, got {len(preds)}"

    cc = json.loads((V033_DIR / "locked_manifests/cohort_c_independent_car_to_car.json").read_text(encoding="utf-8"))
    agg_v33 = json.loads((V033_DIR / "final_eval_aggregated_v033.json").read_text(encoding="utf-8"))
    policy = {"post_impact_tolerance_s": 0.5, "pre_impact_strict_zero": True}
    c_tad_neg = [x for x in cc["negatives"] if x["dataset"] == "TAD"]

    res = {"summaries": summaries, "unique_videos": len(preds), "corrected": {}, "v033_comparison": {}}
    for cfg in ("B0_scene_quiet30", "B1_scene_quiet30"):
        res["corrected"][cfg] = {
            "cohort_c_strict_combined_neg_76": eval_strict_event(cc["positives_strict"] + cc["negatives"], preds, cfg, policy),
            "cohort_c_strict_verified_neg_19": eval_strict_event(cc["positives_strict"] + c_tad_neg, preds, cfg, policy),
            "cohort_c_video_level_combined_neg_76": eval_video_level(cc["positives_video_level"] + cc["negatives"], preds, cfg),
        }
    for cfg in ("B0", "B1"):
        res["v033_comparison"][cfg] = {
            "cohort_c_strict_combined_neg_76": agg_v33["cohort_c_strict_combined_neg_76"][cfg],
            "cohort_c_strict_verified_neg_19": agg_v33["cohort_c_strict_verified_neg_19"][cfg],
            "cohort_c_video_level_combined_neg_76": agg_v33["cohort_c_video_level_combined_neg_76"][cfg],
        }

    out_path = V036_DIR / "phase_a_corrected_b0_b1_results.json"
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PHASE_A_FINALIZED ->", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
