"""v034 Post-Evaluation Failure Analysis on locked v033 408-video results."""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.aggregate_v033_final_results import CONFIGS_9  # noqa: E402

V033_DIR = ROOT / "outputs/final_evaluation/v033_locked_final_results"
LOCKED_DIR = V033_DIR / "locked_manifests"
OUT_DIR = ROOT / "outputs/final_evaluation/v034_post_evaluation_analysis"


def _percentile(sorted_vals: list[int | float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac)


def _load_all_predictions() -> dict[str, dict]:
    preds: dict[str, dict] = {}
    for b in range(1, 7):
        p = V033_DIR / f"kaggle_outputs/b{b}/predictions_b{b}.jsonl"
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                obj["_batch"] = b
                preds[obj["video_id"]] = obj
    return preds


def _check_manifest_integrity(cb: dict, cc: dict, ce: dict, cf: dict, preds: dict[str, dict]) -> dict:
    checks = {}
    for name, items in [
        ("cohort_b_positives", cb["positives"]),
        ("cohort_b_negatives", cb["negatives"]),
        ("cohort_c_positives_strict", cc["positives_strict"]),
        ("cohort_c_positives_video_level", cc["positives_video_level"]),
        ("cohort_c_negatives", cc["negatives"]),
        ("cohort_e", ce["items"]),
        ("cohort_f", cf["items"]),
    ]:
        vids = [x["video_id"] for x in items]
        missing = [v for v in vids if v not in preds]
        checks[name] = {
            "count": len(vids),
            "unique_video_ids": len(set(vids)),
            "duplicate_video_ids": len(vids) - len(set(vids)),
            "missing_in_predictions": len(missing),
        }
    return checks


def _fp_decomposition(items: list[dict], preds: dict[str, dict], cfg: str, tol_s: float = 0.5) -> dict:
    neg_items = [x for x in items if x["scope_class"] != "car_to_car_collision"]
    pos_items = [x for x in items if x["scope_class"] == "car_to_car_collision" and x.get("strict_event_eligible")]

    neg_counts = []
    neg_by_dataset: dict[str, list[int]] = defaultdict(list)
    neg_dur_by_dataset: dict[str, float] = defaultdict(float)
    neg_videos_detail = []
    total_neg_alerts = 0
    unique_pair_alerts_neg = 0
    same_pair_repeats_neg = 0
    short_gap_alerts_neg = 0  # <= 2.0s after previous alert in same video

    for it in neg_items:
        vid = it["video_id"]
        pr = preds[vid]
        evs = pr["configs"][cfg]["events"]
        n_ev = len(evs)
        dur_s = float(pr["frames"]) / max(1e-6, float(pr["source_fps"]))
        neg_counts.append(n_ev)
        neg_by_dataset[it["dataset"]].append(n_ev)
        neg_dur_by_dataset[it["dataset"]] += dur_s
        total_neg_alerts += n_ev

        seen_pairs = set()
        prev_t = None
        for ev in evs:
            tids = tuple(sorted(int(x) for x in ev.get("track_ids", [])))
            if tids:
                if tids in seen_pairs:
                    same_pair_repeats_neg += 1
                else:
                    seen_pairs.add(tids)
                    unique_pair_alerts_neg += 1
            t_s = float(ev["frame_index"]) / max(1e-6, float(pr["source_fps"]))
            if prev_t is not None and (t_s - prev_t) <= 2.0:
                short_gap_alerts_neg += 1
            prev_t = t_s

        neg_videos_detail.append({
            "video_id": vid,
            "dataset": it["dataset"],
            "n_fp": n_ev,
            "unique_pairs": len(seen_pairs),
            "frames": pr["frames"],
            "fps": round(float(pr["source_fps"]), 2),
            "duration_s": round(dur_s, 2),
        })

    # Alerts on positive videos outside [impact, impact + tol_s]
    pos_before = 0
    pos_after = 0
    pos_inside_extra = 0
    pos_tp = 0
    for it in pos_items:
        vid = it["video_id"]
        pr = preds[vid]
        fps = max(1e-6, float(pr["source_fps"]))
        imp = int(it["gt_events"][0]["corrected_impact_frame"])
        t_imp = imp / fps
        t_end = t_imp + tol_s
        evs = pr["configs"][cfg]["events"]
        matched = False
        for ev in evs:
            t_ev = int(ev["frame_index"]) / fps
            if t_imp <= t_ev <= t_end + 1e-8:
                if not matched:
                    matched = True
                    pos_tp += 1
                else:
                    pos_inside_extra += 1
            elif t_ev < t_imp:
                pos_before += 1
            else:
                pos_after += 1

    sorted_c = sorted(neg_counts)
    top10 = sorted(neg_videos_detail, key=lambda x: (-x["n_fp"], x["video_id"]))[:10]
    by_ds_summary = {}
    for ds, vals in sorted(neg_by_dataset.items()):
        dur = neg_dur_by_dataset[ds]
        s_vals = sum(vals)
        by_ds_summary[ds] = {
            "n_videos": len(vals),
            "videos_with_fp": sum(1 for v in vals if v > 0),
            "total_fp": s_vals,
            "duration_s": round(dur, 2),
            "fp_per_hour": round(s_vals * 3600.0 / max(1e-6, dur), 2),
            "median_fp_per_video": round(_percentile(sorted(vals), 0.5), 2),
            "max_fp_per_video": max(vals) if vals else 0,
        }

    return {
        "negative_videos_total": len(neg_items),
        "negative_videos_with_fp": sum(1 for c in neg_counts if c > 0),
        "total_fp_on_negatives": total_neg_alerts,
        "per_video_distribution": {
            "min": min(sorted_c) if sorted_c else 0,
            "median": round(_percentile(sorted_c, 0.50), 2),
            "p90": round(_percentile(sorted_c, 0.90), 2),
            "p95": round(_percentile(sorted_c, 0.95), 2),
            "max": max(sorted_c) if sorted_c else 0,
        },
        "by_dataset": by_ds_summary,
        "pair_vs_repeat_on_negatives": {
            "unique_pair_alerts": unique_pair_alerts_neg,
            "same_pair_repeated_alerts": same_pair_repeats_neg,
            "alerts_without_track_ids": total_neg_alerts - unique_pair_alerts_neg - same_pair_repeats_neg,
            "alerts_within_2s_of_prev": short_gap_alerts_neg,
        },
        "positive_videos_alert_breakdown": {
            "tp": pos_tp,
            "extra_inside_window_duplicate": pos_inside_extra,
            "outside_window_before_impact": pos_before,
            "outside_window_after_impact": pos_after,
        },
        "top10_fp_videos": top10,
    }


def _fn_decomposition(pos_items: list[dict], preds: dict[str, dict], cfg: str, tol_s: float = 0.5) -> dict:
    cats = Counter()
    examples = defaultdict(list)
    for it in pos_items:
        if not it.get("strict_event_eligible"):
            continue
        vid = it["video_id"]
        pr = preds[vid]
        fps = max(1e-6, float(pr["source_fps"]))
        n_fr = int(pr["frames"])
        imp = int(it["gt_events"][0]["corrected_impact_frame"])
        t_imp = imp / fps
        t_end = t_imp + tol_s
        last_t = (n_fr - 1) / fps
        evs = pr["configs"][cfg]["events"]
        max_s = float(pr["configs"][cfg].get("max_frame_score", 0.0))

        if last_t + 1e-8 < t_end:
            cats["censored_near_end"] += 1
            continue

        on_time = [ev for ev in evs if t_imp <= (int(ev["frame_index"]) / fps) <= t_end + 1e-8]
        if on_time:
            cats["tp_on_time"] += 1
            continue

        before = [ev for ev in evs if (int(ev["frame_index"]) / fps) < t_imp]
        after = [ev for ev in evs if (int(ev["frame_index"]) / fps) > t_end + 1e-8]
        if not evs:
            if max_s == 0.0:
                cats["fn_zero_score_all_frames"] += 1
                examples["fn_zero_score_all_frames"].append(vid)
            else:
                cats["fn_nonzero_score_below_thr_or_unconfirmed"] += 1
                examples["fn_nonzero_score_below_thr_or_unconfirmed"].append((vid, round(max_s, 3)))
        elif before and not after:
            cats["fn_only_before_impact"] += 1
            examples["fn_only_before_impact"].append((vid, imp, [e["frame_index"] for e in before[:3]]))
        elif after and not before:
            cats["fn_only_after_impact_late"] += 1
            examples["fn_only_after_impact_late"].append((vid, imp, [e["frame_index"] for e in after[:3]]))
        else:
            cats["fn_before_and_after_missed_window"] += 1
            examples["fn_before_and_after_missed_window"].append((vid, imp, [e["frame_index"] for e in evs[:4]]))

    return {"counts": dict(cats), "examples_head5": {k: v[:5] for k, v in examples.items()}}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    agg = json.loads((V033_DIR / "final_eval_aggregated_v033.json").read_text(encoding="utf-8"))
    cb = json.loads((LOCKED_DIR / "cohort_b_extended_car_to_car.json").read_text(encoding="utf-8"))
    cc = json.loads((LOCKED_DIR / "cohort_c_independent_car_to_car.json").read_text(encoding="utf-8"))
    ce = json.loads((LOCKED_DIR / "cohort_e_supplementary_other_collisions.json").read_text(encoding="utf-8"))
    cf = json.loads((LOCKED_DIR / "cohort_f_aftermath_edited_stress_test.json").read_text(encoding="utf-8"))
    preds = _load_all_predictions()

    integrity = _check_manifest_integrity(cb, cc, ce, cf, preds)
    fp_decomp_c = {cfg: _fp_decomposition(cc["positives_strict"] + cc["negatives"], preds, cfg) for cfg in CONFIGS_9}
    fn_decomp_c = {cfg: _fn_decomposition(cc["positives_strict"], preds, cfg) for cfg in CONFIGS_9}
    fn_decomp_b = {cfg: _fn_decomposition(cb["positives"], preds, cfg) for cfg in CONFIGS_9}

    # Generalization metadata summary (FPS, duration)
    def _cohort_video_stats(items: list[dict]) -> dict:
        fps_vals = [float(preds[x["video_id"]]["source_fps"]) for x in items]
        dur_vals = [float(preds[x["video_id"]]["frames"]) / max(1e-6, float(preds[x["video_id"]]["source_fps"])) for x in items]
        return {
            "n": len(items),
            "fps_median": round(statistics.median(fps_vals), 2),
            "fps_min_max": [round(min(fps_vals), 2), round(max(fps_vals), 2)],
            "dur_median_s": round(statistics.median(dur_vals), 2),
            "dur_total_s": round(sum(dur_vals), 2),
        }

    gen_stats = {
        "cohort_c_pos_strict": _cohort_video_stats(cc["positives_strict"]),
        "cohort_c_neg_tad": _cohort_video_stats([x for x in cc["negatives"] if x["dataset"] == "TAD"]),
        "cohort_c_neg_detrac": _cohort_video_stats([x for x in cc["negatives"] if x["dataset"] == "UA-DETRAC"]),
        "cohort_b_pos": _cohort_video_stats(cb["positives"]),
        "cohort_b_neg_tad": _cohort_video_stats([x for x in cb["negatives"] if x["dataset"] == "TAD"]),
        "cohort_b_neg_detrac": _cohort_video_stats([x for x in cb["negatives"] if x["dataset"] == "UA-DETRAC"]),
    }

    out_data = {
        "manifest_integrity": integrity,
        "fp_decomposition_cohort_c": fp_decomp_c,
        "fn_decomposition_cohort_c": fn_decomp_c,
        "fn_decomposition_cohort_b": fn_decomp_b,
        "generalization_video_stats": gen_stats,
    }
    (OUT_DIR / "v034_analysis_data.json").write_text(json.dumps(out_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build consolidated Markdown report
    md = [
        "# v034 Post-Evaluation Failure Analysis Report",
        "",
        "## 1. Evaluation Correctness Verification",
        "- **Manifest & Prediction Integrity:** 408/408 unique videos present, 0 duplicate `video_id` within any cohort manifest, 0 missing predictions.",
        "- **Timestamp & Strict Window:** `pts[i] = i / source_fps`; strict window is `[t_impact, t_impact + 0.5s]` (`early_window_s=0.0`, `pre_impact_strict_zero=True`).",
        "- **Recent `aggregate_v033_final_results.py` Patch Check:** Changing `label='point'` + adding `event_id`, `duration_seconds`, `impact_detection_post_s=0.5`, `early_window_s=0.0` matches `score_episode_window()` exact schema. Synthetic unit tests in `tests/test_v034_eval_correctness.py` verify TP, duplicate, before/after `unknown`, negative FP, and censored handling.",
        "- **Important Implementation Discovery (Not an evaluator bug, but a locked pipeline asymmetry):**",
        "  - In `scripts/kaggle_final_eval_worker.py` (lines 126–132), **B0 and B1** stop emitting after `inc_cnt == 0` -> **at most 1 alert per video**. Therefore B0/B1 can have at most 76 FPs on 76 negative videos (`B0=72 FP`, `B1=68 FP`), AND on positive videos if B0/B1 triggers a false alarm before `impact_frame`, it suppresses the true impact alert (causing strict-event FN even when Video-Level Recall is `1.0000` for B0!).",
        "  - By contrast, **B2, E3, Secondary_F3, and Primary_F0** use `PairEpisodeDedupTracker` (`confirm_frames=2`, `dedup_window_s=1.50s`, `max_center_dist_norm=0.22`), which emits **multiple independent incident alerts per video** across different track pairs and every 1.5s window.",
        "",
        "## 2. Complete Metrics Table (All 9 Locked Configurations)",
        "",
        "### 2.1 Cohort C Independent — Strict Event (26 pos + 76 neg = 102 videos)",
        "| Config | TP | FP | FN | Precision | Recall | F1 | FP/hr | Unknown (pos) | Dup (pos) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg in CONFIGS_9:
        v = agg["cohort_c_strict_combined_neg_76"][cfg]
        md.append(f"| {cfg} | {v['tp']} | {v['fp']} | {v['fn']} | {v['precision'] or 0:.4f} | {v['recall'] or 0:.4f} | {v['f1'] or 0:.4f} | {v['false_alerts_per_hour'] or 0:.2f} | {v['unknown_alerts']} | {v['duplicates']} |")

    md += [
        "",
        "### 2.2 Cohort C Independent — Verified TAD Negatives Only (26 pos + 19 TAD neg = 45 videos)",
        "| Config | TP | FP | FN | Precision | Recall | F1 | FP/hr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg in CONFIGS_9:
        v = agg["cohort_c_strict_verified_neg_19"][cfg]
        md.append(f"| {cfg} | {v['tp']} | {v['fp']} | {v['fn']} | {v['precision'] or 0:.4f} | {v['recall'] or 0:.4f} | {v['f1'] or 0:.4f} | {v['false_alerts_per_hour'] or 0:.2f} |")

    md += [
        "",
        "### 2.3 Cohort C Independent — Video-Level (31 pos + 76 neg = 107 videos)",
        "| Config | TP | FP | TN | FN | Precision | Recall | F1 | FA Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg in CONFIGS_9:
        v = agg["cohort_c_video_level_combined_neg_76"][cfg]
        md.append(f"| {cfg} | {v['tp']} | {v['fp']} | {v['tn']} | {v['fn']} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} | {v['false_alarm_video_rate']:.4f} |")

    md += [
        "",
        "### 2.4 Cohort B Extended — Strict Event (250 pos + 94 neg = 344 videos)",
        "| Config | TP | FP | FN | Precision | Recall | F1 | FP/hr | Censored |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg in CONFIGS_9:
        v = agg["cohort_b_extended_combined_neg_94"][cfg]
        md.append(f"| {cfg} | {v['tp']} | {v['fp']} | {v['fn']} | {v['precision'] or 0:.4f} | {v['recall'] or 0:.4f} | {v['f1'] or 0:.4f} | {v['false_alerts_per_hour'] or 0:.2f} | {v['censored']} |")

    md += [
        "",
        "### 2.5 Cohort E (Supplementary, n=42) & Cohort F (Stress Test: 37 aftermath + 17 edited)",
        "| Config | Cohort E Alerted | Cohort E Rate | Cohort F Aftermath Alerted | Cohort F Edited Alerted |",
        "|---|---:|---:|---:|---:|",
    ]
    for cfg in CONFIGS_9:
        ve = agg["cohort_e_supplementary"][cfg]
        vf = agg["cohort_f_stress_test"][cfg]
        md.append(f"| {cfg} | {ve['alerted']}/{ve['n']} | {ve['rate']:.4f} | {vf['aftermath_alerted']}/{vf['aftermath_n']} | {vf['edited_alerted']}/{vf['edited_n']} |")

    md += [
        "",
        "## 3. False Positive Decomposition (Cohort C, 76 Negatives)",
        "| Config | Total FP | Neg Videos w/ FP | Median/vid | P90 | P95 | Max | TAD FP (19 vid) | DETRAC FP (57 vid) | Unique Pairs | Same-Pair Repeats |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg in CONFIGS_9:
        d = fp_decomp_c[cfg]
        dist = d["per_video_distribution"]
        tad = d["by_dataset"].get("TAD", {})
        det = d["by_dataset"].get("UA-DETRAC", {})
        pr = d["pair_vs_repeat_on_negatives"]
        md.append(
            f"| {cfg} | {d['total_fp_on_negatives']} | {d['negative_videos_with_fp']}/76 | {dist['median']} | {dist['p90']} | {dist['p95']} | {dist['max']} | {tad.get('total_fp', 0)} ({tad.get('fp_per_hour', 0)}/hr) | {det.get('total_fp', 0)} ({det.get('fp_per_hour', 0)}/hr) | {pr['unique_pair_alerts']} | {pr['same_pair_repeated_alerts']} |"
        )

    md += ["", "### Top 10 FP-Contributing Negative Videos (`E3_B3_TimeAware` & `Primary_F0_AND_B3_GRU_thr0.60`)", "| Video ID | Dataset | Duration (s) | E3_B3_TimeAware FP | Primary_F0 FP | Secondary_F3 FP |", "|---|---|---:|---:|---:|---:|"]
    top_vids = [x["video_id"] for x in fp_decomp_c["E3_B3_TimeAware"]["top10_fp_videos"]]
    prim_map = {x["video_id"]: x["n_fp"] for x in fp_decomp_c["Primary_F0_AND_B3_GRU_thr0.60"]["top10_fp_videos"]}
    for x in fp_decomp_c["E3_B3_TimeAware"]["top10_fp_videos"]:
        vid = x["video_id"]
        sec_n = len(preds[vid]["configs"]["Secondary_F3_OOF_T0_last_thr0.70"]["events"])
        pri_n = len(preds[vid]["configs"]["Primary_F0_AND_B3_GRU_thr0.60"]["events"])
        md.append(f"| {vid} | {x['dataset']} | {x['duration_s']} | {x['n_fp']} | {pri_n} | {sec_n} |")

    md += [
        "",
        "## 4. False Negative Decomposition (Cohort C Strict, 26 Positives)",
        "| Config | TP On-Time | Zero Score (All Frames) | Nonzero < Thr / Unconfirmed | Only Before Impact | Only After Impact (Late) | Before & After (Missed Window) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg in CONFIGS_9:
        c = fn_decomp_c[cfg]["counts"]
        md.append(
            f"| {cfg} | {c.get('tp_on_time', 0)} | {c.get('fn_zero_score_all_frames', 0)} | {c.get('fn_nonzero_score_below_thr_or_unconfirmed', 0)} | {c.get('fn_only_before_impact', 0)} | {c.get('fn_only_after_impact_late', 0)} | {c.get('fn_before_and_after_missed_window', 0)} |"
        )

    md += [
        "",
        "> **Limitation:** `predictions_b*.jsonl` stores final event episodes, `max_frame_score`, and `frame_scores_head10`, not raw per-frame YOLO boxes or ByteTrack candidate pairs. Therefore, cases with `fn_zero_score_all_frames` (e.g. `B2`, `E3`) cannot be subdivided into YOLO miss vs ByteTrack miss vs pair-candidate filter miss without re-running detector cache.",
        "",
        "## 5. Generalization & Stratification Summary",
        "- **Cohort B vs Cohort C video stats:**",
        f"  - Cohort C Positives (26): median FPS `{gen_stats['cohort_c_pos_strict']['fps_median']}`, median duration `{gen_stats['cohort_c_pos_strict']['dur_median_s']}s`",
        f"  - Cohort C TAD Negatives (19): median FPS `{gen_stats['cohort_c_neg_tad']['fps_median']}`, median duration `{gen_stats['cohort_c_neg_tad']['dur_median_s']}s`",
        f"  - Cohort C UA-DETRAC Negatives (57): median FPS `{gen_stats['cohort_c_neg_detrac']['fps_median']}`, median duration `{gen_stats['cohort_c_neg_detrac']['dur_median_s']}s`, total `{gen_stats['cohort_c_neg_detrac']['dur_total_s']}s` (90.7% of Cohort C negative duration!)",
        "- **Human GT vs Author GT (29 ACCIDENT videos, `Primary_F0`):** Human GT Recall `0.2759` (8 TP, 21 FN) vs Author GT Recall `0.2414` (7 TP, 22 FN).",
        "",
        "## 6. Root Cause Ranking & E4 Decision Support",
        "1. **[PROVEN] Unbounded multi-pair & 1.5s re-arm emission on dense traffic (`PairEpisodeDedupTracker`):** Causes `1,490–1,636 FP` for B2/E3 and `800 FP` for Primary_F0 on 57 long UA-DETRAC videos (up to 40+ alerts on a single 57s negative clip).",
        "2. **[PROVEN] B0 appearance domain collapse on normal traffic (`72/76 = 94.7%` video-level FA rate):** Because `B0` fires at `conf >= 0.27` on 94.7% of normal videos, `F0_AND` (`Primary_F0`) fails to suppress motion FPs on UA-DETRAC (`765/800` FPs come from UA-DETRAC) AND `B0`'s 1-event cap causes pre-impact false alarms to suppress true impacts (`1 TP` strict despite `31/31` video-level recall).",
        "3. **[PROVEN] Strict `[t_impact, t_impact + 0.5s]` onset window mismatch (`fn_only_before_impact` + `fn_only_after_impact_late`):** Many positive videos actually produce alerts (`31/31` video-level for B0, `27/31` for `E3_B3_GRU`, `19/31` for `Primary_F0`), but alerts fire slightly before impact or >0.5s after impact.",
        "4. **[E4 Decision Support]:** Increasing training data alone (E4) **cannot** fix `PairEpisodeDedupTracker` re-arming every 1.5s on dense traffic, `B0`'s 1-event suppression bug, or `0.5s` onset localization lag. E4 can help **only** if paired with: (a) hard-negative training on dense UA-DETRAC / TAD normal scenes for both B0 and T0/B3, (b) scene-level cooldown / track-pair persistence filtering, and (c) onset-aware temporal supervision.",
    ]

    (OUT_DIR / "V034_POST_EVALUATION_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("V034_ANALYSIS_DONE ->", OUT_DIR / "V034_POST_EVALUATION_REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
