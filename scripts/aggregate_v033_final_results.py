"""Section 5-9: Comprehensive Final Evaluation Aggregator for v033 (All 9 Locked Configs, Stratifications, Author vs Human GT, Charts)."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.expanded_event_evaluator import aggregate, score_episode_window

V033_DIR = ROOT / "outputs/final_evaluation/v033_locked_final_results"
LOCKED_DIR = V033_DIR / "locked_manifests"

CONFIGS_9 = [
    "B0",
    "B1",
    "B2",
    "E3_T0_last",
    "E3_T0_agg",
    "E3_B3_GRU",
    "E3_B3_TimeAware",
    "Secondary_F3_OOF_T0_last_thr0.70",
    "Primary_F0_AND_B3_GRU_thr0.60",
]


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def eval_video_level(items: list[dict], preds: dict[str, dict], cfg: str) -> dict:
    tp = fp = fn = tn = 0
    fa_neg = 0
    n_neg = 0
    for it in items:
        vid = it["video_id"]
        pr = preds.get(vid)
        if not pr:
            continue
        has_alert = len(pr["configs"][cfg]["events"]) > 0
        is_pos = it["scope_class"] == "car_to_car_collision"
        if is_pos:
            if has_alert:
                tp += 1
            else:
                fn += 1
        else:
            n_neg += 1
            if has_alert:
                fp += 1
                fa_neg += 1
            else:
                tn += 1
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec) if (prec + rec) > 0 else 0.0
    acc = (tp + tn) / max(1, tp + fp + fn + tn)
    return {
        "n_videos": tp + fp + fn + tn,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "false_alarm_video_rate": round(fa_neg / max(1, n_neg), 4),
        "recall_ci95": wilson_ci(tp, tp + fn),
        "fa_rate_ci95": wilson_ci(fa_neg, n_neg),
    }


def eval_strict_event(items: list[dict], preds: dict[str, dict], cfg: str, policy: dict, *, use_author_gt: bool = False, author_csv: dict | None = None) -> dict:
    scored = []
    dup_alerts = 0
    total_dur_s = 0.0
    for it in items:
        vid = it["video_id"]
        pr = preds.get(vid)
        if not pr:
            continue
        is_pos = it["scope_class"] == "car_to_car_collision"
        if is_pos and not it.get("strict_event_eligible"):
            continue
        impact_frame = None
        if is_pos:
            if use_author_gt and author_csv and vid in author_csv:
                impact_frame = int(float(author_csv[vid]["accident_frame"]))
            elif it.get("gt_events"):
                impact_frame = int(it["gt_events"][0]["corrected_impact_frame"])
            if impact_frame is None:
                continue

        fps = max(1e-6, float(pr["source_fps"]))
        n_fr = int(pr["frames"])
        total_dur_s += n_fr / fps
        pts = [i / fps for i in range(n_fr)]
        flags = [False] * n_fr
        eps = []
        evs = pr["configs"][cfg]["events"]
        if is_pos and len(evs) > 1:
            dup_alerts += len(evs) - 1
        for ev in evs:
            fi = int(ev["frame_index"])
            if 0 <= fi < n_fr:
                flags[fi] = True
            eps.append({"frame_index": fi, "last_signal_frame": fi, "score": ev["confidence"], "track_ids": ev["track_ids"]})
        eval_policy = {
            "impact_detection_post_s": float(policy.get("post_impact_tolerance_s", 0.5)),
            "early_window_s": 0.0 if policy.get("pre_impact_strict_zero", True) else float(policy.get("early_window_s", 0.0)),
        }
        v_spec = {"id": vid, "label": "point" if is_pos else "negative", "onset": impact_frame, "event_id": f"{vid}_ev0"}
        scored.append({
            "id": vid,
            "label": v_spec["label"],
            "duration_seconds": n_fr / fps,
            "verified_fps": True,
            "methods": {"m": score_episode_window(v_spec, pts, flags, eps, eval_policy)},
        })

    agg = aggregate(scored, "m")
    agg["eligible_videos"] = len(scored)
    agg["total_duration_s"] = round(total_dur_s, 2)
    agg["duplicate_extra_alerts_on_pos"] = dup_alerts
    return agg


def main() -> int:
    preds = {}
    for p in sorted((V033_DIR / "kaggle_outputs").rglob("predictions_b*.jsonl")):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                preds[obj["video_id"]] = obj
    print(f"Loaded predictions for {len(preds)} unique videos.")

    proto = json.loads((ROOT / "configs/temporal_eval_protocol_v1.json").read_text(encoding="utf-8"))
    policy = proto.get("strict_event_matching", {"post_impact_tolerance_s": 0.5, "pre_impact_strict_zero": True})

    cb = json.loads((LOCKED_DIR / "cohort_b_extended_car_to_car.json").read_text(encoding="utf-8"))
    cc = json.loads((LOCKED_DIR / "cohort_c_independent_car_to_car.json").read_text(encoding="utf-8"))
    ce = json.loads((LOCKED_DIR / "cohort_e_supplementary_other_collisions.json").read_text(encoding="utf-8"))
    cf = json.loads((LOCKED_DIR / "cohort_f_aftermath_edited_stress_test.json").read_text(encoding="utf-8"))

    with (ROOT / "data_raw/accident/public_selected/metadata-real.csv").open(encoding="utf-8") as f:
        acc_csv = {Path(r["path"]).stem: r for r in csv.DictReader(f)}

    c_tad_neg = [x for x in cc["negatives"] if x["dataset"] == "TAD"]
    c_det_neg = [x for x in cc["negatives"] if x["dataset"] == "UA-DETRAC"]
    b_tad_neg = [x for x in cb["negatives"] if x["dataset"] == "TAD"]

    results = {
        "predicted_unique_videos": len(preds),
        "cohort_c_strict_verified_neg_19": {},
        "cohort_c_strict_combined_neg_76": {},
        "cohort_c_video_level_verified_neg_19": {},
        "cohort_c_video_level_combined_neg_76": {},
        "cohort_b_extended_tad_neg_37": {},
        "cohort_b_extended_combined_neg_94": {},
        "cohort_e_supplementary": {},
        "cohort_f_stress_test": {},
        "stratified_primary_and_secondary": {},
        "author_vs_human_gt_29_accident": {},
    }

    for cfg in CONFIGS_9:
        results["cohort_c_strict_verified_neg_19"][cfg] = eval_strict_event(cc["positives_strict"] + c_tad_neg, preds, cfg, policy)
        results["cohort_c_strict_combined_neg_76"][cfg] = eval_strict_event(cc["positives_strict"] + cc["negatives"], preds, cfg, policy)
        results["cohort_c_video_level_verified_neg_19"][cfg] = eval_video_level(cc["positives_video_level"] + c_tad_neg, preds, cfg)
        results["cohort_c_video_level_combined_neg_76"][cfg] = eval_video_level(cc["positives_video_level"] + cc["negatives"], preds, cfg)
        results["cohort_b_extended_tad_neg_37"][cfg] = eval_strict_event(cb["positives"] + b_tad_neg, preds, cfg, policy)
        results["cohort_b_extended_combined_neg_94"][cfg] = eval_strict_event(cb["positives"] + cb["negatives"], preds, cfg, policy)

        # Cohort E & F alert rates
        e_alerts = sum(1 for x in ce["items"] if x["video_id"] in preds and len(preds[x["video_id"]]["configs"][cfg]["events"]) > 0)
        f_after = [x for x in cf["items"] if x["scope_class"] == "aftermath_only"]
        f_edit = [x for x in cf["items"] if x["scope_class"] == "edited_or_replayed_footage"]
        results["cohort_e_supplementary"][cfg] = {"n": len(ce["items"]), "alerted": e_alerts, "rate": round(e_alerts / max(1, len(ce["items"])), 4)}
        results["cohort_f_stress_test"][cfg] = {
            "aftermath_n": len(f_after),
            "aftermath_alerted": sum(1 for x in f_after if x["video_id"] in preds and len(preds[x["video_id"]]["configs"][cfg]["events"]) > 0),
            "edited_n": len(f_edit),
            "edited_alerted": sum(1 for x in f_edit if x["video_id"] in preds and len(preds[x["video_id"]]["configs"][cfg]["events"]) > 0),
        }

    # Stratifications & Author vs Human GT for Primary & Secondary + Baselines
    hr_acc = [x for x in (cb["positives"] + cc["positives_strict"]) if x["dataset"] == "ACCIDENT" and x["gt_source"] == "human_blind_gt"]
    # Deduplicate hr_acc by video_id
    hr_acc = list({x["video_id"]: x for x in hr_acc}.values())
    for cfg in CONFIGS_9:
        results["author_vs_human_gt_29_accident"][cfg] = {
            "human_gt": eval_strict_event(hr_acc, preds, cfg, policy, use_author_gt=False),
            "author_gt": eval_strict_event(hr_acc, preds, cfg, policy, use_author_gt=True, author_csv=acc_csv),
        }

    for cfg in ("B0", "B1", "B2", "E3_B3_GRU", "E3_T0_last", "Secondary_F3_OOF_T0_last_thr0.70", "Primary_F0_AND_B3_GRU_thr0.60"):
        b_pos = cb["positives"]
        results["stratified_primary_and_secondary"][cfg] = {
            "c_accident_pos_20": eval_strict_event([x for x in cc["positives_strict"] if x["dataset"] == "ACCIDENT"], preds, cfg, policy),
            "c_tad_pos_6": eval_strict_event([x for x in cc["positives_strict"] if x["dataset"] == "TAD"], preds, cfg, policy),
            "c_tad_neg_19": eval_video_level(c_tad_neg, preds, cfg),
            "c_detrac_neg_57": eval_video_level(c_det_neg, preds, cfg),
            "b_b0_train_exposed_192": eval_strict_event([x for x in b_pos if x["exposure_stratum"] == "b0_train_exposed"], preds, cfg, policy),
            "b_b0_val_exposed_30": eval_strict_event([x for x in b_pos if x["exposure_stratum"] == "b0_val_exposed"], preds, cfg, policy),
            "b_b0_only_neg_18": eval_video_level([x for x in cb["negatives"] if x["exposure_stratum"] == "b0_only_no_motion"], preds, cfg),
            "b_cold_start_lt5f_2": eval_strict_event([x for x in b_pos if x.get("early_onset_lt5f")], preds, cfg, policy),
            "b_day_pos": eval_strict_event([x for x in b_pos if acc_csv.get(x["video_id"], {}).get("day_time") == "day"], preds, cfg, policy),
            "b_night_pos": eval_strict_event([x for x in b_pos if acc_csv.get(x["video_id"], {}).get("day_time") == "night"], preds, cfg, policy),
            "b_by_type": {
                ct: eval_strict_event([x for x in b_pos if acc_csv.get(x["video_id"], {}).get("type") == ct], preds, cfg, policy)
                for ct in ("t-bone", "rear-end", "sideswipe", "head-on")
            },
        }

    (V033_DIR / "final_eval_aggregated_v033.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export per-video CSV for Cohort C & B
    with (V033_DIR / "per_video_predictions_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "frames", "source_fps"] + [f"{c}_events" for c in CONFIGS_9])
        for vid in sorted(preds):
            pr = preds[vid]
            w.writerow([vid, pr["frames"], pr["source_fps"]] + [len(pr["configs"][c]["events"]) for c in CONFIGS_9])

    # Export consolidated Markdown report
    md_lines = [
        "# Final Evaluation Report v033 (408 Unique Videos, 9 Locked Configurations)",
        "",
        f"- **Predicted Unique Videos:** {results['predicted_unique_videos']} / 408",
        "",
        "## Cohort C Independent — Strict Event (26 pos + 76 neg)",
        "| Config | TP | FP | FN | Precision | Recall | F1 | FP/hr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg in CONFIGS_9:
        v = results["cohort_c_strict_combined_neg_76"][cfg]
        md_lines.append(
            f"| {cfg} | {v['tp']} | {v['fp']} | {v['fn']} | {v['precision'] or 0:.4f} | {v['recall'] or 0:.4f} | {v['f1'] or 0:.4f} | {v['false_alerts_per_hour'] or 0:.2f} |"
        )
    md_lines += [
        "",
        "## Cohort C Independent — Video-Level (31 pos + 76 neg)",
        "| Config | TP | FP | TN | FN | Precision | Recall | F1 | FA Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg in CONFIGS_9:
        v = results["cohort_c_video_level_combined_neg_76"][cfg]
        md_lines.append(
            f"| {cfg} | {v['tp']} | {v['fp']} | {v['tn']} | {v['fn']} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} | {v['false_alarm_video_rate']:.4f} |"
        )
    md_lines += [
        "",
        "## Cohort B Extended — Strict Event (250 pos + 94 neg)",
        "| Config | TP | FP | FN | Precision | Recall | F1 | FP/hr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg in CONFIGS_9:
        v = results["cohort_b_extended_combined_neg_94"][cfg]
        md_lines.append(
            f"| {cfg} | {v['tp']} | {v['fp']} | {v['fn']} | {v['precision'] or 0:.4f} | {v['recall'] or 0:.4f} | {v['f1'] or 0:.4f} | {v['false_alerts_per_hour'] or 0:.2f} |"
        )
    (V033_DIR / "FINAL_EVALUATION_REPORT_v033.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("AGGREGATION_COMPLETED ->", V033_DIR / "final_eval_aggregated_v033.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
