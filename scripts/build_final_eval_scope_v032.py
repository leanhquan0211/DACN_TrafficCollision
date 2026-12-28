"""Build v032 Final Evaluation Scope Lock (Car-to-Car CCTV Collision Detection, Cohorts A-F)."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs/data_audits/v032_final_eval_scope_lock"
V028_DIR = ROOT / "outputs/data_audits/v028_global_inventory_and_cohorts"
V031_DIR = ROOT / "outputs/data_audits/v031_collision_eligibility_correction"
TAR_DIR = ROOT / ".tmp/tar_hf"

# Explicit TAR-verified classification for the 16 skipped items in corrected_v2
SKIPPED_V2_CATEGORIES = {
    "video123": ("edited_or_replayed_footage", "car_to_motorcycle_collision", "3 separate clips; strikes motorcycle"),
    "video132": ("single_vehicle_accident", "single_vehicle_accident", "Black SUV loses control on wet street"),
    "video48": ("edited_or_replayed_footage", "edited_or_replayed_footage", "T-bone replayed 4 additional times from different angles"),
    "video104": ("vehicle_to_static_object_collision", "vehicle_to_static_object_collision", "White truck strikes concrete median"),
    "video138": ("car_to_car_collision", "car_to_car_collision", "White sedan rear-ends parked gray sedan"),
    "video43": ("car_to_car_collision", "car_to_car_collision", "T-bone collision between white mini truck and blue mini truck"),
    "video116": ("edited_or_replayed_footage", "car_to_motorcycle_collision", "Two nearly identical sequential collisions involving motorcycles"),
    "video5": ("car_to_motorcycle_collision", "car_to_motorcycle_collision", "Motorcycle crosses into oncoming hatchback"),
    "video51": ("car_to_car_collision", "car_to_car_collision", "White heavy truck rear-ends gray truck"),
    "video11": ("car_to_car_collision", "car_to_car_collision", "Red-and-white truck rear-ends white hatchback"),
    "video160": ("edited_or_replayed_footage", "car_to_motorcycle_collision", "Red car vs motorcycle shown from two different camera angles"),
    "video146": ("car_to_motorcycle_collision", "car_to_motorcycle_collision", "Gray hatchback T-bones oncoming motorcycle"),
    "video39": ("car_to_car_collision", "car_to_car_collision", "Red truck rear-ends stalled black sedan then white sedan"),
    "video137": ("vehicle_to_static_object_collision", "vehicle_to_static_object_collision", "White van collides with stationary white object"),
}


def _sha256(p: Path) -> str | None:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rev_raw = json.loads((ROOT / "data/reviews/blind_gt_review_v1.json").read_text(encoding="utf-8"))["decisions"]
    prev_v031 = json.loads((ROOT / "data/reviews/blind_gt_review_v1.backup_20261126_phase1.json").read_text(encoding="utf-8"))["decisions"]
    q2 = json.loads((V031_DIR / "blind_gt_corrected_queue_v2.json").read_text(encoding="utf-8"))["items"]
    v031_c = json.loads((V031_DIR / "cohort_c_independent_corrected.json").read_text(encoding="utf-8"))
    v031_b = json.loads((V031_DIR / "cohort_b_extended_corrected.json").read_text(encoding="utf-8"))
    reg = json.loads((V028_DIR / "global_source_exposure_registry.json").read_text(encoding="utf-8"))["entries"]
    with (ROOT / "data_raw/accident/public_selected/metadata-real.csv").open(encoding="utf-8") as f:
        acc_csv = {Path(r["path"]).stem: r for r in csv.DictReader(f)}

    vs_raw = json.loads((TAR_DIR / "video_summarization.json").read_text(encoding="utf-8"))
    vs_items = vs_raw["items"] if isinstance(vs_raw, dict) and "items" in vs_raw else vs_raw
    vs = {x["video_id"]: x["answer"] for x in vs_items}

    # Check any remaining skipped items in q2 not yet in SKIPPED_V2_CATEGORIES
    for it in q2:
        sid = it["source_id"]
        if sid not in rev_raw and sid not in SKIPPED_V2_CATEGORIES:
            zm = "TAD-benchmark/" + it["mp4_rel_path"].split("TAD-benchmark/", 1)[1]
            summ = vs.get(zm, "")
            low = summ.lower()
            if "motorcycle" in low or "motorbike" in low:
                cat = "car_to_motorcycle_collision" if ("car" in low or "sedan" in low or "truck" in low or "hatchback" in low) else "motorcycle_only_collision"
            elif "single-vehicle" in low or "loses control" in low:
                cat = "single_vehicle_accident"
            else:
                cat = "uncertain_or_out_of_scope"
            SKIPPED_V2_CATEGORIES[sid] = (cat, cat, summ[:160])

    # 1. Final Human Review Reconciliation
    added_v2 = [sid for sid in rev_raw if sid not in prev_v031]
    tad_confirmed = [sid for sid in added_v2 if rev_raw[sid].get("review_status") == "confirmed_collision"]
    tad_aftermath = [sid for sid in added_v2 if rev_raw[sid].get("review_status") == "aftermath_only"]
    rec_summary = {
        "total_reviewed_in_storage": len(rev_raw),
        "confirmed_collision_total": sum(1 for d in rev_raw.values() if d.get("review_status") == "confirmed_collision"),
        "confirmed_events_total": sum(len(d.get("events", [])) for d in rev_raw.values()),
        "accident_human_verified_preserved": sum(1 for sid, d in rev_raw.items() if not sid.startswith("videox_") and not sid.startswith("video") and d.get("review_status") == "confirmed_collision"),
        "tad_newly_confirmed_car_to_car": tad_confirmed,
        "tad_newly_marked_aftermath_only": tad_aftermath,
        "tad_prior_no_collision_reconciled_v031": {
            "valid_normal": ["videox_test_F1"],
            "reconciled_aftermath_only": ["videox_test_T6", "videox_test_T11", "videox_test_T5", "videox_test_T13"],
            "needs_semantic_review": ["videox_test_T8"],
        },
        "corrected_v2_skipped_unreviewed_count": sum(1 for it in q2 if it["source_id"] not in rev_raw),
        "corrected_v2_skipped_note": "User skipped unsuitable videos (motorcycle/single/edited/static); NOT defaulted to no_collision or uncertain.",
    }
    (OUT_DIR / "final_human_review_reconciliation.json").write_text(json.dumps(rec_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Vehicle class convention lock
    veh_conv = {
        "primary_scope": "Car-to-car collision detection in CCTV traffic surveillance videos",
        "four_wheel_motor_vehicles_included": ["car", "passenger car", "sedan", "hatchback", "suv", "van", "minivan", "pickup", "truck", "semi", "trailer truck", "lorry", "bus", "coach", "taxi"],
        "excluded_from_primary_positive": ["car_to_motorcycle_collision", "motorcycle_only_collision", "single_vehicle_accident", "vehicle_to_static_object_collision", "aftermath_only", "edited_or_replayed_footage"],
        "note": "Applied consistently to evaluation GT filtering across ACCIDENT and TAD before inference; locked model detector classes/weights/thresholds unchanged.",
    }
    (OUT_DIR / "vehicle_class_convention.json").write_text(json.dumps(veh_conv, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Build Cohort C & B & D & E & F
    def make_entry(e: dict) -> dict:
        vid = e["unique_source_id"]
        reg_info = reg.get(vid, {})
        sroot = reg_info.get("source_root", e.get("source_root") or vid)
        hr = rev_raw.get(vid, {})
        hr_status = hr.get("review_status")
        is_acc = e["original_dataset"] == "ACCIDENT"
        rel_path = e.get("rel_path")
        zm = e.get("zip_member")
        mp4_rel = f"data_raw/accident/public_selected/{rel_path}" if rel_path else f"data_raw/tad/public_selected/{zm}"
        on_disk = (ROOT / mp4_rel).is_file()

        if is_acc:
            row = acc_csv.get(vid, {})
            ctype = row.get("type", "")
            scope_cls = "car_to_car_collision" if ctype in ("t-bone", "rear-end", "head-on", "sideswipe") else "uncertain_or_out_of_scope"
            gt_src = "human_blind_gt" if hr_status == "confirmed_collision" else "author_gt"
            gt_events = hr.get("events", []) if hr_status == "confirmed_collision" else ([{
                "corrected_impact_frame": int(float(row["accident_frame"])),
                "corrected_timestamp_s": round(float(row["accident_time"]), 4),
            }] if row.get("accident_frame") else [])
            early_edge = bool(row.get("accident_frame") and float(row["accident_frame"]) < 5)
            strict_ok = scope_cls == "car_to_car_collision" and len(gt_events) > 0 and on_disk
            vid_ok = scope_cls == "car_to_car_collision" and on_disk
            track_dest = "primary_car_to_car"
        else:
            early_edge = False
            if hr_status == "confirmed_collision":
                scope_cls = "car_to_car_collision"
                gt_src = "human_blind_gt"
                gt_events = hr.get("events", [])
                strict_ok = on_disk and len(gt_events) > 0
                vid_ok = on_disk
                track_dest = "primary_car_to_car"
            elif hr_status == "aftermath_only" or e.get("video_content_category") == "AFTERMATH_ONLY":
                scope_cls = "aftermath_only"
                gt_src = "human_or_tar"
                gt_events = []
                strict_ok = False
                vid_ok = False
                track_dest = "F_aftermath_edited_stress"
            elif vid in SKIPPED_V2_CATEGORIES:
                primary_cat, sub_cat, _ = SKIPPED_V2_CATEGORIES[vid]
                scope_cls = primary_cat
                gt_src = "tar_supplementary"
                gt_events = []
                strict_ok = False
                vid_ok = (scope_cls == "car_to_car_collision") and on_disk
                track_dest = "primary_car_to_car_video_level_only" if scope_cls == "car_to_car_collision" else ("F_aftermath_edited_stress" if scope_cls == "edited_or_replayed_footage" else "E_supplementary_other_collisions")
            elif e.get("video_content_category") == "NORMAL_TRAFFIC":
                scope_cls = "normal_traffic"
                gt_src = "tar_and_folder_normal"
                gt_events = []
                strict_ok = False
                vid_ok = on_disk
                track_dest = "D_normal_false_alarm"
            elif e.get("video_content_category") == "COLLISION_OBSERVED_TIMING_UNCERTAIN":
                scope_cls = "uncertain_or_out_of_scope"
                gt_src = "tar_timing_uncertain"
                gt_events = []
                strict_ok = False
                vid_ok = False
                track_dest = "E_supplementary_other_collisions"
            else:
                scope_cls = "uncertain_or_out_of_scope"
                gt_src = "none"
                gt_events = []
                strict_ok = False
                vid_ok = False
                track_dest = "excluded_out_of_scope"

        return {
            "video_id": vid,
            "dataset": e["original_dataset"],
            "source_root": sroot,
            "exposure_stratum": e.get("exposure_stratum"),
            "scope_class": scope_cls,
            "gt_source": gt_src,
            "gt_events": gt_events,
            "strict_event_eligible": strict_ok,
            "video_level_eligible": vid_ok,
            "early_onset_lt5f": early_edge,
            "track_destination": track_dest,
            "on_disk": on_disk,
            "mp4_rel_path": mp4_rel,
        }

    c_all = [make_entry(e) for e in v031_c["all_entries"]]
    b_all = [make_entry(e) for e in v031_b["all_entries"]]

    c_pos_strict = [x for x in c_all if x["strict_event_eligible"]]
    c_pos_vid = [x for x in c_all if x["track_destination"] in ("primary_car_to_car", "primary_car_to_car_video_level_only") and x["video_level_eligible"]]
    c_neg_disk = [x for x in c_all if x["track_destination"] == "D_normal_false_alarm" and x["on_disk"]]
    c_neg_missing = [x for x in c_all if x["track_destination"] == "D_normal_false_alarm" and not x["on_disk"]]

    b_pos_strict = [x for x in b_all if x["strict_event_eligible"]]
    b_neg_disk = [x for x in b_all if x["track_destination"] == "D_normal_false_alarm" and x["on_disk"]]

    supp_e = [x for x in c_all if x["track_destination"] == "E_supplementary_other_collisions" and x["on_disk"]]
    supp_f = [x for x in c_all if x["track_destination"] == "F_aftermath_edited_stress" and x["on_disk"]]

    def cohort_stats(pos: list[dict], neg: list[dict]) -> dict:
        return {
            "positives": len(pos),
            "positive_source_roots": len({x["source_root"] for x in pos}),
            "positive_events": sum(len(x["gt_events"]) for x in pos),
            "negatives_on_disk": len(neg),
            "exposure_breakdown_pos": dict(Counter(x["exposure_stratum"] for x in pos)),
        }

    # Checkpoint hashes
    cfg = json.loads((ROOT / "configs/final_fusion_system_v1.json").read_text(encoding="utf-8"))
    ckpt_paths = [
        "yolov8n.pt",
        cfg["b0_checkpoint"],
        "outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_best.pt",
        "outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_agg_best.pt",
        "outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/b3_gru_best.pt",
        "outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/b3_gru_time_aware_best.pt",
    ]
    ckpt_hashes = {p: _sha256(ROOT / p) for p in ckpt_paths}

    cohort_b_out = {
        "schema_version": "final-eval-manifest-v2",
        "cohort": "Cohort_B_Extended_CarToCar",
        "stats": cohort_stats(b_pos_strict, b_neg_disk),
        "positives": b_pos_strict,
        "negatives": b_neg_disk,
    }
    cohort_c_out = {
        "schema_version": "final-eval-manifest-v2",
        "cohort": "Cohort_C_Independent_CarToCar",
        "strict_event_stats": cohort_stats(c_pos_strict, c_neg_disk),
        "video_level_stats": cohort_stats(c_pos_vid, c_neg_disk),
        "positives_strict": c_pos_strict,
        "positives_video_level": c_pos_vid,
        "negatives": c_neg_disk,
        "negatives_not_yet_downloaded_count": len(c_neg_missing),
        "positives": c_pos_strict,  # default for strict event eval worker
    }
    cohort_d_out = {
        "schema_version": "final-eval-manifest-v2",
        "cohort": "Cohort_D_Normal_FalseAlarm",
        "on_disk_count": len(c_neg_disk),
        "not_yet_downloaded_count": len(c_neg_missing),
        "negatives": c_neg_disk,
        "missing_negatives": c_neg_missing,
    }
    cohort_e_out = {
        "schema_version": "final-eval-manifest-v2",
        "cohort": "Cohort_E_Supplementary_OtherCollisions",
        "count": len(supp_e),
        "scope_breakdown": dict(Counter(x["scope_class"] for x in supp_e)),
        "items": supp_e,
    }
    cohort_f_out = {
        "schema_version": "final-eval-manifest-v2",
        "cohort": "Cohort_F_Aftermath_Edited_StressTest",
        "count": len(supp_f),
        "scope_breakdown": dict(Counter(x["scope_class"] for x in supp_f)),
        "items": supp_f,
    }

    (OUT_DIR / "cohort_b_extended_car_to_car.json").write_text(json.dumps(cohort_b_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "cohort_c_independent_car_to_car.json").write_text(json.dumps(cohort_c_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "cohort_d_normal_false_alarm.json").write_text(json.dumps(cohort_d_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "cohort_e_supplementary_other_collisions.json").write_text(json.dumps(cohort_e_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "cohort_f_aftermath_edited_stress_test.json").write_text(json.dumps(cohort_f_out, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "locked_checkpoint_hashes.json").write_text(json.dumps(ckpt_hashes, indent=2), encoding="utf-8")

    print("HUMAN_REVIEW:", json.dumps(rec_summary, ensure_ascii=False))
    print("COHORT_B:", json.dumps(cohort_b_out["stats"]))
    print("COHORT_C_STRICT:", json.dumps(cohort_c_out["strict_event_stats"]))
    print("COHORT_C_VIDLEVEL:", json.dumps(cohort_c_out["video_level_stats"]))
    print("COHORT_D_ON_DISK:", len(c_neg_disk), "MISSING:", len(c_neg_missing))
    print("COHORT_E:", cohort_e_out["count"], cohort_e_out["scope_breakdown"])
    print("COHORT_F:", cohort_f_out["count"], cohort_f_out["scope_breakdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
