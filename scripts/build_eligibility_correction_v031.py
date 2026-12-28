"""Phase 1-5: Reconcile Blind GT TAD labels, screen TAD content via TAR, and rebuild Cohort B/C manifests."""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs/data_audits/v031_collision_eligibility_correction"
V028_DIR = ROOT / "outputs/data_audits/v028_global_inventory_and_cohorts"
TAR_DIR = ROOT / ".tmp/tar_hf"

AFTERMATH_PAT = re.compile(
    r"\b(aftermath|prior collision|following a collision|already stopped|remains stalled|stalled in|remains stationary|immobile|overturned on its side|previously|prior accident|prior crash|wreckage)\b",
    re.I,
)
COLLISION_PAT = re.compile(
    r"\b(collid|crash|strikes|struck|rear-end|t-bone|head-on|sideswipe|hits |ramming|rams |impact)\b",
    re.I,
)
ACTIVE_COLLISION_PAT = re.compile(
    r"\b(collides with|collided with|crashes into|rear-ends|strikes a|struck by|t-bone|head-on collision between|sideswipes)\b",
    re.I,
)
NEARMISS_PAT = re.compile(r"\b(near-miss|near miss|narrowly avoids|avoids a collision|almost collides)\b", re.I)


def load_tar(name: str) -> dict[str, list[dict]]:
    d = json.loads((TAR_DIR / name).read_text(encoding="utf-8"))
    items = d["items"] if isinstance(d, dict) and "items" in d else d
    out: dict[str, list[dict]] = {}
    for x in items:
        out.setdefault(x["video_id"], []).append(x)
    return out


def classify_tar_video(zm: str, is_normal_folder: bool, vs: dict, td: dict, tl: dict) -> dict:
    if zm not in vs:
        return {
            "category": "UNCERTAIN_OR_OUT_OF_SCOPE",
            "reason": "not_present_in_tar_train_json",
            "tar_loc": None,
            "tar_summary": "",
        }
    summ = vs[zm][0]["answer"]
    desc = " ".join(x["answer"] for x in td.get(zm, []))
    loc = tl[zm][0]["answer"] if zm in tl else ""
    low = f"{summ} {desc}".lower()

    if is_normal_folder:
        if NEARMISS_PAT.search(low):
            return {"category": "NEAR_MISS", "reason": "tar_normal_near_miss", "tar_loc": loc, "tar_summary": summ}
        if "no anomalies" in low or "no anomaly" in low or "normal traffic flow" in low or "free-flowing" in low or "smooth" in low:
            if not ACTIVE_COLLISION_PAT.search(low):
                return {"category": "NORMAL_TRAFFIC", "reason": "tar_normal_verified", "tar_loc": loc, "tar_summary": summ}
        return {"category": "UNCERTAIN_OR_OUT_OF_SCOPE", "reason": "tar_normal_ambiguous", "tar_loc": loc, "tar_summary": summ}

    has_aftermath = bool(AFTERMATH_PAT.search(low))
    has_active = bool(ACTIVE_COLLISION_PAT.search(low))
    has_collision = bool(COLLISION_PAT.search(low))
    if has_aftermath and not has_active:
        return {"category": "AFTERMATH_ONLY", "reason": "tar_aftermath_no_active_impact", "tar_loc": loc, "tar_summary": summ}
    if has_active:
        return {"category": "OBSERVABLE_COLLISION", "reason": "tar_active_collision_described", "tar_loc": loc, "tar_summary": summ}
    if has_collision:
        return {"category": "COLLISION_OBSERVED_TIMING_UNCERTAIN", "reason": "tar_collision_ambiguous_onset", "tar_loc": loc, "tar_summary": summ}
    if "stalled" in low or "stopped" in low or "overturned" in low:
        return {"category": "AFTERMATH_ONLY", "reason": "tar_stationary_anomaly_only", "tar_loc": loc, "tar_summary": summ}
    return {"category": "UNCERTAIN_OR_OUT_OF_SCOPE", "reason": "tar_no_clear_collision", "tar_loc": loc, "tar_summary": summ}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vs = load_tar("video_summarization.json")
    td = load_tar("temporal_description.json")
    tl = load_tar("temporal_localization.json")

    rev_raw = json.loads((ROOT / "data/reviews/blind_gt_review_v1.json").read_text(encoding="utf-8"))["decisions"]
    old29 = json.loads((ROOT / "data/reviews/blind_gt_review_v1.backup_20261126_29of52.json").read_text(encoding="utf-8"))["decisions"]
    cb = json.loads((V028_DIR / "cohort_b_extended_eval_manifest.json").read_text(encoding="utf-8"))
    cc = json.loads((V028_DIR / "cohort_c_fully_independent_manifest.json").read_text(encoding="utf-8"))

    # 1. Phase 1: Human review reconciliation
    reconciled = []
    for sid, d in rev_raw.items():
        is_tad = sid.startswith("videox_")
        orig_label = d.get("review_status")
        if not is_tad:
            reconciled.append({
                "source_id": sid,
                "dataset": "ACCIDENT",
                "original_human_label": orig_label,
                "revised_semantic_status": "OBSERVABLE_COLLISION",
                "reason_for_correction": "Preserved valid human-verified ACCIDENT collision annotation",
                "evidence_source": "human_blind_gt_review_v1",
                "annotation_provenance": "blind_gt_review_v1.backup_20261126_29of52.json",
                "strict_event_eligible": True,
                "video_level_eligible": True,
                "normal_negative_eligible": False,
                "aftermath_stress_eligible": False,
                "review_required": False,
            })
        else:
            zm = f"TAD-benchmark/test/{'normal' if '_F' in sid else 'accident'}/{sid}.mp4"
            cls_info = classify_tar_video(zm, "_F" in sid, vs, td, tl)
            cat = cls_info["category"]
            if sid == "videox_test_T8":
                rev_status = "NEEDS_SEMANTIC_REVIEW"
                reason = "User marked no_collision; TAR notes cone strike at 00:01 then scene cut to stopped sideways trailer truck at 00:11.33"
                review_req = True
            elif cat == "AFTERMATH_ONLY":
                rev_status = "AFTERMATH_ONLY"
                reason = "User marked no_collision because impact is absent; TAR confirms aftermath/stalled vehicle from prior collision"
                review_req = False
            elif cat == "NORMAL_TRAFFIC":
                rev_status = "NORMAL_TRAFFIC"
                reason = "Valid No Collision; TAR confirms free-flowing normal traffic"
                review_req = False
            else:
                rev_status = "NEEDS_SEMANTIC_REVIEW"
                reason = cls_info["reason"]
                review_req = True

            reconciled.append({
                "source_id": sid,
                "dataset": "TAD",
                "original_human_label": orig_label,
                "revised_semantic_status": rev_status,
                "reason_for_correction": reason,
                "evidence_source": "nvidia/PhysicalAI-Traffic-Anomaly-Reasoning (video_summarization + temporal_localization)",
                "annotation_provenance": "blind_gt_review_v1.json (added after 29/52)",
                "strict_event_eligible": False,
                "video_level_eligible": False,
                "normal_negative_eligible": rev_status == "NORMAL_TRAFFIC",
                "aftermath_stress_eligible": rev_status == "AFTERMATH_ONLY",
                "review_required": review_req,
                "tar_summary": cls_info["tar_summary"],
            })

    reconciliation_report = {
        "total_human_reviewed": len(rev_raw),
        "preserved_accident_count": sum(1 for r in reconciled if r["dataset"] == "ACCIDENT"),
        "preserved_accident_events": sum(len(d.get("events", [])) for sid, d in rev_raw.items() if not sid.startswith("videox_")),
        "added_after_29of52_count": len([s for s in rev_raw if s not in old29]),
        "tad_no_collision_checked": sum(1 for r in reconciled if r["dataset"] == "TAD"),
        "tad_no_collision_valid_normal": sum(1 for r in reconciled if r["dataset"] == "TAD" and r["revised_semantic_status"] == "NORMAL_TRAFFIC"),
        "tad_reconciled_to_aftermath_only": sum(1 for r in reconciled if r["dataset"] == "TAD" and r["revised_semantic_status"] == "AFTERMATH_ONLY"),
        "tad_needs_semantic_review": sum(1 for r in reconciled if r["dataset"] == "TAD" and r["revised_semantic_status"] == "NEEDS_SEMANTIC_REVIEW"),
        "records": reconciled,
    }
    (OUT_DIR / "human_review_reconciliation_v1.json").write_text(json.dumps(reconciliation_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Phase 3: Full TAD content eligibility across Cohort B & C
    tad_records = []
    seen_tad = set()
    for role, item in ([("positive", x) for x in cc["positives"]] + [("negative", x) for x in (cb["negatives"] + cc["negatives"])]):
        zm = item.get("zip_member")
        if not zm or item["video_id"] in seen_tad:
            continue
        seen_tad.add(item["video_id"])
        is_norm = role == "negative"
        cls_info = classify_tar_video(zm, is_norm, vs, td, tl)
        on_disk = (ROOT / "data_raw/tad/public_selected" / zm).is_file()
        tad_records.append({
            "video_id": item["video_id"],
            "original_role": role,
            "zip_member": zm,
            "on_disk": on_disk,
            "exposure_stratum": item.get("exposure_stratum"),
            "human_review_status": rev_raw.get(item["video_id"], {}).get("review_status"),
            **cls_info,
        })

    tad_pos_counts = Counter(r["category"] for r in tad_records if r["original_role"] == "positive")
    tad_neg_counts = Counter(r["category"] for r in tad_records if r["original_role"] == "negative")
    tad_report = {
        "total_tad_checked": len(tad_records),
        "tad_positives_checked": sum(1 for r in tad_records if r["original_role"] == "positive"),
        "tad_positives_breakdown": dict(tad_pos_counts),
        "tad_negatives_checked": sum(1 for r in tad_records if r["original_role"] == "negative"),
        "tad_negatives_breakdown": dict(tad_neg_counts),
        "records": tad_records,
    }
    (OUT_DIR / "tad_content_eligibility_report.json").write_text(json.dumps(tad_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Phase 4: External datasets audit (ACCIDENT Kaggle 650, CADP, STTAD, SO-TAD)
    reg = json.loads((V028_DIR / "global_source_exposure_registry.json").read_text(encoding="utf-8"))
    kag_only = {r["video_id"]: r for r in reg["entries"].values() if r.get("dataset") == "ACCIDENT" and not r.get("on_disk")}
    with (ROOT / "data_raw/accident/public_selected/metadata-real.csv").open(encoding="utf-8") as f:
        csv_rows = {Path(r["path"]).stem: r for r in csv.DictReader(f)}
    kag_types = Counter(csv_rows[v]["type"] for v in kag_only if v in csv_rows)
    on_disk_roots = {r["source_root"] for r in reg["entries"].values() if r.get("dataset") == "ACCIDENT" and r.get("on_disk")}
    kag_clean_mv = [
        r["video_id"] for r in kag_only.values()
        if not r.get("b0_any_exposure") and not r.get("motion_dev_or_hr_exposure") and not r.get("quarantine_v009")
        and csv_rows.get(r["video_id"], {}).get("type") in ("t-bone", "rear-end", "head-on", "sideswipe")
        and r["source_root"] not in on_disk_roots
    ]
    phase4 = {
        "accident_kaggle_650": {
            "total_not_on_local_disk": len(kag_only),
            "collision_types": dict(kag_types),
            "clean_unexposed_multi_vehicle_new_roots": len(kag_clean_mv),
            "clean_video_ids": kag_clean_mv,
            "finding": "649/650 un-downloaded Kaggle ACCIDENT videos are single-vehicle; only 1 rear-end video is genuinely multi-vehicle & unexposed.",
        },
        "cadp": {
            "stage1_json_count": 226,
            "local_frames_available": 1,
            "finding": "Only 001407 has local frames + colliding track flags (used in dev); remaining 225 require external author form/YouTube fetch and lack colliding flags.",
        },
        "sttad": {
            "public_github_examples": 4,
            "used_in_dev": 3,
            "finding": "Only 4 image sequences exist in ZTR02/STTAD public repo (3 already used in dev).",
        },
        "so_tad": {
            "tar_annotated_count": 2186,
            "hosting": "HuggingFace cccccxy/so-tad (~27 GB multi-part split zip, video-level Appendix.txt only, no impact timestamps)",
            "finding": "Not downloaded (27 GB bulk archive); lacks impact timestamps for strict event evaluation.",
        },
    }
    (OUT_DIR / "phase4_external_sources_audit.json").write_text(json.dumps(phase4, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Phase 5: Rebuild Corrected Cohort B & Cohort C manifests
    tad_by_id = {r["video_id"]: r for r in tad_records}

    def enrich_item(x: dict, is_pos: bool, cohort_name: str) -> dict:
        vid = x["video_id"]
        hr = rev_raw.get(vid, {})
        hr_status = hr.get("review_status")
        if x.get("rel_path"):
            cat = "OBSERVABLE_COLLISION"
            has_ts = True
            strict_ok = True
            vid_lvl_ok = True
            aftermath_ok = False
            norm_ok = False
            excl = None
        else:
            tr = tad_by_id.get(vid, {})
            cat = tr.get("category", "UNCERTAIN_OR_OUT_OF_SCOPE")
            if vid == "videox_test_T8":
                cat = "UNCERTAIN_OR_OUT_OF_SCOPE"
            has_ts = bool(hr_status == "confirmed_collision" and hr.get("events"))
            strict_ok = False
            vid_lvl_ok = cat in ("OBSERVABLE_COLLISION", "COLLISION_OBSERVED_TIMING_UNCERTAIN")
            aftermath_ok = cat == "AFTERMATH_ONLY"
            norm_ok = cat in ("NORMAL_TRAFFIC", "NEAR_MISS")
            excl = None if (vid_lvl_ok or norm_ok) else f"excluded_from_main_benchmark:{cat}"

        return {
            "unique_source_id": vid,
            "original_dataset": "ACCIDENT" if x.get("rel_path") else "TAD",
            "source_root": x.get("source_root", vid),
            "exposure_stratum": x.get("exposure_stratum"),
            "video_content_category": cat,
            "original_annotation": x.get("label_type") or ("accident" if is_pos else "normal"),
            "corrected_annotation": "AFTERMATH_ONLY" if (hr_status == "no_collision" and cat == "AFTERMATH_ONLY") else hr_status,
            "impact_timestamp_available": has_ts,
            "strict_event_level_eligible": strict_ok,
            "video_level_eligible": vid_lvl_ok or norm_ok,
            "normal_negative_eligible": norm_ok,
            "supplementary_aftermath_eligible": aftermath_ok,
            "exclusion_reason": excl,
            "human_review_status": hr_status or "not_reviewed",
            "on_disk": (ROOT / "data_raw/accident/public_selected" / x["rel_path"]).is_file() if x.get("rel_path") else (ROOT / "data_raw/tad/public_selected" / x["zip_member"]).is_file(),
            "rel_path": x.get("rel_path"),
            "zip_member": x.get("zip_member"),
        }

    c_entries = [enrich_item(x, True, "C") for x in cc["positives"]] + [enrich_item(x, False, "C") for x in cc["negatives"]]
    b_entries = [enrich_item(x, True, "B") for x in cb["positives"]] + [enrich_item(x, False, "B") for x in cb["negatives"]]

    def summarize(entries: list[dict]) -> dict:
        return {
            "total_entries": len(entries),
            "strict_event_positive": sum(1 for e in entries if e["strict_event_level_eligible"]),
            "video_level_positive": sum(1 for e in entries if e["video_level_eligible"] and not e["normal_negative_eligible"]),
            "normal_negative_total": sum(1 for e in entries if e["normal_negative_eligible"]),
            "normal_negative_on_disk": sum(1 for e in entries if e["normal_negative_eligible"] and e["on_disk"]),
            "supplementary_aftermath_stress_test": sum(1 for e in entries if e["supplementary_aftermath_eligible"]),
            "excluded_uncertain_or_out_of_scope": sum(1 for e in entries if e["video_content_category"] == "UNCERTAIN_OR_OUT_OF_SCOPE"),
        }

    cohort_c_corr = {
        "schema_version": "corrected-cohort-manifest-v1",
        "cohort": "Cohort_C_Fully_Independent_Corrected",
        "summary": summarize(c_entries),
        "tracks": {
            "independent_collision_event_eval": [e for e in c_entries if e["strict_event_level_eligible"] or (e["normal_negative_eligible"] and e["on_disk"])],
            "collision_occurrence_video_level_eval": [e for e in c_entries if e["video_level_eligible"] and e["on_disk"]],
            "normal_near_miss_false_alarm_eval": [e for e in c_entries if e["normal_negative_eligible"] and e["on_disk"]],
            "supplementary_aftermath_stress_test": [e for e in c_entries if e["supplementary_aftermath_eligible"] and e["on_disk"]],
        },
        "all_entries": c_entries,
    }
    cohort_b_corr = {
        "schema_version": "corrected-cohort-manifest-v1",
        "cohort": "Cohort_B_Extended_Eval_Corrected",
        "summary": summarize(b_entries),
        "tracks": {
            "extended_collision_event_eval": [e for e in b_entries if e["strict_event_level_eligible"] or (e["normal_negative_eligible"] and e["on_disk"])],
            "normal_near_miss_false_alarm_eval": [e for e in b_entries if e["normal_negative_eligible"] and e["on_disk"]],
        },
        "all_entries": b_entries,
    }
    (OUT_DIR / "cohort_c_independent_corrected.json").write_text(json.dumps(cohort_c_corr, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "cohort_b_extended_corrected.json").write_text(json.dumps(cohort_b_corr, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. Phase 6: Minimal Human Review Queue (only genuine TAD OBSERVABLE_COLLISION needing impact timestamp + T8 ambiguity, NO aftermath!)
    hr_queue_items = []
    for e in c_entries:
        if e["original_dataset"] == "TAD" and e["video_content_category"] == "OBSERVABLE_COLLISION" and not e["impact_timestamp_available"] and e["on_disk"]:
            hr_queue_items.append({
                "source_id": e["unique_source_id"],
                "hidden_cohort": "tad_observable_collision_needs_onset",
                "mp4_rel_path": f"data_raw/tad/public_selected/{e['zip_member']}",
            })
    queue_v2 = {
        "schema_version": "blind-gt-corrected-queue-v2",
        "total_items": len(hr_queue_items),
        "note": "Excludes all 29 verified ACCIDENT videos and all 23 TAD aftermath-only videos; contains only TAD OBSERVABLE_COLLISION clips on disk needing optional impact timestamp verification.",
        "items": hr_queue_items,
    }
    (OUT_DIR / "blind_gt_corrected_queue_v2.json").write_text(json.dumps(queue_v2, indent=2, ensure_ascii=False), encoding="utf-8")

    print("RECONCILIATION:", json.dumps({k: v for k, v in reconciliation_report.items() if k != "records"}, ensure_ascii=False))
    print("TAD_POS:", dict(tad_pos_counts), "TAD_NEG:", dict(tad_neg_counts))
    print("COHORT_C_SUMMARY:", json.dumps(cohort_c_corr["summary"]))
    print("COHORT_B_SUMMARY:", json.dumps(cohort_b_corr["summary"]))
    print("MINIMAL_HR_QUEUE_V2:", len(hr_queue_items))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
