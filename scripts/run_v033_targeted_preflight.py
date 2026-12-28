"""Section 2 Targeted Preflight & Manifest Lock for Final Evaluation v033."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(r"N:\OneDrive\UIT\HK1\ĐACN\DACN_TrafficCollision")
V032_DIR = ROOT / "outputs/data_audits/v032_final_eval_scope_lock"
V033_DIR = ROOT / "outputs/final_evaluation/v033_locked_final_results"
LOCKED_DIR = V033_DIR / "locked_manifests"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    LOCKED_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify v009 quarantine exact source IDs across ALL v009 files
    v009_dir = ROOT / "outputs/data_audits/v009_cohort_qualification"
    v009_ids = set()
    v009_man = json.loads((v009_dir / "cohort_manifest.json").read_text(encoding="utf-8"))
    for k, v in v009_man.items():
        if isinstance(v, list):
            for x in v:
                if isinstance(x, dict):
                    vid = x.get("video_id") or x.get("sequence") or x.get("id")
                    if vid:
                        v009_ids.add(vid)
    for csv_name in ("detrac_camera_screen.csv", "hold_excluded.csv", "qualification.csv", "accident_timestamp_verification.csv"):
        cp = v009_dir / csv_name
        if cp.is_file():
            with cp.open(encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    for col in ("video", "video_id", "sequence", "id"):
                        if r.get(col):
                            v009_ids.add(r[col])

    # 2. Load v032 cohorts
    cb = json.loads((V032_DIR / "cohort_b_extended_car_to_car.json").read_text(encoding="utf-8"))
    cc = json.loads((V032_DIR / "cohort_c_independent_car_to_car.json").read_text(encoding="utf-8"))
    cd = json.loads((V032_DIR / "cohort_d_normal_false_alarm.json").read_text(encoding="utf-8"))
    ce = json.loads((V032_DIR / "cohort_e_supplementary_other_collisions.json").read_text(encoding="utf-8"))
    cf = json.loads((V032_DIR / "cohort_f_aftermath_edited_stress_test.json").read_text(encoding="utf-8"))
    detrac_rep = json.loads((V032_DIR / "detrac_57_materialization_report.json").read_text(encoding="utf-8"))

    # Check v009 leakage in B/C/D
    b_ids = {x["video_id"] for x in cb["positives"] + cb["negatives"]}
    c_ids = {x["video_id"] for x in cc["positives_video_level"] + cc["negatives"]}
    v009_overlap_b = sorted(b_ids & v009_ids)
    v009_overlap_c = sorted(c_ids & v009_ids)

    # 3. Check 29 ACCIDENT + 6 TAD Human GT alignment
    rev = json.loads((ROOT / "data/reviews/blind_gt_review_v1.json").read_text(encoding="utf-8"))["decisions"]
    hr_pos_ids = {sid for sid, d in rev.items() if d.get("review_status") == "confirmed_collision"}
    hr_in_b = sum(1 for x in cb["positives"] if x["video_id"] in hr_pos_ids)
    hr_in_c = sum(1 for x in cc["positives_strict"] if x["video_id"] in hr_pos_ids)

    # 4. Check E3 (v026) exact 130 ACCIDENT video vs group counts
    v026 = json.loads((ROOT / "outputs/data_audits/v026_hardneg_release/temporal_data.json").read_text(encoding="utf-8"))["records"]
    acc_v026_train = {r["video_id"] for r in v026 if "ACCIDENT" in str(r["source_dataset"]) and r["split"] == "train"}
    acc_v026_val = {r["video_id"] for r in v026 if "ACCIDENT" in str(r["source_dataset"]) and r["split"] == "val"}
    acc_v026_groups = {r["group_id"] for r in v026 if "ACCIDENT" in str(r["source_dataset"])}

    # 5. Check unique media & total size across B + C + E + F
    all_unique: dict[str, dict] = {}
    for x in cb["positives"] + cb["negatives"] + cc["positives_video_level"] + cc["negatives"] + ce["items"] + cf["items"]:
        all_unique[x["video_id"]] = x
    missing_files = [vid for vid, x in all_unique.items() if not (ROOT / x["mp4_rel_path"]).is_file()]
    total_bytes = sum((ROOT / x["mp4_rel_path"]).stat().st_size for x in all_unique.values() if (ROOT / x["mp4_rel_path"]).is_file())

    # 6. Verify checkpoint hashes
    expected_hashes = json.loads((V032_DIR / "locked_checkpoint_hashes.json").read_text(encoding="utf-8"))
    actual_hashes = {p: _sha256(ROOT / p) for p in expected_hashes}
    hash_match = (expected_hashes == actual_hashes)

    # 7. Save locked execution manifests into v033_locked_final_results/locked_manifests/
    for src_name in (
        "cohort_b_extended_car_to_car.json",
        "cohort_c_independent_car_to_car.json",
        "cohort_d_normal_false_alarm.json",
        "cohort_e_supplementary_other_collisions.json",
        "cohort_f_aftermath_edited_stress_test.json",
        "vehicle_class_convention.json",
        "locked_checkpoint_hashes.json",
    ):
        (LOCKED_DIR / src_name).write_text((V032_DIR / src_name).read_text(encoding="utf-8"), encoding="utf-8")

    # Build unique video batch list for Kaggle (2 media batches to stay well within Kaggle dataset & GPU limits)
    unique_list = [all_unique[k] for k in sorted(all_unique)]
    (LOCKED_DIR / "unique_eval_videos_manifest.json").write_text(
        json.dumps({"total_unique_videos": len(unique_list), "total_bytes": total_bytes, "videos": unique_list}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    preflight = {
        "v009_quarantine_ids_checked": len(v009_ids),
        "v009_overlap_cohort_b": v009_overlap_b,
        "v009_overlap_cohort_c": v009_overlap_c,
        "detrac_57_reconstructed_note": "Reconstructed 25.0fps 960x540 H.264 MP4s from DETRAC-Images.zip; NOT original MP4s. Normal eligibility grounded in UA-DETRAC tracking benchmark + XML vehicle annotations (57/57 verified).",
        "detrac_57_verified_ok": detrac_rep["verified_ok_count"],
        "human_gt_confirmed_in_b": hr_in_b,
        "human_gt_confirmed_in_c": hr_in_c,
        "cohort_b_c_positive_intersection": len({x["video_id"] for x in cb["positives"]} & {x["video_id"] for x in cc["positives_video_level"]}),
        "cohort_b_c_negative_intersection": len({x["video_id"] for x in cb["negatives"]} & {x["video_id"] for x in cc["negatives"]}),
        "e3_v026_accident_breakdown": {
            "train_videos": len(acc_v026_train),
            "val_videos": len(acc_v026_val),
            "combined_unique_videos": len(acc_v026_train | acc_v026_val),
            "unique_groups": len(acc_v026_groups),
        },
        "total_unique_videos_b_c_e_f": len(unique_list),
        "missing_files_on_disk": missing_files,
        "total_media_gib": round(total_bytes / (1024 ** 3), 3),
        "checkpoint_hashes_verified": hash_match,
    }
    (V033_DIR / "preflight_v033_report.json").write_text(json.dumps(preflight, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(preflight, indent=2, ensure_ascii=False))
    return 0 if (not missing_files and hash_match and not v009_overlap_b and not v009_overlap_c) else 1


if __name__ == "__main__":
    raise SystemExit(main())
