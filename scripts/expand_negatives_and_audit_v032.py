"""Expand Cohort B/C/D negative evaluation manifests using 57 UA-DETRAC + 37 TAD normal clips on disk."""
from __future__ import annotations

import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(r"N:\OneDrive\UIT\HK1\ĐACN\DACN_TrafficCollision")
V032_DIR = ROOT / "outputs/data_audits/v032_final_eval_scope_lock"
TAR_DIR = ROOT / ".tmp/tar_hf"


def _mp4_duration(p: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
        text=True,
    ).strip()
    return round(float(out or 0.0), 3)


def main() -> int:
    detrac_rep = json.loads((V032_DIR / "detrac_57_materialization_report.json").read_text(encoding="utf-8"))
    assert detrac_rep["verified_ok_count"] == 57, "Expected 57 verified UA-DETRAC MP4s"

    # Load TAR & exposure sets for TAD normal on disk (64)
    vs_raw = json.loads((TAR_DIR / "video_summarization.json").read_text(encoding="utf-8"))
    vs_items = vs_raw["items"] if isinstance(vs_raw, dict) and "items" in vs_raw else vs_raw
    vs = {x["video_id"]: x["answer"] for x in vs_items}

    td = json.loads((ROOT / "outputs/data_audits/v026_hardneg_release/temporal_data.json").read_text(encoding="utf-8"))
    e3_tad = {w.get("video_id") for w in td["records"] if w.get("source_dataset") == "TAD"}

    b0_tad = set()
    for fn in ["b0_normal_expanded_v1_split.csv", "b0_s960_hardneg_v1_split.csv", "b0_verified_pilot_v1_split.csv"]:
        fp = ROOT / "data/registries" / fn
        if fp.is_file():
            for r in csv.DictReader(fp.open(encoding="utf-8")):
                if r.get("source_dataset") == "TAD":
                    b0_tad.add(r["source_sequence"])
    b0_tad |= {c["sequence"] for c in json.loads((ROOT / "data/registries/b0_normal_expanded_v1_holdout.json").read_text(encoding="utf-8"))["clips"]}
    b0_tad |= {c["sequence"] for c in json.loads((ROOT / "data/registries/b0_tad_normal_test_v1.json").read_text(encoding="utf-8"))["clips"]}

    tad_indep_negs = []
    tad_b0_only_negs = []
    for p in sorted(ROOT.glob("data_raw/tad/public_selected/**/*normal*/*.mp4")):
        vid = p.stem
        zm = p.relative_to(ROOT / "data_raw/tad/public_selected").as_posix()
        if vid in e3_tad or zm not in vs:
            continue
        dur = _mp4_duration(p)
        in_b0 = vid in b0_tad
        entry = {
            "video_id": vid,
            "dataset": "TAD",
            "source_root": vid,
            "exposure_stratum": "b0_only_no_motion" if in_b0 else "fully_independent",
            "scope_class": "normal_traffic",
            "gt_source": "tar_and_folder_normal",
            "gt_events": [],
            "strict_event_eligible": False,
            "video_level_eligible": True,
            "on_disk": True,
            "duration_s": dur,
            "mp4_rel_path": p.relative_to(ROOT).as_posix(),
        }
        if in_b0:
            tad_b0_only_negs.append(entry)
        else:
            tad_indep_negs.append(entry)

    detrac_indep_negs = [
        {
            "video_id": s["seq"],
            "dataset": "UA-DETRAC",
            "source_root": s["seq"],
            "exposure_stratum": "fully_independent",
            "scope_class": "normal_traffic",
            "gt_source": "ua_detrac_train_xml_and_paper",
            "gt_events": [],
            "strict_event_eligible": False,
            "video_level_eligible": True,
            "on_disk": True,
            "duration_s": s["duration_s"],
            "weather": s["weather"],
            "camera_state": s["camera_state"],
            "mp4_rel_path": s["mp4_rel_path"],
        }
        for s in detrac_rep["sequences"]
    ]

    c_negs = tad_indep_negs + detrac_indep_negs
    b_negs = tad_indep_negs + tad_b0_only_negs + detrac_indep_negs

    # Update Cohort C, Cohort B, Cohort D (preserving all positives!)
    cb = json.loads((V032_DIR / "cohort_b_extended_car_to_car.json").read_text(encoding="utf-8"))
    cc = json.loads((V032_DIR / "cohort_c_independent_car_to_car.json").read_text(encoding="utf-8"))

    cb["negatives"] = b_negs
    cb["stats"]["negatives_on_disk"] = len(b_negs)
    cb["stats"]["negative_duration_s"] = round(sum(x["duration_s"] for x in b_negs), 2)
    cb["stats"]["exposure_breakdown_neg"] = dict(Counter(x["exposure_stratum"] for x in b_negs))
    cb["stats"]["dataset_breakdown_neg"] = dict(Counter(x["dataset"] for x in b_negs))

    cc["negatives"] = c_negs
    for k in ("strict_event_stats", "video_level_stats"):
        cc[k]["negatives_on_disk"] = len(c_negs)
        cc[k]["negative_duration_s"] = round(sum(x["duration_s"] for x in c_negs), 2)
        cc[k]["exposure_breakdown_neg"] = dict(Counter(x["exposure_stratum"] for x in c_negs))
        cc[k]["dataset_breakdown_neg"] = dict(Counter(x["dataset"] for x in c_negs))

    cd = {
        "schema_version": "final-eval-manifest-v2",
        "cohort": "Cohort_D_Normal_FalseAlarm_Expanded",
        "independent_count": len(c_negs),
        "independent_duration_s": round(sum(x["duration_s"] for x in c_negs), 2),
        "extended_count": len(b_negs),
        "extended_duration_s": round(sum(x["duration_s"] for x in b_negs), 2),
        "independent_negatives": c_negs,
        "extended_negatives": b_negs,
        "negatives": c_negs,
    }

    (V032_DIR / "cohort_b_extended_car_to_car.json").write_text(json.dumps(cb, indent=2, ensure_ascii=False), encoding="utf-8")
    (V032_DIR / "cohort_c_independent_car_to_car.json").write_text(json.dumps(cc, indent=2, ensure_ascii=False), encoding="utf-8")
    (V032_DIR / "cohort_d_normal_false_alarm.json").write_text(json.dumps(cd, indent=2, ensure_ascii=False), encoding="utf-8")

    audit = {
        "b0_negative_images": {
            "b0_normal_expanded_v1": {"TAD": 520, "UA-DETRAC": 300},
            "b0_s960_hardneg_v1": {"TAD": 1030, "UA-DETRAC": 300},
            "b0_verified_pilot_v1": {"TAD": 100, "UA-DETRAC": 300},
        },
        "tad_normal_on_disk_64": {
            "independent_tar_verified": len(tad_indep_negs),
            "b0_only_no_motion_tar_verified": len(tad_b0_only_negs),
            "used_in_e3_v026": 25,
            "not_in_tar": 2,
        },
        "ua_detrac_100": {
            "used_in_b0_and_e3": 3,
            "quarantined_v009_untouched": 40,
            "clean_unexposed_materialized_25fps": 57,
            "weather_diversity": dict(Counter(x["weather"] for x in detrac_indep_negs)),
            "camera_diversity": dict(Counter(x["camera_state"] for x in detrac_indep_negs)),
        },
        "expanded_cohorts": {
            "cohort_c_independent_negatives": len(c_negs),
            "cohort_c_negative_duration_s": cd["independent_duration_s"],
            "cohort_b_extended_negatives": len(b_negs),
            "cohort_b_negative_duration_s": cd["extended_duration_s"],
        },
        "historical_t0_b3_training_utilization": {
            "e3_accident_videos": 130,
            "e3_accident_also_b0_exposed": 0,
            "reason": "v015 author_train_301_allocation excluded the 1,320 b0_split ACCIDENT MP4s from T0/B3 training, whereas 25 TAD normal + 3 UA-DETRAC B0-exposed clips WERE reused in E3.",
            "reusable_for_future_training_only_if_reopened": "B0-exposed author-train ACCIDENT clips (not in Cohort B/C/reserved/v009), 141 TAD-benchmark/train/accident OBSERVABLE_COLLISION, 57 UA-DETRAC train sequences.",
            "real_technical_limitations": [
                "ACCIDENT lacks ground-truth colliding track_ids (requires pseudo-labeling or human review).",
                "ByteTrack ID fragmentation / short track age (<3 frames) around impact.",
                "Candidate pair gate misses ~12/56 dev positives.",
            ],
        },
    }
    (V032_DIR / "negative_expansion_audit_v032.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print("EXPANDED_COHORT_C_NEG:", len(c_negs), "dur_s=", cd["independent_duration_s"], dict(Counter(x["dataset"] for x in c_negs)))
    print("EXPANDED_COHORT_B_NEG:", len(b_negs), "dur_s=", cd["extended_duration_s"], dict(Counter(x["exposure_stratum"] for x in b_negs)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
