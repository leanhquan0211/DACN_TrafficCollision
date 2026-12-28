"""Phase B: Build global source-level mapping, E4 train/val/independent-test manifests, scaling tiers, and batch plan."""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

V033_DIR = ROOT / "outputs/final_evaluation/v033_locked_final_results"
OUT_DIR = ROOT / "outputs/research_planning/v036_parity_and_e4_preparation"
MAN_DIR = OUT_DIR / "manifests"

CAR_TO_CAR_TYPES = frozenset({"t-bone", "rear-end", "head-on", "sideswipe"})


def _accident_source_group(vid: str) -> str:
    # ACCIDENT clips follow `<youtube_or_source>_<clip>_<seg>` or `<source>_00`
    parts = vid.split("_")
    if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit():
        return "_".join(parts[:-2])
    if len(parts) >= 2 and parts[-1].isdigit():
        return "_".join(parts[:-1])
    return vid


def main() -> int:
    MAN_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load locked v033 408 videos
    v033_vids: set[str] = set()
    v033_role: dict[str, list[str]] = defaultdict(list)
    for p in sorted((V033_DIR / "locked_manifests").glob("*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        for k in ("positives", "positives_strict", "positives_video_level", "negatives", "items"):
            for x in obj.get(k, []):
                vid = x["video_id"]
                v033_vids.add(vid)
                v033_role[vid].append(f"{p.stem}:{k}")

    # 2. Load v009 protected/quarantine
    v009 = json.loads((ROOT / "outputs/data_audits/v009_cohort_qualification/cohort_manifest.json").read_text(encoding="utf-8"))
    v009_vids: set[str] = set()
    for art in v009.get("artifacts", []):
        if isinstance(art, dict) and art.get("video_id"):
            v009_vids.add(art["video_id"])
    # Also load v008/v009 reviewed cohort if present
    v008_path = ROOT / "outputs/data_audits/v008_independent_cohort/reviewed_cohort_manifest.json"
    if v008_path.is_file():
        v008 = json.loads(v008_path.read_text(encoding="utf-8"))
        for x in v008.get("items", []):
            if x.get("video_id"):
                v009_vids.add(x["video_id"])

    # 3. Load v020 E3 temporal release sources
    v020 = json.loads((ROOT / "outputs/data_audits/v020_kaggle_merged_release/manifest.json").read_text(encoding="utf-8"))
    v020_td = json.loads((ROOT / "outputs/data_audits/v020_kaggle_merged_release/temporal_data.json").read_text(encoding="utf-8"))
    v020_vids = {r["video_id"] for r in v020_td["records"]}
    v020_groups_train = {r["group_id"] for r in v020_td["records"] if r.get("split") == "train"}
    v020_groups_val = {r["group_id"] for r in v020_td["records"] if r.get("split") == "val"}

    # 4. Load B0 normal_expanded_v1 image filenames to track B0 exposure
    b0_dir = ROOT / "data/processed/b0_normal_expanded_v1/dataset/images"
    b0_exposed_prefixes: dict[str, set[str]] = defaultdict(set)
    for split in ("train", "val", "test"):
        sdir = b0_dir / split
        if sdir.is_dir():
            for img in sdir.iterdir():
                stem = img.stem
                b0_exposed_prefixes[split].add(stem.split("_frame_")[0] if "_frame_" in stem else stem)

    # 5. Inventory ACCIDENT Real v9 (1,377 MP4s)
    acc_mp4s = {p.stem: p for p in (ROOT / "data_raw/accident/public_selected/real_videos").glob("*.mp4")}
    acc_rows = list(csv.DictReader((ROOT / "data_raw/accident/public_selected/metadata-real.csv").open(encoding="utf-8")))

    global_map = []
    protected_excluded = []
    avail_author_train = []
    avail_author_test = []

    for r in acc_rows:
        vid = Path(r["path"]).stem
        if vid not in acc_mp4s:
            continue
        sg = _accident_source_group(vid)
        sz = acc_mp4s[vid].stat().st_size
        n_frames = int(float(r.get("no_frames") or 0))
        is_c2c = r.get("type") in CAR_TO_CAR_TYPES
        exp_tags = []
        if vid in v033_vids:
            exp_tags.append("v033_locked_eval")
        if vid in v009_vids:
            exp_tags.append("v009_protected")
        if vid in v020_vids:
            exp_tags.append("e3_v020_temporal")
        for bsp in ("train", "val", "test"):
            if any(vid in pfx or pfx in vid for pfx in b0_exposed_prefixes[bsp]):
                exp_tags.append(f"b0_{bsp}")

        rec = {
            "video_id": vid,
            "dataset": "ACCIDENT",
            "source_group": sg,
            "author_split": r.get("split_in_distribution"),
            "collision_type": r.get("type"),
            "car_to_car": is_c2c,
            "frames": n_frames,
            "size_bytes": sz,
            "rel_path": f"data_raw/accident/public_selected/real_videos/{vid}.mp4",
            "mp4_rel_path": f"data_raw/accident/public_selected/real_videos/{vid}.mp4",
            "exposures": exp_tags,
            "in_e3_v020_cache": vid in v020_vids,
        }
        global_map.append(rec)

        if vid in v033_vids or vid in v009_vids or not is_c2c:
            protected_excluded.append({**rec, "exclusion_reason": "v033_locked" if vid in v033_vids else ("v009_protected" if vid in v009_vids else f"non_c2c:{r.get('type')}")})
            continue
        if r.get("split_in_distribution") == "train":
            avail_author_train.append(rec)
        else:
            avail_author_test.append(rec)

    # 6. Inventory TAD & UA-DETRAC outside v033
    tad_normal_avail = []
    for p in sorted((ROOT / "data_raw/tad").rglob("*.mp4")):
        if "normal" in str(p).lower():
            vid = p.stem
            if vid in v033_vids or vid in v009_vids:
                protected_excluded.append({"video_id": vid, "dataset": "TAD", "exclusion_reason": "v033_or_v009"})
                continue
            tad_normal_avail.append({
                "video_id": vid,
                "dataset": "TAD",
                "source_group": vid,
                "label": "normal_traffic",
                "eligibility": "verified_normal_mp4",
                "size_bytes": p.stat().st_size,
                "rel_path": str(p.relative_to(ROOT)).replace("\\", "/"),
                "mp4_rel_path": str(p.relative_to(ROOT)).replace("\\", "/"),
                "in_e3_v020_cache": vid in v020_vids,
            })

    # Group-split available author_test by source_group: ~35% (250+ videos) locked for NEW independent test, ~65% for E4 train/val
    test_groups = sorted({x["source_group"] for x in avail_author_test})
    # Deterministic 35% holdout for new independent test (only unexposed to B0 & E3!)
    new_test_acc = []
    e4_pool_from_author_test = []
    new_test_groups_set = set()
    for idx, sg in enumerate(test_groups):
        grp_items = [x for x in avail_author_test if x["source_group"] == sg]
        has_b0_or_e3 = any(any(t.startswith(("b0_", "e3_")) for t in x["exposures"]) for x in grp_items)
        if not has_b0_or_e3 and (idx % 3 == 0) and len(new_test_acc) < 260:
            new_test_acc.extend(grp_items)
            new_test_groups_set.add(sg)
        else:
            e4_pool_from_author_test.extend(grp_items)

    # Split E4 train vs val by source_group (keep E3 v020_groups_val in val, 15% of new groups in val)
    e4_train_pos = []
    e4_val_pos = []
    all_e4_acc = avail_author_train + e4_pool_from_author_test
    e4_acc_groups = sorted({x["source_group"] for x in all_e4_acc})
    for idx, sg in enumerate(e4_acc_groups):
        grp_items = [x for x in all_e4_acc if x["source_group"] == sg]
        if sg in v020_groups_val or (sg not in v020_groups_train and idx % 7 == 0):
            e4_val_pos.extend(grp_items)
        else:
            e4_train_pos.extend(grp_items)

    # TAD normal split: 7 locked for new independent test, 20 for E4 train/val
    tad_new_test = tad_normal_avail[:7]
    tad_e4_train = tad_normal_avail[7:24]
    tad_e4_val = tad_normal_avail[24:]

    # Build E4a extraction batches (for items NOT yet in v020_vids)
    to_extract = [x for x in (e4_train_pos + e4_val_pos + tad_e4_train + tad_e4_val) if not x.get("in_e3_v020_cache")]
    batches = []
    cur, cur_bytes, cur_frames = [], 0, 0
    max_b = 300 * 1024 * 1024
    max_f = 35000
    for it in sorted(to_extract, key=lambda r: (r["dataset"], r["video_id"])):
        sz = it["size_bytes"]
        fr = it.get("frames", 450)
        if cur and (cur_bytes + sz > max_b or cur_frames + fr > max_f):
            batches.append({
                "batch_id": f"e4a_batch_{len(batches)+1:02d}",
                "videos": len(cur),
                "total_frames": cur_frames,
                "size_mb": round(cur_bytes / 1e6, 2),
                "est_t4_min": round(cur_frames / 65.0 / 60.0, 1),
                "items": cur,
            })
            cur, cur_bytes, cur_frames = [], 0, 0
        cur.append(it)
        cur_bytes += sz
        cur_frames += fr
    if cur:
        batches.append({
            "batch_id": f"e4a_batch_{len(batches)+1:02d}",
            "videos": len(cur),
            "total_frames": cur_frames,
            "size_mb": round(cur_bytes / 1e6, 2),
            "est_t4_min": round(cur_frames / 65.0 / 60.0, 1),
            "items": cur,
        })

    # Write all actual manifest files
    (MAN_DIR / "global_source_exposure_map.json").write_text(json.dumps(global_map, indent=2), encoding="utf-8")
    (MAN_DIR / "e4_protected_excluded.json").write_text(json.dumps({"count": len(protected_excluded), "items": protected_excluded}, indent=2), encoding="utf-8")
    (MAN_DIR / "e4_new_independent_test.json").write_text(json.dumps({
        "status": "LOCKED_BEFORE_E4_TRAINING",
        "positives_accident": new_test_acc,
        "negatives_tad": tad_new_test,
        "ua_detrac_screening_note": "3 extracted MVI_* + 100 DETRAC-Images.zip sequences require visual normal-traffic screening before inclusion; XML alone is insufficient.",
    }, indent=2), encoding="utf-8")
    (MAN_DIR / "e4_training.json").write_text(json.dumps({"positives_accident": e4_train_pos, "negatives_tad": tad_e4_train}, indent=2), encoding="utf-8")
    (MAN_DIR / "e4_validation.json").write_text(json.dumps({"positives_accident": e4_val_pos, "negatives_tad": tad_e4_val}, indent=2), encoding="utf-8")
    (MAN_DIR / "e4a_scaling_tiers.json").write_text(json.dumps({
        "tier_0_e3_frozen": {"source": "v020_kaggle_merged_release", "groups": len(v020_groups_train) + len(v020_groups_val), "windows": len(v020_td["records"])},
        "tier_1_author_train_plus_tad": {"accident_train_videos": len(avail_author_train), "tad_normal_videos": len(tad_e4_train) + len(tad_e4_val)},
        "tier_2_full_e4_train_val": {"accident_train_videos": len(e4_train_pos), "accident_val_videos": len(e4_val_pos), "tad_normal_videos": len(tad_e4_train) + len(tad_e4_val), "new_independent_test_accident": len(new_test_acc), "new_independent_test_tad_normal": len(tad_new_test)},
    }, indent=2), encoding="utf-8")
    (MAN_DIR / "e4a_extraction_batches.json").write_text(json.dumps({
        "total_batches": len(batches),
        "total_videos_to_extract": len(to_extract),
        "total_size_mb": round(sum(b["size_mb"] for b in batches), 2),
        "total_est_t4_min": round(sum(b["est_t4_min"] for b in batches), 1),
        "batches": [{"batch_id": b["batch_id"], "videos": b["videos"], "total_frames": b["total_frames"], "size_mb": b["size_mb"], "est_t4_min": b["est_t4_min"]} for b in batches],
        "full_batches": batches,
    }, indent=2), encoding="utf-8")

    summary = {
        "v033_protected": len(v033_vids),
        "e4_train_acc": len(e4_train_pos),
        "e4_val_acc": len(e4_val_pos),
        "new_test_acc": len(new_test_acc),
        "tad_e4_train": len(tad_e4_train),
        "tad_e4_val": len(tad_e4_val),
        "tad_new_test": len(tad_new_test),
        "extraction_batches": len(batches),
        "extraction_videos": len(to_extract),
        "extraction_mb": round(sum(b["size_mb"] for b in batches), 1),
    }
    print("E4_MANIFESTS_BUILT:", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
