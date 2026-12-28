"""Stage and submit Phase A B0/B1 parity evaluation on Cohort C (107 videos, 2 Kaggle T4 batches)."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.kaggle_manager import _run_kaggle, cmd_upload_dataset  # noqa: E402

KAGGLE_USER = "laqun0211"
V033_DIR = ROOT / "outputs/final_evaluation/v033_locked_final_results"
V036_DIR = ROOT / "outputs/research_planning/v036_parity_and_e4_preparation"
LOCAL_STAGING = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData/Local"))) / "DACN_v036_parity"


def build_cohort_c_parts() -> tuple[dict, dict, dict]:
    cc = json.loads((V033_DIR / "locked_manifests/cohort_c_independent_car_to_car.json").read_text(encoding="utf-8"))
    u_map = {
        x["video_id"]: x
        for x in json.loads((V033_DIR / "locked_manifests/unique_eval_videos_manifest.json").read_text(encoding="utf-8"))["videos"]
    }
    frames_map: dict[str, int] = {}
    for b in range(1, 7):
        p = V033_DIR / f"kaggle_outputs/b{b}/predictions_b{b}.jsonl"
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                frames_map[obj["video_id"]] = int(obj["frames"])

    c_items = []
    seen = set()
    for x in cc["positives_video_level"] + cc["negatives"]:
        vid = x["video_id"]
        if vid in seen:
            continue
        seen.add(vid)
        u = u_map[vid]
        c_items.append({
            "video_id": vid,
            "mp4_rel_path": u["mp4_rel_path"],
            "frames": frames_map[vid],
            "dataset": x["dataset"],
        })

    # Greedy 2-way balance by frames
    c_items.sort(key=lambda r: (-r["frames"], r["video_id"]))
    p1, p2 = [], []
    f1 = f2 = 0
    for it in c_items:
        if f1 <= f2:
            p1.append(it)
            f1 += it["frames"]
        else:
            p2.append(it)
            f2 += it["frames"]

    stats = {
        "total_videos": len(c_items),
        "total_frames": f1 + f2,
        "part1": {"videos": len(p1), "frames": f1, "est_t4_min_at_35fps": round(f1 / 35.0 / 60.0, 1)},
        "part2": {"videos": len(p2), "frames": f2, "est_t4_min_at_35fps": round(f2 / 35.0 / 60.0, 1)},
    }
    return {"videos": p1}, {"videos": p2}, stats


def stage_parity_bundle(m1: dict, m2: dict) -> Path:
    b = LOCAL_STAGING / "parity_bundle"
    if b.exists():
        shutil.rmtree(b)
    b.mkdir(parents=True, exist_ok=True)
    for s in ("kaggle_b0_b1_parity_worker.py", "run_collision_mvp.py"):
        shutil.copy2(ROOT / "scripts" / s, b / s)
    (b / "cohort_c_part1_manifest.json").write_text(json.dumps(m1, indent=2), encoding="utf-8")
    (b / "cohort_c_part2_manifest.json").write_text(json.dumps(m2, indent=2), encoding="utf-8")
    return b


def make_kernel(part: int) -> Path:
    kdir = LOCAL_STAGING / f"kernel_part{part}"
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True, exist_ok=True)
    slug = f"dacn-v036-b0-b1-parity-part-{part}"
    meta = {
        "id": f"{KAGGLE_USER}/{slug}",
        "title": f"DACN v036 B0/B1 Parity Part {part}",
        "code_file": f"run_part{part}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [
            f"{KAGGLE_USER}/dacn-v033-eval-code-bundle",
            f"{KAGGLE_USER}/dacn-v036-parity-bundle",
            f"{KAGGLE_USER}/dacn-v033-media-b1",
            f"{KAGGLE_USER}/dacn-v033-media-b2",
            f"{KAGGLE_USER}/dacn-v033-media-b3",
            f"{KAGGLE_USER}/dacn-v033-media-b4",
            f"{KAGGLE_USER}/dacn-v033-media-b5",
            f"{KAGGLE_USER}/dacn-v033-media-b6",
        ],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    code = f'''import os, shutil, subprocess, sys
from pathlib import Path

WORK = Path("/tmp/work_repo")
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)

def find_ds(slug):
    for cand in [Path(f"/kaggle/input/{{slug}}"), Path(f"/kaggle/input/datasets/{KAGGLE_USER}/{{slug}}")]:
        if cand.exists():
            return cand
    raise FileNotFoundError(slug)

code_ds = find_ds("dacn-v033-eval-code-bundle")
par_ds = find_ds("dacn-v036-parity-bundle")
for d in ("src", "configs", "outputs"):
    if (code_ds / d).exists():
        shutil.copytree(code_ds / d, WORK / d, dirs_exist_ok=True)
(WORK / "scripts").mkdir(parents=True, exist_ok=True)
for f in ("kaggle_b0_b1_parity_worker.py", "run_collision_mvp.py"):
    shutil.copy2(par_ds / f, WORK / "scripts" / f)
shutil.copy2(par_ds / "cohort_c_part{part}_manifest.json", WORK / "manifest.json")

media_roots = [str(find_ds(f"dacn-v033-media-b{{i}}")) for i in range(1, 7)]
cmd = [
    sys.executable, "-X", "utf8", str(WORK / "scripts/kaggle_b0_b1_parity_worker.py"),
    "--manifest", str(WORK / "manifest.json"),
    "--media-roots", *media_roots,
    "--out-dir", "/kaggle/working",
    "--part-tag", "part{part}",
    "--quiet-frames", "30",
]
res = subprocess.run(cmd, cwd=str(WORK))
if res.returncode != 0:
    raise RuntimeError(f"Worker failed with rc={{res.returncode}}")
print("EXPORT_FILES:", [p.name for p in Path("/kaggle/working").iterdir()])
'''
    nb = {
        "cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [code]}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    (kdir / f"run_part{part}.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")
    return kdir


def main() -> int:
    V036_DIR.mkdir(parents=True, exist_ok=True)
    m1, m2, stats = build_cohort_c_parts()
    (V036_DIR / "phase_a_workload_estimate.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("WORKLOAD_STATS:", json.dumps(stats))
    bdir = stage_parity_bundle(m1, m2)
    up = cmd_upload_dataset(bdir, KAGGLE_USER, "dacn-v036-parity-bundle", "DACN v036 B0/B1 Parity Bundle", "Cohort C 107-video parity bundle")
    print("UPLOAD_BUNDLE:", up)
    for part in (1, 2):
        kdir = make_kernel(part)
        res = _run_kaggle(["kernels", "push", "-p", str(kdir)], check=False)
        print(f"PUSH_PART_{part}:", res.returncode, (res.stdout or res.stderr).strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
