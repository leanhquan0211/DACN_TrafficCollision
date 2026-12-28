"""Stage, upload, submit, monitor, and download Kaggle GPU batches for Final Evaluation v033."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.kaggle_manager import _run_kaggle, cmd_monitor, cmd_submit_kernel, cmd_upload_dataset  # noqa: E402

V033_DIR = ROOT / "outputs/final_evaluation/v033_locked_final_results"
LOCKED_DIR = V033_DIR / "locked_manifests"
STAGING = ROOT / ".tmp/v033_kaggle_staging"
KAGGLE_USER = "laqun0211"


def wait_dataset_ready(slug: str, timeout_s: int = 180) -> str:
    deadline = time.time() + timeout_s
    last = ""
    while time.time() < deadline:
        p = _run_kaggle(["datasets", "status", slug], check=False)
        last = (p.stdout or p.stderr or "").strip()
        if p.returncode == 0 and "ready" in last.lower():
            return last
        time.sleep(5)
    return last


def stage_code_bundle() -> Path:
    b = STAGING / "code_bundle"
    b.mkdir(parents=True, exist_ok=True)
    for d in ("src", "configs"):
        shutil.copytree(ROOT / d, b / d, dirs_exist_ok=True)
    (b / "scripts").mkdir(parents=True, exist_ok=True)
    for s in ("kaggle_final_eval_worker.py", "run_b2_motion.py", "aggregate_final_eval_results.py"):
        shutil.copy2(ROOT / "scripts" / s, b / "scripts" / s)
    shutil.copy2(ROOT / "yolov8n.pt", b / "yolov8n.pt")
    for sub in (
        "outputs/training/b0_s960_v1/weights",
        "outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss",
        "outputs/baselines/05_b3_gru/v003_hardneg_nearmiss",
        "outputs/final_evaluation/v033_locked_final_results/locked_manifests",
    ):
        if (ROOT / sub).is_dir():
            shutil.copytree(ROOT / sub, b / sub, dirs_exist_ok=True)
    (b / "dataset-metadata.json").write_text(
        json.dumps({"title": "DACN v033 Eval Code Bundle", "id": f"{KAGGLE_USER}/dacn-v033-eval-code-bundle", "licenses": [{"name": "CC0-1.0"}]}, indent=2),
        encoding="utf-8",
    )
    return b


def split_batches() -> list[tuple[str, list[dict]]]:
    u = json.loads((LOCKED_DIR / "unique_eval_videos_manifest.json").read_text(encoding="utf-8"))["videos"]
    # Pack into <= 650 MiB batches for reliable Kaggle CLI upload & fast GPU execution
    max_bytes = 650 * 1024 * 1024
    batches = []
    cur, cur_bytes = [], 0
    for v in u:
        sz = (ROOT / v["mp4_rel_path"]).stat().st_size
        if cur and cur_bytes + sz > max_bytes:
            batches.append((f"batch_{len(batches)+1}", cur))
            cur, cur_bytes = [], 0
        cur.append(v)
        cur_bytes += sz
    if cur:
        batches.append((f"batch_{len(batches)+1}", cur))
    return batches


def stage_media_batch(name: str, items: list[dict], idx: int) -> Path:
    d = STAGING / name
    d.mkdir(parents=True, exist_ok=True)
    for it in items:
        src = ROOT / it["mp4_rel_path"]
        dst = d / it["mp4_rel_path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
    (d / "batch_manifest.json").write_text(json.dumps({"schema_version": "final-eval-manifest-v2", "items": items}, indent=2), encoding="utf-8")
    slug = f"{KAGGLE_USER}/dacn-v033-media-b{idx}"
    (d / "dataset-metadata.json").write_text(
        json.dumps({"title": f"DACN v033 Media Batch {idx}", "id": slug, "licenses": [{"name": "CC0-1.0"}]}, indent=2),
        encoding="utf-8",
    )
    return d


def make_kernel_dir(idx: int, media_slug: str) -> Path:
    kdir = ROOT / "kaggle" / f"v033_eval_b{idx}"
    kdir.mkdir(parents=True, exist_ok=True)
    nb = {
        "cells": [{
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os, sys, subprocess, shutil\n",
                "from pathlib import Path\n",
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics', 'lapx'], check=True)\n",
                "def find_ds(slug):\n",
                "    for p in [Path(f'/kaggle/input/{slug}'), Path(f'/kaggle/input/datasets/{KAGGLE_USER}/{slug}')]:\n",
                "        if p.exists(): return p\n",
                "    raise FileNotFoundError(slug)\n",
                "code_p = find_ds('dacn-v033-eval-code-bundle')\n",
                f"media_p = find_ds('{media_slug.split('/')[1]}')\n",
                "w = Path('/kaggle/working/repo')\n",
                "os.system(f'rm -rf {w} && cp -r {code_p} {w}')\n",
                "os.system(f'cp -r {media_p}/data_raw {w}/')\n",
                "shutil.copy2(media_p / 'batch_manifest.json', w / 'batch_manifest.json')\n",
                "os.chdir(w)\n",
                f"subprocess.run([sys.executable, '-X', 'utf8', '-B', 'scripts/kaggle_final_eval_worker.py', '--confirm-open-locked-cohort', '--manifest', 'batch_manifest.json', '--out-dir', '/kaggle/working/out_b{idx}'], check=True)\n",
                f"shutil.copy2('/kaggle/working/out_b{idx}/all_9_configs_predictions.jsonl', '/kaggle/working/predictions_b{idx}.jsonl')\n",
                f"print('DONE_BATCH_{idx}', len(Path('/kaggle/working/predictions_b{idx}.jsonl').read_text().splitlines()))\n",
            ],
        }],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.10.12"}},
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    nb["cells"][0]["source"][4] = f"    for p in [Path(f'/kaggle/input/{{slug}}'), Path(f'/kaggle/input/datasets/{KAGGLE_USER}/{{slug}}')]:\n"
    (kdir / f"v033_eval_b{idx}.ipynb").write_text(json.dumps(nb, indent=2), encoding="utf-8")
    (kdir / "kernel-metadata.json").write_text(
        json.dumps({
            "id": f"{KAGGLE_USER}/dacn-v033-final-eval-batch-{idx}",
            "title": f"DACN v033 Final Eval Batch {idx}",
            "code_file": f"v033_eval_b{idx}.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [f"{KAGGLE_USER}/dacn-v033-eval-code-bundle", media_slug],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }, indent=2),
        encoding="utf-8",
    )
    return kdir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["upload", "run", "all"], default="all")
    args = ap.parse_args()

    batches = split_batches()
    print("Batch sizes:", [(n, len(items)) for n, items in batches])
    code_dir = stage_code_bundle()
    media_dirs = [(i + 1, n, stage_media_batch(n, items, i + 1)) for i, (n, items) in enumerate(batches)]

    if args.mode in ("upload", "all"):
        print("Uploading code bundle...")
        cmd_upload_dataset(code_dir, KAGGLE_USER, "dacn-v033-eval-code-bundle", "DACN v033 Eval Code Bundle", "v033 locked code bundle")
        print("Code bundle status:", wait_dataset_ready(f"{KAGGLE_USER}/dacn-v033-eval-code-bundle"))
        for idx, _, mdir in media_dirs:
            short_slug = f"dacn-v033-media-b{idx}"
            slug = f"{KAGGLE_USER}/{short_slug}"
            print(f"Uploading {slug}...")
            cmd_upload_dataset(mdir, KAGGLE_USER, short_slug, f"DACN v033 Media Batch {idx}", f"v033 media batch {idx}")
            print(f"{slug} status:", wait_dataset_ready(slug))

    if args.mode in ("run", "all"):
        ledger = []
        out_root = V033_DIR / "kaggle_outputs"
        out_root.mkdir(parents=True, exist_ok=True)
        for idx, _, _ in media_dirs:
            slug = f"{KAGGLE_USER}/dacn-v033-media-b{idx}"
            kdir = make_kernel_dir(idx, slug)
            kid = f"{KAGGLE_USER}/dacn-v033-final-eval-batch-{idx}"
            sub = cmd_submit_kernel(kdir)
            print(f"Submitted {kid}:", sub.get("job", {}).get("status"))
            mon = cmd_monitor(kid, out_root / f"b{idx}", poll_s=20, max_polls=90)
            print(f"Monitored {kid}:", mon)
            ledger.append({"batch": idx, "kernel_id": kid, "submit": sub, "monitor": mon})
        (V033_DIR / "kaggle_job_ledger.json").write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
