"""Regression & readiness tests for Phase B E4 splits and isolated extraction worker."""
from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN_DIR = ROOT / "outputs/research_planning/v036_parity_and_e4_preparation/manifests"


def test_e4_splits_are_strictly_disjoint_at_video_and_group_level() -> None:
    tr = json.loads((MAN_DIR / "e4_training.json").read_text(encoding="utf-8"))
    va = json.loads((MAN_DIR / "e4_validation.json").read_text(encoding="utf-8"))
    te = json.loads((MAN_DIR / "e4_new_independent_test.json").read_text(encoding="utf-8"))
    ex = json.loads((MAN_DIR / "e4_protected_excluded.json").read_text(encoding="utf-8"))

    tr_v = {x["video_id"] for x in tr["positives_accident"] + tr["negatives_tad"]}
    va_v = {x["video_id"] for x in va["positives_accident"] + va["negatives_tad"]}
    te_v = {x["video_id"] for x in te["positives_accident"] + te["negatives_tad"]}
    ex_v = {x["video_id"] for x in ex["items"]}
    assert not (tr_v & va_v)
    assert not (tr_v & te_v)
    assert not (va_v & te_v)
    assert not ((tr_v | va_v | te_v) & ex_v)

    tr_g = {x["source_group"] for x in tr["positives_accident"]}
    va_g = {x["source_group"] for x in va["positives_accident"]}
    te_g = {x["source_group"] for x in te["positives_accident"]}
    assert not (tr_g & va_g)
    assert not (tr_g & te_g)
    assert not (va_g & te_g)


def test_e4_extraction_worker_isolated_dependency_closure() -> None:
    src_text = (ROOT / "scripts/kaggle_extract_b2_batch.py").read_text(encoding="utf-8")
    deps = {
        n.module
        for n in ast.walk(ast.parse(src_text))
        if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith(("src.", "scripts."))
    }
    assert deps == {"src.motion_features", "src.pseudo_label_pairs"}, f"Unexpected deps: {deps}"

    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "e4_work"
        (work / "scripts").mkdir(parents=True)
        shutil.copytree(ROOT / "src", work / "src")
        shutil.copytree(ROOT / "configs", work / "configs")
        shutil.copy2(ROOT / "yolov8n.pt", work / "yolov8n.pt")
        shutil.copy2(ROOT / "scripts/kaggle_extract_b2_batch.py", work / "scripts/kaggle_extract_b2_batch.py")
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", str(work / "scripts/kaggle_extract_b2_batch.py"), "--help"],
            cwd=str(work),
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
