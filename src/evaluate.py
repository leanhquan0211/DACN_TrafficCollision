"""Bước 3 - Chấm model trên video.

Chấm điểm từng mẫu (Kaggle, GPU):
    python src/evaluate.py infer --run outputs/motion --clips /tmp/data --device 0
Chọn quy tắc cảnh báo trên validation, khóa lại rồi mới chấm tập test (chỉ tính số, máy nào cũng chạy được):
    python src/evaluate.py score --run outputs/motion
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

from common import SIZE, load_config, make_input, require_kaggle, project_path, summarize

CONFS = [0.01, 0.02, 0.03, 0.05, 0.07] + [round(i / 100, 2) for i in range(10, 96, 5)]
K_OF_N = [(1, 1), (2, 2), (2, 3), (3, 3), (3, 4), (3, 5), (4, 5)]
COOLDOWNS = [0.0, 1.0, 2.0, 5.0, 10.0, 30.0]


def infer(run: Path, clips: Path, device: str, batch: int = 32) -> None:
    """Ghi scores.json: hộp tin cậy nhất tại mỗi mẫu 0,1 giây của clip val và test."""
    import cv2
    from ultralytics import YOLO

    config = load_config(run / "config.yaml")
    mode, size = config["mode"], config.get("size", SIZE)
    model = YOLO(str(run / "weights/best.pt"))
    records = [r for r in json.loads((clips / "clips.json").read_text(encoding="utf-8")) if r["split"] != "train"]
    result = []
    for number, record in enumerate(records, 1):
        files = sorted((clips / "clips" / record["clip_id"]).glob("*.jpg"))
        if len(files) != record["samples"]:
            raise ValueError(f"{record['clip_id']}: có {len(files)} ảnh, cần {record['samples']}")
        frames = [cv2.imread(str(path)) for path in files]
        scores, boxes = [], []
        for start in range(0, len(frames), batch):
            images = [make_input(frames, i, mode) for i in range(start, min(start + batch, len(frames)))]
            for output in model.predict(images, imgsz=size, conf=0.01, device=device, half=True, verbose=False):
                top = int(output.boxes.conf.argmax()) if len(output.boxes) else None
                scores.append(0.0 if top is None else round(float(output.boxes.conf[top]), 4))
                boxes.append(None if top is None else [round(v, 4) for v in output.boxes.xyxyn[top].tolist()])
        result.append(dict(record, scores=scores, boxes=boxes))
        if number % 50 == 0:
            print(f"{run.name}: {number}/{len(records)}", flush=True)
    (run / "scores.json").write_text(json.dumps(result), encoding="utf-8")


def choose_rule(clips: list[dict], metric: str) -> dict:
    """Quy tắc có `metric` cao nhất; bằng điểm thì ưu tiên ít báo nhầm."""
    rules = [dict(conf=c, k=k, n=n, cooldown_s=cd) for c, (k, n), cd in product(CONFS, K_OF_N, COOLDOWNS)]
    measured = [(summarize(clips, rule), rule) for rule in rules]
    return max(measured, key=lambda item: (item[0][metric], -item[0]["fp"]))[1]


def score(run: Path) -> dict:
    clips = json.loads((run / "scores.json").read_text(encoding="utf-8"))
    splits = {name: [c for c in clips if c["split"] == name] for name in sorted({c["split"] for c in clips})}
    report = {}
    for name, metric in (("strict", "f1"), ("legacy", "legacy_f1")):
        rule = choose_rule(splits["val"], metric)
        report[name] = dict(rule=rule, chosen_on="val", results={s: summarize(c, rule) for s, c in splits.items()})
        report[name]["results_window_2s"] = {s: summarize(c, rule, 2.0) for s, c in splits.items()}
    (run / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("infer", "score"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--clips", type=Path)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    run = project_path(args.run)
    if args.step == "infer":
        require_kaggle("Đánh giá hàng loạt")
        infer(run, args.clips, args.device)
        return 0
    for name, part in score(run).items():
        print(f"\n{run.name} | {name} | {part['rule']}")
        for split, m in part["results"].items():
            print(f"  {split:12} F1 {m['f1']:.4f}  P {m['precision']:.4f}  R {m['recall'] or 0:.4f}  "
                  f"F1 cũ {m['legacy_f1']:.4f}  báo/phút {m['alerts_per_minute']:.2f}  "
                  f"clip thường bị báo {m['normal_clips_with_alert']}/{m['normal_clips']}  "
                  f"F1 cửa sổ 2s {part['results_window_2s'][split]['f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
