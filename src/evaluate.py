"""Bước 3 - Đánh giá model đã train. Chỉ chạy trên Kaggle.

Trên ảnh:
    python src/evaluate.py images --run outputs/a_baseline --data /kaggle/input/...

Trên video (CSV gồm hai cột `path,impact_s`; để trống impact_s nếu video bình thường):
    python src/evaluate.py videos --run outputs/a_baseline --videos videos.csv
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from common import (AlertRule, load_config, project_path, require_kaggle, run_video,
                    score_video, summarize)
from train import write_data_yaml


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate_images(model, config: dict, run: Path, data: Path, split: str) -> dict:
    """mAP/Precision/Recall, kèm tỉ lệ ảnh âm bị báo nhầm theo từng nguồn."""
    imgsz = config["train"]["imgsz"]
    box = model.val(data=str(write_data_yaml(data, run / f"dataset_{split}.yaml")), split=split, imgsz=imgsz).box
    total, wrong = Counter(), Counter()
    for row in read_csv(data / "provenance.csv"):
        if row["split"] == split and row["collision_label"] == "negative":
            result = model.predict(str(data / row["export_image"]), imgsz=imgsz,
                                   conf=config["alert"]["conf"], verbose=False)[0]
            total[row["source_dataset"]] += 1
            wrong[row["source_dataset"]] += len(result.boxes) > 0
    return dict(split=split, map50=float(box.map50), map50_95=float(box.map),
                precision=float(box.mp), recall=float(box.mr),
                negative_images={source: dict(total=total[source], false_alarm=wrong[source]) for source in total})


def evaluate_videos(model, config: dict, videos: Path) -> dict:
    """Chạy quy tắc cảnh báo trên từng video rồi chấm theo thời điểm va chạm."""
    alert, results = config["alert"], []
    for row in read_csv(videos):
        path = Path(row["path"]) if Path(row["path"]).is_absolute() else videos.parent / row["path"]
        impact = float(row["impact_s"]) if row["impact_s"].strip() else None
        rule, alerts, last = AlertRule(**alert), [], 0.0
        for time_s, _, boxes in run_video(model, path, config["train"]["imgsz"], alert["conf"]):
            last = time_s
            if rule.step(max((b[4] for b in boxes), default=0.0)):
                alerts.append(time_s)
        results.append(dict(path=row["path"], impact_s=impact, is_collision=impact is not None,
                            duration_s=last, alerts_s=alerts,
                            **score_video(alerts, impact, config["tolerance_s"])))
    return dict(summary=summarize(results), videos=results)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("images", "videos"))
    parser.add_argument("--run", required=True, help="Thư mục kết quả train, có config.yaml và weights/best.pt")
    parser.add_argument("--data", help="Thư mục dataset, dùng cho images")
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--videos", help="File CSV path,impact_s, dùng cho videos")
    args = parser.parse_args()
    if args.mode == "videos" and not args.videos:
        parser.error("videos cần --videos")
    require_kaggle("Đánh giá")

    run = project_path(args.run)
    config = load_config(run / "config.yaml")
    target = run / (f"images_{args.split}.json" if args.mode == "images" else f"videos_{Path(args.videos).stem}.json")
    if target.exists():
        raise SystemExit(f"Đã có {target}, không ghi đè.")

    from ultralytics import YOLO

    model = YOLO(str(run / "weights/best.pt"))
    if args.mode == "images":
        report = evaluate_images(model, config, run, project_path(args.data or config["data"]), args.split)
    else:
        report = evaluate_videos(model, config, Path(args.videos).resolve())
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report.get("summary", report), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
