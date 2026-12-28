"""Bước 4 - Demo một video: vẽ hộp accident, in thời điểm cảnh báo và lưu MP4.

    python src/predict_video.py video.mp4 --weights outputs/a_baseline/weights/best.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import ROOT, AlertRule, load_config, project_path, run_video

RED = (0, 0, 255)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--output", help="Mặc định: outputs/demo/<tên video>.mp4")
    args = parser.parse_args()
    config = load_config(project_path(args.config))
    output = Path(args.output) if args.output else ROOT / "outputs/demo" / f"{Path(args.video).stem}.mp4"
    if output.exists():
        raise SystemExit(f"Đã có {output}. Chọn --output khác.")
    output.parent.mkdir(parents=True, exist_ok=True)

    import cv2
    from ultralytics import YOLO

    model, rule = YOLO(str(project_path(args.weights))), AlertRule(**config["alert"])
    source = cv2.VideoCapture(args.video)
    fps = source.get(cv2.CAP_PROP_FPS) or 25.0
    source.release()
    writer, alerts = None, []
    for time_s, image, boxes in run_video(model, args.video, config["train"]["imgsz"], config["alert"]["conf"]):
        if rule.step(max((b[4] for b in boxes), default=0.0)):
            alerts.append(time_s)
            print(f"CẢNH BÁO tại {time_s:.2f} giây")
        for x1, y1, x2, y2, score in boxes:
            cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), RED, 2)
            cv2.putText(image, f"accident {score:.2f}", (int(x1), max(20, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
        if rule.on:
            cv2.putText(image, "ALERT", (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, RED, 3)
        if writer is None:
            size = (image.shape[1], image.shape[0])
            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if not writer.isOpened():
                raise SystemExit(f"Không ghi được video: {output}")
        writer.write(image)
    writer.release()
    print(f"{len(alerts)} cảnh báo. Đã lưu {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
