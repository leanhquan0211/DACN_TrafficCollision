"""Bước 4 - Demo một video: vẽ hộp accident, in thời điểm cảnh báo và lưu MP4.

    python src/predict_video.py video.mp4 --run outputs/motion
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import HZ, ROOT, SIZE, STEPS, AlertRule, load_config, make_input, project_path, resize

RED = (0, 0, 255)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--run", required=True, help="Thư mục có config.yaml, report.json và weights/best.pt")
    parser.add_argument("--output", help="Mặc định: outputs/demo/<tên video>.mp4")
    args = parser.parse_args()
    run = project_path(args.run)
    config = load_config(run / "config.yaml")
    mode, size = config["mode"], config.get("size", SIZE)
    rule = AlertRule(**json.loads((run / "report.json").read_text(encoding="utf-8"))["strict"]["rule"])
    output = Path(args.output) if args.output else ROOT / "outputs/demo" / f"{Path(args.video).stem}.mp4"
    if output.exists():
        raise SystemExit(f"Đã có {output}. Chọn --output khác.")
    output.parent.mkdir(parents=True, exist_ok=True)

    import cv2
    from ultralytics import YOLO

    model = YOLO(str(run / "weights/best.pt"))
    source = cv2.VideoCapture(args.video)
    fps = source.get(cv2.CAP_PROP_FPS) or 25.0
    writer, recent, alerts, box, index, samples = None, [], [], None, 0, 0
    while True:
        ok, image = source.read()
        if not ok:
            break
        time_s = index / fps
        index += 1
        if time_s + 1e-6 >= samples / HZ:
            small = resize(image, size)
            while time_s + 1e-6 >= samples / HZ:
                recent.append(small)
                samples += 1
            recent = recent[-(max(STEPS) + 1):]
            found = model.predict(make_input(recent, len(recent) - 1, mode), imgsz=size, conf=0.01, verbose=False)[0].boxes
            box, score = None, 0.0
            if len(found):
                top = int(found.conf.argmax())
                score = float(found.conf[top])
                h, w = image.shape[:2]
                x1, y1, x2, y2 = found.xyxyn[top].tolist()
                box = (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h), score) if score > rule.conf else None
            if rule.step(time_s, score):
                alerts.append(time_s)
                print(f"CẢNH BÁO tại {time_s:.2f} giây")
        if box:
            cv2.rectangle(image, box[:2], box[2:4], RED, 2)
            cv2.putText(image, f"accident {box[4]:.2f}", (box[0], max(20, box[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
        if alerts and time_s - alerts[-1] < 2:
            cv2.putText(image, "ALERT", (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, RED, 3)
        if writer is None:
            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, image.shape[1::-1])
        writer.write(image)
    source.release()
    if writer is None:
        raise SystemExit(f"Không đọc được video: {args.video}")
    writer.release()
    print(f"{len(alerts)} cảnh báo. Đã lưu {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
