"""Bước 5 - Chạy cả luồng trên một video: YOLO báo động → cắt clip ngắn → VLM xác minh → cảnh báo hoặc lưu log.

    python src/predict_video.py video.mp4 --run outputs/duo --verify
Bỏ --verify thì chỉ chạy YOLO và quy tắc k/n, không cần GPU lớn.

Kết quả nằm trong outputs/demo/<tên video>/:
    video.mp4      video đã vẽ hộp và chữ báo
    events.jsonl   mỗi dòng một báo động; sent=true là đã cảnh báo, false là chỉ lưu log
    clip_*.mp4     đoạn ngắn VLM đã xem, để người kiểm tra xem lại (chỉ có khi dùng --verify)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluate import fuse_sample
from common import HZ, ROOT, SIZE, STEPS, AlertRule, load_config, make_input, project_path, resize

RED, GRAY = (0, 0, 255), (160, 160, 160)
KEEP = 40           # số mẫu gần nhất giữ trong bộ nhớ (4 giây), đủ để cắt clip


def save_clip(path: Path, frames) -> None:
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), HZ, frames[0].shape[1::-1])
    for frame in frames:
        writer.write(frame)
    writer.release()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--run", required=True, help="Thư mục có config.yaml, report.json và weights/best.pt (hoặc `members` trỏ tới các model nằm cạnh nó)")
    parser.add_argument("--verify", action="store_true", help="Hỏi VLM trước khi cảnh báo (cần GPU khoảng 12 GB)")
    parser.add_argument("--output", help="Thư mục kết quả, mặc định outputs/demo/<tên video>")
    args = parser.parse_args()
    run = project_path(args.run)
    config = load_config(run / "config.yaml")
    mode, size = config["mode"], config.get("size", SIZE)
    output = Path(args.output) if args.output else ROOT / "outputs/demo" / Path(args.video).stem
    if output.exists():
        raise SystemExit(f"Đã có {output}. Chọn --output khác.")

    import cv2
    from ultralytics import YOLO
    import verify

    # Có VLM thì thời gian nghỉ tính từ lần cảnh báo đã gửi, nên YOLO không tự nghỉ.
    rule = AlertRule(**(verify.yolo_rule(run) if args.verify else json.loads((run / "report.json").read_text(encoding="utf-8"))["strict"]["rule"]))
    weak_rule = AlertRule(**dict(verify.yolo_rule(run), conf=verify.RULE["weak_conf"])) if args.verify else None
    reviewer = None
    if args.verify:
        try:
            reviewer = verify.Reviewer(verify.Verifier())
        except Exception as error:                    # không nạp được VLM thì mọi báo động đều gửi
            print(f"Không nạp được VLM: {error}")
            reviewer = verify.Reviewer(None)
    offsets = verify.VIEWS[verify.VIEW]["offsets"]
    before, after = round(-min(offsets) * HZ), round(max(offsets) * HZ)

    models = [YOLO(str(folder / "weights/best.pt")) for folder in [run.parent / name for name in config.get("members", [])] or [run]]
    source = cv2.VideoCapture(args.video)
    fps = source.get(cv2.CAP_PROP_FPS) or 25.0
    output.mkdir(parents=True)
    log = open(output / "events.jsonl", "w", encoding="utf-8")
    recent, waiting, events = [], [], []              # waiting: báo động đang chờ đủ hình phía sau
    writer, box, index, samples, notice = None, None, 0, 0, None

    def finish(alert: dict, now: float) -> None:
        """Đã đủ hình quanh báo động: xác minh, ghi log, cảnh báo nếu cần."""
        nonlocal notice
        place = alert["sample"] - (samples - len(recent))
        if reviewer:
            event = reviewer.review(alert["time_s"], recent, place, alert["box"], alert["weak"])
            if event is None:
                return
        else:
            event = dict(time_s=round(alert["time_s"], 3), box=[round(v, 4) for v in alert["box"]], vlm=None, decision="not_verified", sent=True)
        event["decided_s"] = round(now, 3)
        if reviewer:
            event["clip"] = f"clip_{alert['time_s']:07.2f}.mp4"
            save_clip(output / event["clip"], recent[max(0, place - before):place + after + 1])
        log.write(json.dumps(event) + "\n")
        log.flush()
        events.append(event)
        notice = (now, "ALERT", RED) if event["sent"] else (now, "LOG ONLY", GRAY)
        print(f"{'CẢNH BÁO' if event['sent'] else 'Lưu log '} | va chạm tại {event['time_s']:.2f} giây, vị trí {event['box']}, "
              f"kết luận {event['decision']}, P(có) = {event['vlm']}{', nghi ngờ yếu' if event.get('weak') else ''}")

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
            recent = recent[-KEEP:]
            picture, found = make_input(recent[-(max(STEPS) + 1):], min(len(recent), max(STEPS) + 1) - 1, mode), []
            for model in models:
                boxes = model.predict(picture, imgsz=size, conf=0.01, verbose=False)[0].boxes
                top = int(boxes.conf.argmax()) if len(boxes) else None
                found.append((0.0, None) if top is None else (float(boxes.conf[top]), boxes.xyxyn[top].tolist()))
            score, place = fuse_sample(found)
            box = (*place, score) if place and score > rule.conf else None
            place = place or [0.0, 0.0, 1.0, 1.0]
            strong, weak = rule.step(time_s, score), bool(weak_rule and weak_rule.step(time_s, score))
            if strong or weak:
                waiting.append(dict(time_s=time_s, sample=samples - 1, box=place, weak=not strong))
            while waiting and (not reviewer or samples - 1 >= waiting[0]["sample"] + after):
                finish(waiting.pop(0), time_s)
        if box:
            h, w = image.shape[:2]
            x1, y1, x2, y2 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
            cv2.rectangle(image, (x1, y1), (x2, y2), RED, 2)
            cv2.putText(image, f"accident {box[4]:.2f}", (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2)
        if notice and time_s - notice[0] < 2:
            cv2.putText(image, notice[1], (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, notice[2], 3)
        if writer is None:
            writer = cv2.VideoWriter(str(output / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, image.shape[1::-1])
        writer.write(image)
    source.release()
    if writer is None:
        raise SystemExit(f"Không đọc được video: {args.video}")
    for alert in waiting:                             # hết video, dùng hình đang có
        finish(alert, index / fps)
    writer.release()
    log.close()
    print(f"{sum(e['sent'] for e in events)} cảnh báo, {sum(not e['sent'] for e in events)} bản ghi log. Đã lưu {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
