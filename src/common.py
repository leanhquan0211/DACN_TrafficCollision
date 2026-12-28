"""Phần dùng chung: đọc config, quy tắc cảnh báo k/n, chạy video và chấm cảnh báo."""
from __future__ import annotations

from collections import deque
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def project_path(path) -> Path:
    """Đường dẫn tương đối được tính từ thư mục gốc của project."""
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def require_kaggle(task: str) -> None:
    """Quy tắc đồ án: việc nặng (train, đánh giá hàng loạt) chỉ chạy trên Kaggle."""
    if "KAGGLE_KERNEL_RUN_TYPE" not in os.environ:
        raise SystemExit(f"{task} chỉ chạy trên Kaggle. Mở kaggle/train_yolo.ipynb.")


class AlertRule:
    """Bật khi ít nhất k trong n frame gần nhất có hộp accident.

    step() trả về True đúng một lần, tại frame trạng thái chuyển từ tắt sang bật.
    Chỉ nhìn các frame đã qua nên dùng được cho video trực tiếp.
    """

    def __init__(self, conf: float, k: int, n: int):
        if not 0 < conf < 1 or not 1 <= k <= n:
            raise ValueError("Cần 0 < conf < 1 và 1 <= k <= n")
        self.conf, self.k = conf, k
        self.history = deque(maxlen=n)
        self.on = False

    def step(self, score: float) -> bool:
        self.history.append(score > self.conf)
        was_on = self.on
        self.on = len(self.history) == self.history.maxlen and sum(self.history) >= self.k
        return self.on and not was_on


def run_video(model, path, imgsz: int, conf: float):
    """Chạy YOLO tuần tự; trả về (thời điểm giây, ảnh, danh sách hộp) của từng frame."""
    import cv2

    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise ValueError(f"Không mở được video: {path}")
    fps = video.get(cv2.CAP_PROP_FPS) or 25.0
    index = 0
    try:
        while True:
            ok, image = video.read()
            if not ok:
                break
            boxes = model.predict(image, imgsz=imgsz, conf=conf, verbose=False)[0].boxes
            found = [(*xyxy, score) for xyxy, score in zip(boxes.xyxy.tolist(), boxes.conf.tolist())]
            yield index / fps, image, found
            index += 1
    finally:
        video.release()
    if index == 0:
        raise ValueError(f"Video không có frame đọc được: {path}")


def score_video(alerts: list[float], impact_s: float | None, tolerance_s: float) -> dict:
    """Chấm một video. impact_s=None nghĩa là video bình thường.

    Mỗi va chạm chỉ nhận một cảnh báo đúng; mọi cảnh báo khác, kể cả cảnh báo
    bật trước lúc va chạm, đều là báo nhầm.
    """
    hit = None
    if impact_s is not None:
        hit = next((t for t in sorted(alerts) if impact_s <= t <= impact_s + tolerance_s), None)
    return dict(
        tp=int(hit is not None),
        fn=int(impact_s is not None and hit is None),
        fp=len(alerts) - int(hit is not None),
        early=sum(impact_s is not None and t < impact_s for t in alerts),
        delay_s=None if hit is None else hit - impact_s,
    )


def summarize(videos: list[dict]) -> dict:
    """Gộp kết quả score_video (kèm duration_s, is_collision) thành số đo chung."""
    tp, fp, fn = (sum(v[key] for v in videos) for key in ("tp", "fp", "fn"))
    normal = [v for v in videos if not v["is_collision"]]
    hours = sum(v["duration_s"] for v in normal) / 3600
    delays = [v["delay_s"] for v in videos if v["delay_s"] is not None]
    return dict(
        videos=len(videos), collisions=tp + fn, tp=tp, fp=fp, fn=fn,
        early_alerts=sum(v["early"] for v in videos),
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if tp + fn else None,
        mean_delay_s=sum(delays) / len(delays) if delays else None,
        normal_videos=len(normal),
        normal_videos_with_alert=sum(v["fp"] > 0 for v in normal),
        false_alerts_per_hour=sum(v["fp"] for v in normal) / hours if hours else None,
    )
