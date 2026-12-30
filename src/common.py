"""Phần dùng chung: lấy mẫu video, ghép ảnh chuyển động, quy tắc cảnh báo, cách chấm."""
from __future__ import annotations

from collections import deque
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
HZ = 10             # số ảnh lấy từ mỗi giây video
SIZE = 640          # cạnh dài mặc định của ảnh đưa vào YOLO; config có thể đổi bằng `size`
STEPS = (0, 2, 4)   # ảnh chuyển động = xám tại t, t-0,2 giây, t-0,4 giây
WINDOW_S = 0.5      # cảnh báo đúng nằm trong [lúc va chạm, +0,5 giây]


def load_config(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def project_path(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def require_kaggle(task: str) -> None:
    """Quy tắc đồ án: việc nặng (giải mã, train, đánh giá hàng loạt) chỉ chạy trên Kaggle."""
    if "KAGGLE_KERNEL_RUN_TYPE" not in os.environ:
        raise SystemExit(f"{task} chỉ chạy trên Kaggle, xem README.md.")


def resize(image, size: int = SIZE):
    """Đổi cỡ để cạnh dài bằng `size`, giữ tỉ lệ."""
    import cv2
    h, w = image.shape[:2]
    scale = size / max(h, w)
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def make_input(frames, index: int, mode: str):
    """Tạo ảnh đầu vào tại mẫu `index`.

    rgb:    ảnh màu bình thường.
    motion: ba ảnh xám ở ba thời điểm xếp vào ba kênh. Vật đứng yên có màu xám,
            vật đang chuyển động để lại viền màu, nên YOLO thấy được chuyển động.
    """
    import cv2
    import numpy as np
    if mode == "rgb":
        return frames[index]
    if mode != "motion":
        raise ValueError(f"mode không hợp lệ: {mode}")
    return np.dstack([cv2.cvtColor(frames[max(0, index - step)], cv2.COLOR_BGR2GRAY) for step in STEPS])


class AlertRule:
    """Bật khi ít nhất k trong n mẫu gần nhất có điểm vượt conf.

    step() trả về True tại lúc chuyển từ tắt sang bật, trừ khi vừa báo trong
    cooldown_s giây. Chỉ dùng dữ liệu đã qua nên chạy được trên video trực tiếp.
    """

    def __init__(self, conf: float, k: int, n: int, cooldown_s: float = 0.0):
        if not 0 < conf < 1 or not 1 <= k <= n or cooldown_s < 0:
            raise ValueError("Cần 0 < conf < 1, 1 <= k <= n và cooldown_s >= 0")
        self.conf, self.k, self.cooldown_s = conf, k, cooldown_s
        self.history = deque(maxlen=n)
        self.on, self.last = False, float("-inf")

    def step(self, time_s: float, score: float) -> bool:
        self.history.append(score > self.conf)
        was_on, self.on = self.on, sum(self.history) >= self.k
        if self.on and not was_on and time_s - self.last >= self.cooldown_s:
            self.last = time_s
            return True
        return False


def alerts_of(times, scores, rule: dict) -> list[float]:
    alert = AlertRule(**rule)
    return [t for t, s in zip(times, scores) if alert.step(t, s)]


def score_clip(alerts: list[float], impact_s: float | None, window_s: float = WINDOW_S) -> dict:
    """Chấm một clip; impact_s=None là clip bình thường. Mỗi va chạm nhận tối đa một TP.

    fp         mọi cảnh báo không phải TP (thước đo chặt, dùng làm chuẩn chính).
    legacy_fp  chỉ tính cảnh báo trên clip bình thường và cảnh báo lặp trong cửa sổ.
               Đây là thước đo của giai đoạn trước, giữ lại để so với 56,76%.
    """
    if impact_s is None:
        return dict(tp=0, fn=0, fp=len(alerts), legacy_fp=len(alerts), delay_s=None)
    inside = [t for t in alerts if impact_s - 1e-6 <= t <= impact_s + window_s + 1e-6]
    tp = int(bool(inside))
    return dict(tp=tp, fn=1 - tp, fp=len(alerts) - tp, legacy_fp=max(0, len(inside) - 1),
                delay_s=inside[0] - impact_s if inside else None)


def f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0


def summarize(clips: list[dict], rule: dict, window_s: float = WINDOW_S, alerts=None) -> dict:
    """clips: dict(times, scores, impact_s, duration_s). `alerts` thay được cách sinh cảnh báo."""
    total = dict(tp=0, fp=0, fn=0, legacy_fp=0)
    delays, normal_alerts, normal_s, normal_hit, normal, seconds, alerts_all = [], 0, 0.0, 0, 0, 0.0, 0
    for clip in clips:
        fired = alerts(clip, rule) if alerts else alerts_of(clip["times"], clip["scores"], rule)
        result = score_clip(fired, clip["impact_s"], window_s)
        for key in total:
            total[key] += result[key]
        if result["delay_s"] is not None:
            delays.append(result["delay_s"])
        seconds += clip["duration_s"]
        alerts_all += len(fired)
        if clip["impact_s"] is None:
            normal += 1
            normal_alerts += len(fired)
            normal_hit += bool(fired)
            normal_s += clip["duration_s"]
    tp, fp, fn = total["tp"], total["fp"], total["fn"]
    return dict(clips=len(clips), collisions=tp + fn, tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else 0.0, recall=tp / (tp + fn) if tp + fn else None,
                f1=f1(tp, fp, fn), legacy_fp=total["legacy_fp"], legacy_f1=f1(tp, total["legacy_fp"], fn),
                alerts_per_minute=60 * alerts_all / seconds if seconds else None,
                mean_delay_s=sum(delays) / len(delays) if delays else None,
                normal_clips=normal, normal_clips_with_alert=normal_hit,
                false_alerts_per_normal_hour=3600 * normal_alerts / normal_s if normal_s else None)
