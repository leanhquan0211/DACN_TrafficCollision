"""Bước 1 - Biến clip thành ảnh train và ảnh chấm. Chạy trên Kaggle, không cần GPU.

    python src/prepare_data.py --output /kaggle/working

Đọc data/clips.csv. Mỗi clip va chạm trong tập train/val sinh ra:
  dương  5 ảnh trong 0,5 giây từ lúc va chạm, hộp là vùng va chạm của tác giả ACCIDENT;
  âm     6 ảnh trước va chạm ít nhất 0,5 giây và 5 ảnh sau va chạm ít nhất 1,5 giây.
Mỗi clip bình thường cho tối đa 60 ảnh âm khi train, 16 khi kiểm tra.
Thư mục `near` chứa thêm ảnh âm từ 1,0 đến 0,3 giây trước va chạm: xe đã áp sát nhưng chưa chạm.
Chỉ config có `extra: [near]` mới dùng.
Thêm --synthetic thì xử lý 2.211 clip mô phỏng của ACCIDENT, ghi vào thư mục `synthetic`, không trộn vào `train`.
Ảnh âm lấy cùng cảnh với ảnh dương, nên YOLO phải học khoảnh khắc va chạm chứ không
học kiểu ảnh của từng nguồn. Đây là nhãn suy ra từ mốc va chạm, không phải nhãn vẽ tay.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import io
import json
from pathlib import Path
import random
import urllib.request
import zipfile

from common import HZ, ROOT, SIZE, make_input, require_kaggle, resize

TAD_URL = ("https://drive.usercontent.google.com/download?id=14GNlNcWLzN-sbzvmrMuSbAg_rZZ5yd26"
           "&export=download&confirm=t")
MODES = ("rgb", "motion")
SIMILAR = {"ACCIDENT": 0.92, "TAD": 0.85}  # tương quan nền từ mức này trở lên thì coi là cùng camera
NORMAL_SAMPLES = {"train": 60, "val": 16}  # số ảnh âm lấy từ mỗi clip bình thường
AFTER_S = 8.0   # với clip train, chỉ đọc tới 8 giây sau va chạm


class RemoteFile(io.RawIOBase):
    """Đọc từng đoạn của ZIP trên mạng, để chỉ tải các clip TAD cần dùng."""

    def __init__(self, url: str):
        self.url, self.position = url, 0
        self.size = int(self._range(0, 1)[1].rsplit("/", 1)[1])

    def _range(self, start: int, count: int):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{start + count - 1}"})
        with urllib.request.urlopen(request, timeout=120) as response:
            if response.status != 206:
                raise OSError("Máy chủ không cho đọc từng đoạn")
            return response.read(), response.headers["Content-Range"]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset + (0, self.position, self.size)[whence]
        return self.position

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.position)
        if count <= 0:
            return 0
        body = self._range(self.position, count)[0]
        buffer[:len(body)] = body
        self.position += len(body)
        return len(body)


def sample_video(path, until_s: float | None = None, size: int = SIZE):
    """Đọc video theo PTS thật; trả về (ảnh đã thu nhỏ mỗi 1/HZ giây, thời điểm, PTS mọi frame)."""
    import av
    frames, times, pts = [], [], []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        start = None
        for frame in container.decode(stream):
            seconds = float(frame.pts * stream.time_base) if frame.pts is not None else None
            if seconds is None:
                continue
            start = seconds if start is None else start
            seconds -= start
            pts.append(seconds)
            if seconds + 1e-6 >= len(frames) / HZ:
                image = resize(frame.to_ndarray(format="bgr24"), size)
                while seconds + 1e-6 >= len(frames) / HZ:   # video dưới 10 FPS: lặp lại ảnh gần nhất
                    frames.append(image)
                    times.append(seconds)
            if until_s is not None and seconds > until_s:
                break
    if not frames:
        raise ValueError(f"Không đọc được {path}")
    return frames, times, pts


def choose_samples(times: list[float], impact_s: float | None, seed: str, normal: int = 16) -> tuple[list[int], list[int]]:
    """Trả về (chỉ số mẫu dương, chỉ số mẫu âm)."""
    rng = random.Random(seed)
    every = range(len(times))
    if impact_s is None:
        return [], sorted(rng.sample(every, min(normal, len(times))))
    positive = [i for i in every if impact_s - 1e-6 <= times[i] <= impact_s + 0.5 + 1e-6]
    before = [i for i in every if times[i] <= impact_s - 0.5]
    after = [i for i in every if times[i] >= impact_s + 1.5]
    # Luôn lấy ảnh sát mốc vì khó nhất, phần còn lại lấy ngẫu nhiên.
    near = before[-1:] + before[-6:-5] + after[:1]
    negative = set(near) | set(rng.sample(before, min(4, len(before)))) | set(rng.sample(after, min(4, len(after))))
    return positive, sorted(negative)


def choose_near(times: list[float], impact_s: float | None, negative: list[int]) -> list[int]:
    """Mẫu ngay trước va chạm (1,0 đến 0,3 giây) chưa nằm trong ảnh âm thường."""
    if impact_s is None:
        return []
    return [i for i, t in enumerate(times) if impact_s - 1.0 - 1e-6 <= t <= impact_s - 0.3 + 1e-6 and i not in negative]


def background(frames) -> list[float]:
    """Ảnh nền thu nhỏ của camera (trung vị nhiều thời điểm), đã chuẩn hóa để so tương quan."""
    import cv2
    import numpy as np
    picks = [frames[i] for i in np.linspace(0, len(frames) - 1, 9).astype(int)]
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (32, 18), interpolation=cv2.INTER_AREA) for f in picks]
    flat = np.median(small, axis=0).ravel().astype(float)
    flat -= flat.mean()
    return (flat / (np.linalg.norm(flat) + 1e-9)).round(5).tolist()


def too_similar(records: list[dict]) -> list[dict]:
    """Clip train có nền gần giống một clip val/test: có thể cùng camera hoặc cùng vụ được đăng lại."""
    import numpy as np
    train = [r for r in records if r["split"] == "train"]
    held = [r for r in records if r["split"] != "train"]
    if not train or not held:
        return []
    match = np.array([r["background"] for r in train]) @ np.array([r["background"] for r in held]).T
    return [dict(clip_id=r["clip_id"], like=held[int(row.argmax())]["clip_id"], correlation=round(float(row.max()), 3))
            for r, row in zip(train, match) if row.max() >= SIMILAR[r["dataset"]]]


def yolo_box(row: dict) -> str:
    """Hộp vùng va chạm, nới 1,6 lần vì xe còn di chuyển trong 0,5 giây sau va chạm."""
    x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = max(0.05, (x2 - x1) * 1.6), max(0.05, (y2 - y1) * 1.6)
    x1, x2 = max(0.0, cx - w / 2), min(1.0, cx + w / 2)
    y1, y2 = max(0.0, cy - h / 2), min(1.0, cy + h / 2)
    return f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n"


def jpeg(image, mode: str) -> bytes:
    import cv2
    # motion mang thời gian trong kênh màu, nên phải tắt nén màu 4:2:0.
    options = [cv2.IMWRITE_JPEG_QUALITY, 92]
    if mode == "motion":
        options = [cv2.IMWRITE_JPEG_QUALITY, 94, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                   cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    return cv2.imencode(".jpg", image, options)[1].tobytes()


def process(row: dict, path: str, scratch: str, size: int = SIZE, modes=MODES) -> dict:
    """Xử lý một clip, ghi ra một ZIP tạm trong scratch."""
    import cv2
    cv2.setNumThreads(1)
    training = row["split"] in ("train", "synthetic")
    frame = int(row["impact_frame"]) if row["impact_frame"] else None
    frames, times, pts = sample_video(path, size=size)
    if frame is not None and frame >= len(pts):
        raise ValueError(f"mốc va chạm {frame} vượt quá {len(pts)} frame")
    impact = None if frame is None else pts[frame]
    if training and impact is not None:
        keep = sum(t <= impact + AFTER_S for t in times)
        frames, times = frames[:keep], times[:keep]
    info = dict(clip_id=row["clip_id"], split=row["split"], dataset=row["dataset"], impact_s=impact,
                duration_s=pts[-1], native_frames=len(pts), samples=len(times), positive=0, negative=0, near=0, background=background(frames))
    with zipfile.ZipFile(Path(scratch) / f"{row['clip_id']}.zip", "w", zipfile.ZIP_STORED) as archive:
        if training or row["split"] == "val":
            positive, negative = choose_samples(times, impact, row["clip_id"], NORMAL_SAMPLES.get(row["split"], 16))
            near = choose_near(times, impact, negative) if row["split"] == "train" else []
            info.update(positive=len(positive), negative=len(negative), near=len(near))
            for index in positive + negative + near:
                name = f"{'near' if index in near else row['split']}/{row['clip_id']}_{index:04d}"
                for mode in modes:
                    archive.writestr(f"{mode}/images/{name}.jpg", jpeg(make_input(frames, index, mode), mode))
                    archive.writestr(f"{mode}/labels/{name}.txt", yolo_box(row) if index in positive else "")
        if not training:
            info["times"] = times
            for index, image in enumerate(frames):
                archive.writestr(f"clips/{row['clip_id']}/{index:04d}.jpg", jpeg(image, "rgb"))
    return info


def synthetic_rows() -> tuple[list[dict], dict[str, str]]:
    """Clip mô phỏng CARLA của ACCIDENT: có sẵn mốc và hộp va chạm, chỉ dùng để train."""
    table = next(Path("/kaggle/input").rglob("metadata-synthetic.csv"))
    rows, paths = [], {}
    for r in csv.DictReader(table.open(encoding="utf-8-sig")):
        clip = Path(r["rgb_path"]).stem
        rows.append(dict(clip_id=clip, dataset="ACCIDENT", split="synthetic", impact_frame=r["accident_frame"],
                         **{key: r[key] for key in ("x1", "y1", "x2", "y2")}))
        if (table.parent / r["rgb_path"]).exists():
            paths[clip] = str(table.parent / r["rgb_path"])
    return rows, paths


def locate(rows: list[dict], scratch: Path) -> dict[str, str]:
    """Tìm video trong các dataset Kaggle đã gắn; clip TAD tải từ ZIP công khai của tác giả."""
    found = {}
    for path in Path("/kaggle/input").rglob("*.mp4"):
        if "synthetic" not in str(path):
            found.setdefault(path.stem, str(path))
    tad = [row["clip_id"] for row in rows if row["dataset"] == "TAD" and row["clip_id"] not in found]
    if tad:
        with zipfile.ZipFile(io.BufferedReader(RemoteFile(TAD_URL), 1 << 20)) as archive:
            members = {Path(name).stem: name for name in archive.namelist() if name.endswith(".mp4")}
            for clip in tad:
                target = scratch / f"{clip}.mp4"
                target.write_bytes(archive.read(members[clip]))
                found[clip] = str(target)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=SIZE, help="Cạnh dài của ảnh")
    parser.add_argument("--splits", nargs="+", help="Chỉ xử lý các tập này; mặc định là tất cả")
    parser.add_argument("--modes", nargs="*", default=MODES, choices=MODES)
    parser.add_argument("--synthetic", action="store_true", help="Chỉ xử lý clip mô phỏng")
    parser.add_argument("--limit", type=int, help="Chỉ xử lý N clip mỗi split, để thử nhanh")
    args = parser.parse_args()
    require_kaggle("Chuẩn bị dữ liệu")
    if args.synthetic:
        rows, paths = synthetic_rows()
    else:
        rows = list(csv.DictReader((ROOT / "data/clips.csv").open(encoding="utf-8")))
        rows = [r for r in rows if not args.splits or r["split"] in args.splits]
        boxes = next(Path("/kaggle/input").rglob("metadata-real.csv"))
        boxes = {Path(r["path"]).stem: r for r in csv.DictReader(boxes.open(encoding="utf-8-sig"))}
        for row in rows:
            row.update({key: boxes[row["clip_id"]][key] for key in ("x1", "y1", "x2", "y2")}
                       if row["dataset"] == "ACCIDENT" else {})
    if args.limit:
        seen: dict = {}
        rows = [r for r in rows if seen.setdefault((r["split"], r["dataset"]), []).append(r) or
                len(seen[r["split"], r["dataset"]]) <= args.limit]
    scratch = Path("/tmp/clips")
    scratch.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.synthetic:
        paths = locate(rows, scratch)
    missing = [r["clip_id"] for r in rows if r["clip_id"] not in paths]
    print(f"{len(rows)} clip, thiếu video {len(missing)}: {missing[:10]}", flush=True)

    records, errors = [], []
    archives = {name: zipfile.ZipFile(args.output / f"{name}.zip", "w", zipfile.ZIP_STORED)
                for name in (*args.modes, "clips")}
    with ProcessPoolExecutor(4) as pool:
        jobs = {pool.submit(process, r, paths[r["clip_id"]], str(scratch), args.size, args.modes): r for r in rows if r["clip_id"] in paths}
        for done, job in enumerate(as_completed(jobs), 1):
            clip = jobs[job]["clip_id"]
            try:
                records.append(job.result())
                part = scratch / f"{clip}.zip"
                with zipfile.ZipFile(part) as source:
                    for name in source.namelist():
                        archives[name.split("/", 1)[0]].writestr(name, source.read(name))
                part.unlink()
            except Exception as error:   # một clip hỏng không làm mất cả lượt; được liệt kê ở báo cáo
                errors.append(dict(clip_id=clip, split=jobs[job]["split"], error=repr(error)))
            if done % 100 == 0:
                print(f"{done}/{len(jobs)}", flush=True)
    for archive in archives.values():
        archive.close()
    records.sort(key=lambda r: r["clip_id"])
    similar = too_similar(records)
    for record in records:
        record.pop("background")
    (args.output / "clips.json").write_text(json.dumps(records), encoding="utf-8")
    summary = {split: dict(clips=len(part), positive=sum(r["positive"] for r in part),
                           negative=sum(r["negative"] for r in part),
                           near=sum(r["near"] for r in part), samples=sum(r["samples"] for r in part))
               for split in sorted({r["split"] for r in records})
               for part in [[r for r in records if r["split"] == split]]}
    report = dict(summary=summary, missing=missing, errors=errors, too_similar=similar)
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2)[:6000])
    bad = [m for m in missing + [e["clip_id"] for e in errors]
           if next(r for r in rows if r["clip_id"] == m)["split"] not in ("train", "synthetic")]
    if bad:
        raise SystemExit(f"Thiếu clip chấm điểm, không được bỏ qua: {bad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
