"""Bước 1 - Kiểm bộ ảnh trước khi train. Chỉ đọc, không sửa file nào.

    python src/check_data.py --config configs/baseline.yaml
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path

from common import load_config, project_path


def label_error(text: str) -> str | None:
    """Nhãn YOLO hợp lệ: mỗi dòng `0 cx cy w h`, hộp nằm trong ảnh. File rỗng = ảnh âm."""
    for line in text.splitlines():
        try:
            cls, cx, cy, w, h = map(float, line.split())
        except ValueError:
            return f"sai định dạng: {line!r}"
        inside = min(cx - w / 2, cy - h / 2) >= -1e-6 and max(cx + w / 2, cy + h / 2) <= 1 + 1e-6
        if cls != 0 or w <= 0 or h <= 0 or not inside:
            return f"hộp không hợp lệ: {line!r}"
    return None


def check(data: Path) -> tuple[list[str], Counter]:
    """Trả về (danh sách lỗi, số ảnh theo split/nhãn/nguồn)."""
    with (data / "provenance.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    errors, counts, group_split, image_split = [], Counter(), {}, {}
    for row in rows:
        split, name = row["split"], row["export_image"]
        counts[split, row["collision_label"], row["source_dataset"]] += 1
        if not (data / name).is_file():
            errors.append(f"thiếu ảnh {name}")
        label = data / row["export_label"]
        text = label.read_text(encoding="utf-8") if label.is_file() else None
        if text is None:
            errors.append(f"thiếu nhãn {row['export_label']}")
        else:
            problem = label_error(text)
            if problem:
                errors.append(f"{row['export_label']}: {problem}")
            if bool(text.strip()) != (row["collision_label"] == "positive"):
                errors.append(f"{name}: nhãn dương/âm không khớp provenance.csv")
        # Cùng nguồn video hoặc cùng ảnh không được nằm ở hai split.
        for seen, key, what in ((group_split, row["leakage_group"], "nhóm nguồn"),
                                (image_split, row["image_sha256"], "ảnh")):
            if seen.setdefault(key, split) != split:
                errors.append(f"lộ dữ liệu: {what} {key} nằm ở cả {seen[key]} và {split}")
    return errors, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--data", help="Thư mục dataset, thay cho giá trị trong config")
    args = parser.parse_args()
    data = project_path(args.data or load_config(project_path(args.config))["data"])
    errors, counts = check(data)
    print(f"Dataset: {data}")
    for (split, label, source), number in sorted(counts.items()):
        print(f"  {split:5} {label:8} {source:10} {number:5}")
    for split in sorted({key[0] for key in counts}):
        positive = {key[2] for key in counts if key[:2] == (split, "positive")}
        negative = sum(n for key, n in counts.items() if key[:2] == (split, "negative"))
        same = sum(n for key, n in counts.items() if key[:2] == (split, "negative") and key[2] in positive)
        if negative:
            print(f"  {split}: {same}/{negative} ảnh âm cùng nguồn với ảnh dương")
    for error in errors[:20]:
        print("LỖI", error)
    print(f"KẾT QUẢ: {len(errors)} lỗi trên {sum(counts.values())} ảnh")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
