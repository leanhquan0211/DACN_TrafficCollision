"""Bước 2 - Fine-tune YOLO. Chỉ chạy trên Kaggle.

    python src/train.py --config configs/motion.yaml --data /tmp/data/motion --device 0
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import yaml

from common import ROOT, SIZE, load_config, project_path, require_kaggle


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", type=Path, required=True, help="Thư mục có images/ và labels/")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    require_kaggle("Huấn luyện")

    config = load_config(project_path(args.config))
    run = args.output / config["name"]
    if run.exists():
        raise SystemExit(f"Đã có {run}. Đổi `name` trong config, không ghi đè kết quả cũ.")
    run.mkdir(parents=True)
    shutil.copy2(project_path(args.config), run / "config.yaml")
    data = run / "dataset.yaml"
    folders = [f"images/{name}" for name in config.get("folders", ["train", *config.get("extra", [])])]
    data.write_text(yaml.safe_dump(dict(path=str(args.data.resolve()), train=folders, val="images/val",
                                        names={0: "accident"}), sort_keys=False), encoding="utf-8")

    from ultralytics import YOLO

    model = YOLO(config["weights"])
    model.train(data=str(data), project=str(args.output.resolve()), name=run.name, exist_ok=True,
                device=args.device, imgsz=config.get("size", SIZE), **config["train"])
    print(f"Xong: {run / 'weights/best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
