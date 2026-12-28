"""Bước 2 - Fine-tune YOLO. Chỉ chạy trên Kaggle.

    python src/train.py --config configs/baseline.yaml --data /kaggle/input/...
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import yaml

from common import ROOT, load_config, project_path, require_kaggle


def write_data_yaml(data: Path, target: Path) -> Path:
    """Ghi dataset.yaml với đường dẫn đúng của máy đang chạy."""
    content = dict(path=data.as_posix(), train="images/train", val="images/val", names={0: "accident"})
    if (data / "images/test").is_dir():
        content["test"] = "images/test"
    target.write_text(yaml.safe_dump(content, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return target


def delayed_early_stop(start_epoch: int, patience: int):
    """Tạo callback: không dừng sớm trước start_epoch, sau đó mới bắt đầu đếm patience.

    Chỉ đổi mốc đếm của bộ dừng sớm; best.pt vẫn là epoch tốt nhất của cả quá trình.
    """
    def on_train_epoch_start(trainer):
        if trainer.epoch < start_epoch:
            trainer.stopper.patience = float("inf")
        elif trainer.epoch == start_epoch:
            trainer.stopper.patience = patience
            trainer.stopper.best_epoch = max(trainer.stopper.best_epoch, start_epoch)
    return on_train_epoch_start


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--data", help="Thư mục dataset, thay cho giá trị trong config")
    args = parser.parse_args()
    require_kaggle("Huấn luyện")

    config = load_config(project_path(args.config))
    output = ROOT / "outputs" / config["name"]
    if output.exists():
        raise SystemExit(f"Đã có {output}. Đổi `name` trong config, không ghi đè kết quả cũ.")
    output.mkdir(parents=True)
    shutil.copy2(project_path(args.config), output / "config.yaml")
    data_yaml = write_data_yaml(project_path(args.data or config["data"]), output / "dataset.yaml")

    from ultralytics import YOLO

    model = YOLO(config["weights"])
    model.add_callback("on_train_epoch_start", delayed_early_stop(**config["early_stop"]))
    model.train(data=str(data_yaml), project=str(output.parent), name=output.name, exist_ok=True,
                device=0, deterministic=True, patience=0, **config["train"])
    print(f"Xong: {output / 'weights/best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
