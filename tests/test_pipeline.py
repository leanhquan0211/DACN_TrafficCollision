"""Kiểm phần logic, không cần GPU: python -m unittest discover -s tests"""
import csv
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import check_data
import common
import train


class AlertRuleTest(unittest.TestCase):
    def fire(self, scores, **rule):
        rule = common.AlertRule(**{**dict(conf=0.5, k=3, n=5), **rule})
        return [i for i, score in enumerate(scores) if rule.step(score)]

    def test_fires_once_when_k_of_n_reached(self):
        self.assertEqual(self.fire([0, 0, 0.9, 0.9, 0.9, 0.9, 0.9]), [4])

    def test_waits_for_full_window(self):
        self.assertEqual(self.fire([0.9] * 4), [])
        self.assertEqual(self.fire([0.9] * 5), [4])

    def test_single_frame_noise_is_ignored(self):
        self.assertEqual(self.fire([0, 0.9, 0, 0, 0, 0.9, 0, 0, 0, 0]), [])

    def test_can_fire_again_after_turning_off(self):
        self.assertEqual(self.fire([0.9] * 5 + [0] * 5 + [0.9] * 3), [4, 12])

    def test_rejects_invalid_parameters(self):
        for bad in (dict(k=6), dict(k=0), dict(conf=0)):
            with self.assertRaises(ValueError):
                self.fire([], **bad)


class ScoreTest(unittest.TestCase):
    def test_alert_in_window_is_true_positive(self):
        result = common.score_video([10.2], 10.0, 0.5)
        self.assertEqual((result["tp"], result["fp"], result["fn"], result["early"]), (1, 0, 0, 0))
        self.assertAlmostEqual(result["delay_s"], 0.2)

    def test_early_late_and_duplicate_alerts_are_false(self):
        early = common.score_video([9.9], 10.0, 0.5)
        self.assertEqual((early["tp"], early["fp"], early["fn"], early["early"]), (0, 1, 1, 1))
        self.assertEqual(common.score_video([10.6], 10.0, 0.5)["tp"], 0)
        double = common.score_video([10.1, 10.4], 10.0, 0.5)
        self.assertEqual((double["tp"], double["fp"]), (1, 1))

    def test_summary(self):
        rows = [dict(common.score_video([10.2], 10.0, 0.5), duration_s=20, is_collision=True),
                dict(common.score_video([], 10.0, 0.5), duration_s=20, is_collision=True),
                dict(common.score_video([3.0], None, 0.5), duration_s=1800, is_collision=False)]
        total = common.summarize(rows)
        self.assertEqual((total["tp"], total["fp"], total["fn"]), (1, 1, 1))
        self.assertAlmostEqual(total["f1"], 0.5)
        self.assertAlmostEqual(total["false_alerts_per_hour"], 2.0)
        self.assertEqual(total["normal_videos_with_alert"], 1)

    def test_only_normal_videos_has_no_recall(self):
        total = common.summarize([dict(common.score_video([], None, 0.5), duration_s=60, is_collision=False)])
        self.assertIsNone(total["recall"])
        self.assertEqual(total["false_alerts_per_hour"], 0)


class CheckDataTest(unittest.TestCase):
    fields = ["split", "export_image", "export_label", "collision_label", "source_dataset",
              "leakage_group", "image_sha256"]

    def build(self, folder, rows):
        data = Path(folder)
        with (data / "provenance.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, self.fields)
            writer.writeheader()
            for i, (split, group, digest, label) in enumerate(rows):
                row = dict(split=split, export_image=f"images/{split}/{i}.png", export_label=f"labels/{split}/{i}.txt",
                           collision_label="positive" if label else "negative", source_dataset="X",
                           leakage_group=group, image_sha256=digest)
                for key, body in (("export_image", "x"), ("export_label", label)):
                    (data / row[key]).parent.mkdir(parents=True, exist_ok=True)
                    (data / row[key]).write_text(body, encoding="utf-8")
                writer.writerow(row)
        return check_data.check(data)[0]

    def test_valid_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.build(folder, [("train", "a", "1", "0 .5 .5 .2 .2"), ("val", "b", "2", "")]), [])

    def test_detects_leakage_and_duplicate_image(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(len(self.build(folder, [("train", "a", "1", ""), ("val", "a", "1", "")])), 2)

    def test_detects_bad_boxes(self):
        for bad in ("0 .5 .5 .2", "1 .5 .5 .2 .2", "0 .95 .5 .2 .2", "0 .5 .5 0 .2"):
            self.assertIsNotNone(check_data.label_error(bad), bad)


class TrainTest(unittest.TestCase):
    def stop_epoch(self, fitness):
        """Chạy đúng thứ tự của trainer Ultralytics với bộ dừng sớm thật."""
        from ultralytics.utils.torch_utils import EarlyStopping
        trainer = SimpleNamespace(epoch=0, stopper=EarlyStopping(patience=0))
        callback = train.delayed_early_stop(start_epoch=20, patience=10)
        for trainer.epoch, value in enumerate(fitness):
            callback(trainer)
            if trainer.stopper(trainer.epoch + 1, value):
                return trainer.epoch + 1
        return None

    def test_early_stop_only_counts_after_epoch_20(self):
        self.assertEqual(self.stop_epoch([0.5] + [0.1] * 60), 30)
        self.assertIsNone(self.stop_epoch([i / 100 for i in range(1, 61)]))
        self.assertEqual(self.stop_epoch([0.1] * 24 + [0.5] + [0.1] * 40), 35)

    def test_config_keys_are_valid_for_ultralytics(self):
        from ultralytics.cfg import get_cfg
        config = common.load_config(ROOT / "configs/baseline.yaml")
        get_cfg(overrides=dict(config["train"], patience=0, deterministic=True))
        common.AlertRule(**config["alert"])
        train.delayed_early_stop(**config["early_stop"])

    def test_refuses_to_train_outside_kaggle(self):
        with mock.patch.dict(os.environ, clear=False), mock.patch.object(sys, "argv", ["train.py"]):
            os.environ.pop("KAGGLE_KERNEL_RUN_TYPE", None)
            with self.assertRaises(SystemExit):
                train.main()


class VideoTest(unittest.TestCase):
    def test_video_reader_with_fake_model(self):
        import cv2
        import numpy as np
        boxes = SimpleNamespace(xyxy=np.array([[1., 2., 3., 4.]]), conf=np.array([0.9]))
        model = SimpleNamespace(predict=lambda *a, **k: [SimpleNamespace(boxes=boxes)])
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "clip.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
            for _ in range(6):
                writer.write(np.zeros((48, 64, 3), np.uint8))
            writer.release()
            frames = list(common.run_video(model, path, 64, 0.5))
        self.assertEqual(len(frames), 6)
        self.assertAlmostEqual(frames[5][0], 0.5)
        self.assertEqual(frames[0][2], [(1.0, 2.0, 3.0, 4.0, 0.9)])


if __name__ == "__main__":
    unittest.main()
