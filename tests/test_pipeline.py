"""Kiểm phần logic, không cần GPU: python -m unittest discover -s tests"""
import csv
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common
import evaluate
import prepare_data
import train
import verify

TIMES = [i / 10 for i in range(100)]


def clip(alert_at=(), impact=None, seconds=10.0):
    """Clip giả có điểm cao đúng tại các thời điểm cho trước."""
    count = int(seconds * 10)
    times = [i / 10 for i in range(count)]
    return dict(times=times, scores=[0.9 if round(t, 1) in alert_at else 0.0 for t in times],
                impact_s=impact, duration_s=seconds)


RULE = dict(conf=0.5, k=1, n=1, cooldown_s=0.0)


class AlertRuleTest(unittest.TestCase):
    def fire(self, scores, **rule):
        return common.alerts_of(range(len(scores)), scores, dict(RULE, **rule))

    def test_fires_once_per_rise(self):
        self.assertEqual(self.fire([0, .9, .9, 0, .9]), [1, 4])

    def test_k_of_n_ignores_single_noise(self):
        self.assertEqual(self.fire([.9, 0, 0, .9, 0, .9, .9], k=3, n=4), [6])

    def test_cooldown(self):
        self.assertEqual(self.fire([.9, 0, .9, 0, 0, .9], cooldown_s=4), [0, 5])

    def test_invalid(self):
        for bad in (dict(k=2), dict(conf=0), dict(cooldown_s=-1)):
            with self.assertRaises(ValueError):
                self.fire([], **bad)


class ScoreTest(unittest.TestCase):
    def test_strict_and_legacy_differ_on_alerts_outside_window(self):
        result = common.summarize([clip((2.0, 5.1, 5.4, 8.0), impact=5.0)], RULE)
        self.assertEqual((result["tp"], result["fp"], result["fn"], result["legacy_fp"]), (1, 3, 0, 1))
        self.assertAlmostEqual(result["mean_delay_s"], 0.1)

    def test_early_alert_is_not_a_hit(self):
        result = common.summarize([clip((4.9,), impact=5.0)], RULE)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (0, 1, 1))

    def test_normal_clip(self):
        result = common.summarize([clip((1.0, 3.0), seconds=60.0)], RULE)
        self.assertEqual((result["fp"], result["legacy_fp"], result["normal_clips_with_alert"]), (2, 2, 1))
        self.assertAlmostEqual(result["false_alerts_per_normal_hour"], 120)

    def test_fusion_averages_scores_and_keeps_surest_box(self):
        a, b = (dict(clip_id="x", scores=s, boxes=o) for s, o in (([.2, .9], [None, [0, 0, 1, 1]]), ([.6, .1], [[0, 0, .5, .5], None])))
        merged = evaluate.fuse_clips([[a], [b]])[0]
        self.assertEqual((merged["scores"], merged["boxes"]), ([.4, .5], [[0, 0, .5, .5], [0, 0, 1, 1]]))
        with self.assertRaises(ValueError):
            evaluate.fuse_clips([[a], [dict(b, clip_id="y")]])

    def test_steady_rule_ignores_a_lucky_peak(self):
        hit = lambda score: dict(clip(impact=5.0), scores=[score if t == 5.1 or t == 5.2 else 0.0 for t in clip()["times"]])
        noise = lambda score: dict(clip(seconds=30.0), scores=[score if 9 < i < 13 else 0.0 for i in range(300)])
        rule, steady = evaluate.steady_rule([hit(.605), noise(.305)])
        self.assertTrue(.35 <= rule["conf"] <= .55 and steady == 1.0)

    def test_rule_is_chosen_for_requested_metric(self):
        clips = [clip((5.1,), impact=5.0), clip(seconds=30.0)]
        self.assertEqual(common.summarize(clips, evaluate.choose_rule(clips, "f1"))["f1"], 1.0)


class InputTest(unittest.TestCase):
    def test_motion_channels_are_three_moments(self):
        frames = [np.full((4, 6, 3), v, np.uint8) for v in (10, 20, 30, 40, 50)]
        image = common.make_input(frames, 4, "motion")
        self.assertEqual((image.shape, image[0, 0].tolist()), ((4, 6, 3), [50, 30, 10]))
        self.assertEqual(common.make_input(frames, 1, "motion")[0, 0].tolist(), [20, 10, 10])
        self.assertIs(common.make_input(frames, 2, "rgb"), frames[2])

    def test_resize_keeps_ratio(self):
        self.assertEqual(common.resize(np.zeros((720, 1280, 3), np.uint8)).shape, (360, 640, 3))
        self.assertEqual(common.resize(np.zeros((720, 1280, 3), np.uint8), 960).shape, (540, 960, 3))


class PrepareTest(unittest.TestCase):
    def test_samples_respect_time_gaps(self):
        positive, negative = prepare_data.choose_samples(TIMES, 5.0, "a")
        self.assertEqual([TIMES[i] for i in positive], [5.0, 5.1, 5.2, 5.3, 5.4, 5.5])
        self.assertTrue(all(TIMES[i] <= 4.5 or TIMES[i] >= 6.5 for i in negative))
        self.assertIn(45, negative)
        self.assertEqual(prepare_data.choose_samples(TIMES, 5.0, "a"), (positive, negative))
        self.assertEqual(prepare_data.choose_samples(TIMES, None, "a")[0], [])
        self.assertEqual(prepare_data.choose_samples(TIMES[:3], 0.0, "a"), ([0, 1, 2], []))

    def test_near_samples_are_before_contact_and_not_repeated(self):
        negative = prepare_data.choose_samples(TIMES, 5.0, "a")[1]
        near = prepare_data.choose_near(TIMES, 5.0, negative)
        self.assertTrue(near and all(4.0 <= TIMES[i] <= 4.7 for i in near))
        self.assertFalse(set(near) & set(negative))
        self.assertEqual(prepare_data.choose_near(TIMES, None, []), [])

    def test_box_stays_inside_image(self):
        _, cx, cy, w, h = map(float, prepare_data.yolo_box(dict(x1="0.9", y1="0", x2="1", y2="0.02")).split())
        self.assertGreaterEqual(min(cx - w / 2, cy - h / 2), -1e-6)
        self.assertLessEqual(max(cx + w / 2, cy + h / 2), 1 + 1e-6)

    def test_same_camera_is_detected(self):
        rng = np.random.default_rng(0)
        a, b = (rng.integers(0, 255, (90, 160, 3), np.uint8) for _ in range(2))
        make = lambda name, split, image: dict(clip_id=name, split=split, dataset="ACCIDENT", background=prepare_data.background([image] * 3))
        found = prepare_data.too_similar([make("x", "train", a), make("y", "train", b), make("z", "val", a)])
        self.assertEqual([(r["clip_id"], r["like"]) for r in found], [("x", "z")])


class ProjectTest(unittest.TestCase):
    def test_splits_share_no_source(self):
        with (ROOT / "data/clips.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len({r["clip_id"] for r in rows}), len(rows))
        source = {}
        for r in rows:
            key = r["clip_id"][:11] if r["dataset"] == "ACCIDENT" else r["clip_id"]
            source.setdefault(key, set()).add("train" if r["split"] == "train" else "held")
        self.assertFalse([k for k, v in source.items() if len(v) > 1])

    def test_configs_are_valid_and_differ_only_in_input(self):
        from ultralytics.cfg import get_cfg
        rgb, motion = (common.load_config(ROOT / f"configs/{n}.yaml") for n in ("rgb", "motion"))
        for config in (rgb, motion):
            get_cfg(overrides=dict(config["train"], imgsz=common.SIZE))
        self.assertEqual({k for k in rgb["train"] if rgb["train"][k] != motion["train"][k]}, {"hsv_h", "hsv_s"})
        for name in ("motion_s2", "motion_m2", "motion_960", "motion_960_near", "motion_mix", "motion_pre"):
            other = common.load_config(ROOT / f"configs/{name}.yaml")
            get_cfg(overrides=dict(other["train"], imgsz=other.get("size", common.SIZE)))
            self.assertEqual((other["name"], other["mode"]), (name, "motion"))
            self.assertLessEqual({k for k in motion["train"] if motion["train"][k] != other["train"][k]}, {"batch"})

    def test_heavy_work_refuses_to_run_locally(self):
        with mock.patch.dict(os.environ, clear=False):
            os.environ.pop("KAGGLE_KERNEL_RUN_TYPE", None)
            for module, argv in ((train, ["--config", "configs/rgb.yaml", "--data", "x"]),
                                 (prepare_data, ["--output", "x"]), (evaluate, ["infer", "--run", "x"])):
                with mock.patch.object(sys, "argv", ["x", *argv]), self.assertRaises(SystemExit):
                    module.main()


class VerifyTest(unittest.TestCase):
    RULE = dict(yolo=dict(conf=.5, k=1, n=1), threshold=.5, cooldown_s=2.0)

    def with_vlm(self, answers, **options):
        return dict(clip(alert_at=tuple(answers), **options), vlm={f"{t:.4f}": p for t, p in answers.items()})

    def test_rejected_alert_does_not_start_cooldown(self):
        item = self.with_vlm({1.0: .1, 2.0: .9, 3.0: .9, 5.0: .8})
        self.assertEqual(verify.confirmed(item, self.RULE), [2.0, 5.0])

    def test_filter_removes_false_alarm_only(self):
        clips = [self.with_vlm({2.0: .1, 5.1: .9}, impact=5.0), self.with_vlm({4.0: .2})]
        before = common.summarize(clips, dict(self.RULE, threshold=0.0), alerts=verify.confirmed)
        after = common.summarize(clips, self.RULE, alerts=verify.confirmed)
        self.assertEqual((before["tp"], before["fp"], after["tp"], after["fp"]), (1, 2, 1, 0))

    def test_cut_stays_inside_video_and_image(self):
        frames = [np.full((90, 160, 3), i, np.uint8) for i in range(5)]
        full = verify.cut(frames, 4, view="full")
        self.assertEqual([f[0, 0, 0] for f in full], [0, 0, 0, 4, 4, 4, 4, 4])
        self.assertEqual({f.shape for f in verify.cut(frames, 4, [.95, .9, 1, 1], "zoom")}, {(448, 448, 3)})
        self.assertEqual({f.shape for f in verify.cut(frames, 4, [.95, .9, 1, 1], "tight")}, {(411, 512, 3)})
        self.assertEqual([f[0, 0, 0] for f in verify.cut(frames, 2, [0, 0, 1, 1], "dense")], [0, 0, 0, 2, 4, 4, 4, 4])

    def test_tight_view_follows_the_box(self):
        frames = [np.zeros((360, 640, 3), np.uint8)]
        frames[0][100:180, 300:460] = 255
        share = {name: verify.cut(frames, 0, [300 / 640, 100 / 360, 460 / 640, 180 / 360], name)[0].mean() / 255 for name in ("zoom", "tight")}
        self.assertGreater(share["tight"], 3 * share["zoom"])

    def test_only_a_confident_no_is_held_back(self):
        self.assertEqual([verify.decide(p) for p in (None, .9, .0185, .0184)], ["vlm_error", "collision", "unsure", "no_collision"])

    def test_weak_suspicion_needs_a_very_sure_vlm(self):
        rule = dict(verify.RULE, yolo=dict(conf=.44, k=1, n=1), cooldown_s=0.0)
        scores = [0, .35, 0, .35, 0, .5, 0, .5]
        item = dict(times=list(range(8)), scores=scores, vlm={"1.0000": .94, "3.0000": .96, "5.0000": .02, "7.0000": .01})
        self.assertEqual(verify.confirmed(item, rule), [3, 5])
        self.assertEqual(verify.confirmed(item, dict(rule, rescue=None)), [5])
        self.assertEqual([verify.passes(None, weak, rule) for weak in (False, True)], [True, False])

    def test_live_review_matches_offline_scoring(self):
        answers = {1.0: .001, 3.0: .03, 20.0: .9, 40.0: 0.0, 41.0: None}
        frames, seen = [np.zeros((90, 160, 3), np.uint8)] * 5, []

        class Fake:
            def score(self, images):
                if answers[seen[-1]] is None:
                    raise RuntimeError("hết bộ nhớ")
                return answers[seen[-1]]

        reviewer, events = verify.Reviewer(Fake()), []
        for t in answers:
            seen.append(t)
            events.append(reviewer.review(t, frames, 4, [.4, .4, .6, .6]))
        self.assertEqual([e and e["decision"] for e in events], ["no_collision", "unsure", None, "no_collision", "vlm_error"])
        offline = dict(times=list(answers), scores=[0] * 5, vlm={f"{t:.4f}": 1.0 if p is None else p for t, p in answers.items()})
        with mock.patch.object(verify, "alerts_of", return_value=list(answers)):
            self.assertEqual(verify.confirmed(offline, dict(verify.RULE, yolo={}, rescue=None)), [e["time_s"] for e in events if e and e["sent"]])

if __name__ == "__main__":
    unittest.main()
