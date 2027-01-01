"""Bước xác minh - khi YOLO báo động, cắt một đoạn ngắn và hỏi VLM có va chạm thật không.

Chấm điểm từng báo động (Kaggle, GPU):
    python src/verify.py infer --run outputs/motion_s2 --clips /tmp/data --splits val --view zoom
Dò lưới quy tắc trên validation (chỉ tính số):
    python src/verify.py score --run outputs/motion_s2
So có và không có VLM với quy tắc đã khóa `RULE` (chỉ tính số):
    python src/verify.py compare --run outputs/motion_s2

VLM lọc bớt báo nhầm và cứu một số nghi ngờ yếu của YOLO. Vụ YOLO không nghi ngờ gì thì vẫn bị bỏ sót.
"""
from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

from common import HZ, WINDOW_S, alerts_of, project_path, require_kaggle, summarize

MODEL, REVISION = "Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17"
SLOW = (-1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2, 1.6)      # giây so với lúc báo động
FAST = (-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8)
VIEWS = {                                               # cách cắt đoạn ngắn cho VLM; `scale` là độ rộng so với hộp của YOLO
    "full": dict(offsets=SLOW),
    "zoom": dict(offsets=SLOW, scale=2.5, square=True),
    "tight": dict(offsets=SLOW, scale=1.6),
    "dense": dict(offsets=FAST, scale=1.6)}
QUESTIONS = {
    "strict": "These are {n} frames in time order, {step} seconds apart, from a fixed traffic surveillance camera. "
              "Do they show a traffic collision, meaning a vehicle actually hits another vehicle, a person or an object? "
              "Vehicles that only pass close to each other, queue or brake are not a collision. Answer Yes or No.",
    "contact": "These are {n} frames in time order, {step} seconds apart, cropped from a fixed traffic surveillance camera around a spot "
               "where a crash may have just happened. Compare how the vehicles and people move from frame to frame. "
               "Does any vehicle make contact with another vehicle, a person or an object, even lightly, "
               "such as a rear-end, side-swipe or angle crash? Answer Yes or No.",
    "normal": "These are {n} frames in time order, {step} seconds apart, cropped from a fixed traffic surveillance camera around a spot "
              "where a crash may have just happened. Is this only normal traffic, with no contact between any vehicles, people or objects? "
              "Answer Yes or No."}                      # câu này hỏi ngược, `score` tự đảo lại thành xác suất có va chạm
YOLO_RULES = [dict(conf=c, k=k, n=n) for c, (k, n) in product((0.1, 0.15, 0.2, 0.3, 0.45), ((2, 3), (3, 4)))]
THRESHOLDS = [round(i / 20, 2) for i in range(20)]      # 0 nghĩa là không lọc
COOLDOWNS = [0.0, 1.0, 2.0, 5.0, 10.0, 30.0]
# Cách hỏi và ngưỡng chọn trên clip train, phần cứu chọn trên validation, khóa trước khi chấm test (kaggle/verify_2).
# - Báo động của YOLO chỉ bị giữ lại khi xác suất "có va chạm" dưới `threshold`. Từ SURE trở lên là chắc, ở giữa là không chắc.
# - Nghi ngờ yếu: YOLO chỉ vượt `weak_conf`. Bình thường bị bỏ qua, chỉ được cảnh báo khi VLM rất chắc, từ `rescue` trở lên.
VIEW, QUESTION, SURE = "dense", "contact", 0.5
RULE = dict(threshold=0.0185, cooldown_s=30.0, weak_conf=0.30, rescue=0.95)


def yolo_rule(run: Path) -> dict:
    """Quy tắc k/n đã khóa của lần chạy, bỏ thời gian nghỉ vì có VLM thì nghỉ tính từ lần cảnh báo đã gửi."""
    rule = json.loads((run / "report.json").read_text(encoding="utf-8"))["strict"]["rule"]
    return {key: rule[key] for key in ("conf", "k", "n")}


def cut(frames, index: int, box=None, view: str | None = None):
    """Đoạn ngắn quanh mẫu `index`. Có `box` (0..1) thì phóng to vùng YOLO nghi va chạm."""
    import cv2
    how = VIEWS[view or VIEW]
    picked = [frames[min(max(0, index + round(s * HZ)), len(frames) - 1)] for s in how["offsets"]]
    if box is None or "scale" not in how:
        return picked
    h, w = picked[0].shape[:2]
    cx, cy = (box[0] + box[2]) / 2 * w, (box[1] + box[3]) / 2 * h
    wide, high = how["scale"] * (box[2] - box[0]) * w, how["scale"] * (box[3] - box[1]) * h
    if how.get("square"):
        wide = high = min(max(160.0, wide, high), w, h)
        size = (448, 448)
    else:                                               # cắt sát hộp, giữ hình dạng của hộp nhưng không dẹt quá 2:1
        wide, high = max(112.0, wide, high / 2), max(112.0, high, wide / 2)
        wide, high = min(wide, w), min(high, h)
        size = tuple(round(v * 512 / max(wide, high)) for v in (wide, high))
    x, y = (int(min(max(0, c - side / 2), limit - side)) for c, side, limit in ((cx, wide, w), (cy, high, h)))
    return [cv2.resize(f[y:y + int(high), x:x + int(wide)], size, interpolation=cv2.INTER_CUBIC) for f in picked]


class Verifier:
    """Trả về xác suất VLM trả lời "Yes" (so giữa Yes và No), không sinh văn bản nên nhanh."""

    def __init__(self, device: str = "cuda:0", dtype: str = "float16"):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, revision=REVISION, dtype=getattr(torch, dtype), attn_implementation="sdpa").to(device).eval()
        words = {"yes": ("Yes", "yes", " Yes", " yes", "YES"), "no": ("No", "no", " No", " no", "NO")}
        encode = lambda word: self.processor.tokenizer.encode(word, add_special_tokens=False)
        self.ids = {name: sorted({encode(v)[0] for v in values if len(encode(v)) == 1}) for name, values in words.items()}

    def score(self, images, view: str | None = None, question: str | None = None) -> float:
        import cv2
        from PIL import Image
        question, offsets = question or QUESTION, VIEWS[view or VIEW]["offsets"]
        content = [dict(type="image", image=Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))) for f in images]
        content.append(dict(type="text", text=QUESTIONS[question].format(n=len(images), step=round(offsets[1] - offsets[0], 1))))
        inputs = self.processor.apply_chat_template([dict(role="user", content=content)], tokenize=True,
                                                    add_generation_prompt=True, return_dict=True, return_tensors="pt")
        with self.torch.inference_mode():
            logits = self.model(**inputs.to(self.model.device), logits_to_keep=1).logits[0, -1].float()
        yes, no = (self.torch.logsumexp(logits[self.ids[name]], 0) for name in ("yes", "no"))
        value = float(self.torch.sigmoid(no - yes if question == "normal" else yes - no))
        if value != value:
            raise ValueError("VLM trả về NaN")
        return round(value, 4)


def decide(probability: float | None) -> str:
    """Kết luận của VLM về một đoạn ngắn."""
    if probability is None:
        return "vlm_error"
    if probability >= SURE:
        return "collision"
    return "unsure" if probability >= RULE["threshold"] else "no_collision"


def passes(probability: float | None, weak: bool, rule: dict) -> bool:
    """Có gửi cảnh báo không. VLM lỗi thì làm như khi không có VLM: báo động vẫn gửi, nghi ngờ yếu thì không."""
    if probability is None:
        return not weak
    return probability >= rule["rescue" if weak else "threshold"]


class Reviewer:
    """Dùng khi chạy thật: nhận từng báo động của YOLO, trả về cảnh báo hoặc bản ghi log."""

    def __init__(self, verifier):
        self.verifier, self.last = verifier, float("-inf")

    def review(self, time_s: float, frames, index: int, box, weak: bool = False) -> dict | None:
        """None nghĩa là vừa cảnh báo xong, còn trong thời gian nghỉ nên không hỏi VLM."""
        if time_s - self.last < RULE["cooldown_s"]:
            return None
        try:
            probability = self.verifier.score(cut(frames, index, box))
        except Exception as error:                    # VLM hỏng thì vẫn phải báo
            print(f"VLM lỗi: {error}")
            probability = None
        sent = passes(probability, weak, RULE)
        if sent:
            self.last = time_s
        return dict(time_s=round(time_s, 3), box=[round(v, 4) for v in box], weak=weak, vlm=probability, decision=decide(probability), sent=sent)


def candidates(clip: dict, rules=YOLO_RULES) -> list[float]:
    """Mọi thời điểm báo động có thể có của các quy tắc YOLO đang xét."""
    return sorted({t for rule in rules for t in alerts_of(clip["times"], clip["scores"], rule)})


def confirmed(clip: dict, rule: dict) -> list[float]:
    """Báo động được gửi đi sau khi VLM xem; thời gian nghỉ tính từ lần đã gửi. Không có `rescue` thì bỏ qua nghi ngờ yếu."""
    strong = set(alerts_of(clip["times"], clip["scores"], rule["yolo"]))
    weak = set(alerts_of(clip["times"], clip["scores"], dict(rule["yolo"], conf=rule["weak_conf"]))) if rule.get("rescue") else set()
    kept, last = [], float("-inf")
    for t in sorted(strong | weak):
        if t - last >= rule["cooldown_s"] and passes(clip["vlm"][f"{t:.4f}"], t not in strong, rule):
            kept.append(t)
            last = t
    return kept


def infer(run: Path, clips: Path, splits: list[str], view: str, device: str, locked: bool = False) -> None:
    import cv2
    import time
    verifier, result, count, start = Verifier(device), [], 0, time.time()
    chosen = [c for c in json.loads((run / "scores.json").read_text(encoding="utf-8")) if c["split"] in splits]
    for number, clip in enumerate(chosen, 1):
        clip["vlm"] = {}
        times = candidates(clip, [yolo_rule(run), dict(yolo_rule(run), conf=RULE["weak_conf"])] if locked else YOLO_RULES)
        if times:
            files = sorted((clips / "clips" / clip["clip_id"]).glob("*.jpg"))
            if len(files) != len(clip["times"]):
                raise ValueError(f"{clip['clip_id']}: có {len(files)} ảnh, cần {len(clip['times'])}")
            frames = [cv2.imread(str(path)) for path in files]
        for t in times:
            index = clip["times"].index(t)
            clip["vlm"][f"{t:.4f}"] = verifier.score(cut(frames, index, clip["boxes"][index], view), view)
            count += 1
        result.append(clip)
        if number % 20 == 0:
            print(f"{view}: {number}/{len(chosen)} clip, {count} báo động, {(time.time() - start) / max(1, count):.2f} giây/lần", flush=True)
    (run / f"vlm_{view}.json").write_text(json.dumps(result), encoding="utf-8")


def choose_rule(clips: list[dict]) -> dict:
    """Quy tắc có Strict F1 cao nhất; bằng điểm thì ưu tiên ít báo nhầm."""
    rules = [dict(yolo=y, threshold=t, cooldown_s=c) for y, t, c in product(YOLO_RULES, THRESHOLDS, COOLDOWNS)]
    measured = [(summarize(clips, rule, alerts=confirmed), rule) for rule in rules]
    return max(measured, key=lambda item: (item[0]["f1"], -item[0]["fp"]))[1]


def score(run: Path) -> dict:
    report = {}
    for path in sorted(run.glob("vlm_*.json")):
        clips = json.loads(path.read_text(encoding="utf-8"))
        splits = {name: [c for c in clips if c["split"] == name] for name in sorted({c["split"] for c in clips})}
        rule = choose_rule(splits["val"])
        report[path.stem] = dict(rule=rule, chosen_on="val", results={s: summarize(c, rule, alerts=confirmed) for s, c in splits.items()},
                                 results_window_2s={s: summarize(c, rule, 2.0, alerts=confirmed) for s, c in splits.items()})
    (run / "report_vlm.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def compare(run: Path) -> dict:
    """Có và không có VLM, cùng quy tắc YOLO, trên mọi tập đã chấm."""
    clips = json.loads((run / f"vlm_{VIEW}.json").read_text(encoding="utf-8"))
    locked = dict(RULE, yolo=yolo_rule(run))
    report = dict(view=VIEW, rule=locked, chosen_on="val", results={})
    for split in sorted({c["split"] for c in clips}):
        chosen = [c for c in clips if c["split"] == split]
        report["results"][split] = {
            name: {key: summarize(chosen, rule, window, alerts=confirmed) for key, window in (("strict", WINDOW_S), ("window_2s", 2.0))}
            for name, rule in (("yolo", dict(locked, threshold=0.0, rescue=None)), ("vlm_filter", dict(locked, rescue=None)), ("yolo_vlm", locked))}
    (run / "report_compare.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("infer", "score", "compare"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--clips", type=Path)
    parser.add_argument("--splits", nargs="+", default=["val"])
    parser.add_argument("--view", choices=tuple(VIEWS), default=VIEW)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--locked", action="store_true", help="Chỉ chấm báo động của quy tắc đã khóa")
    args = parser.parse_args()
    run = project_path(args.run)
    if args.step == "infer":
        require_kaggle("Xác minh hàng loạt")
        infer(run, args.clips, args.splits, args.view, args.device, args.locked)
        return 0
    if args.step == "compare":
        for split, part in compare(run)["results"].items():
            for name, both in part.items():
                for key, m in both.items():
                    print(f"{split:13} {name:9} {key:10} đúng {m['tp']:3} nhầm {m['fp']:3} sót {m['fn']:3}  P {m['precision']:.4f}  R {m['recall'] or 0:.4f}  "
                          f"F1 {m['f1']:.4f}  clip thường bị báo {m['normal_clips_with_alert']}/{m['normal_clips']}")
        return 0
    for name, part in score(run).items():
        print(f"\n{name} | {part['rule']}")
        for split, m in part["results"].items():
            print(f"  {split:12} F1 {m['f1']:.4f}  P {m['precision']:.4f}  R {m['recall'] or 0:.4f}  báo/phút {m['alerts_per_minute']:.2f}  "
                  f"clip thường bị báo {m['normal_clips_with_alert']}/{m['normal_clips']}  F1 cửa sổ 2s {part['results_window_2s'][split]['f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())