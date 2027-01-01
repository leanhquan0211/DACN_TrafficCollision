"""Chọn cách hỏi VLM từ answers*.json, theo tiêu chí ghi trong WORKLOG trước khi chạy. Chỉ tính số, không đụng tới test.

    python kaggle/verify_2/choose.py outputs/duo_vlm_2
"""
from itertools import combinations
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common import alerts_of, summarize

KEEP, COOLDOWN_S = 0.95, 30.0


def probability(clip, methods, t):
    return sum(clip["answers"][m][f"{t:.4f}"] for m in methods) / len(methods)


def groups(clips, methods):
    """Xác suất của báo động đúng, chỗ nghi trước va chạm từ 2 giây, chỗ nghi trên clip bình thường."""
    true, early, normal = [], [], []
    for clip in clips:
        for t in clip["ask"]:
            p = probability(clip, methods, t)
            if clip["impact_s"] is None:
                normal.append(p)
            elif 0 <= t - clip["impact_s"] + 1e-6 <= 0.5 + 2e-6:
                true.append(p)
            elif t <= clip["impact_s"] - 2:
                early.append(p)
    return true, early, normal


def threshold_keeping(true, share=KEEP):
    """Ngưỡng cao nhất vẫn giữ ít nhất `share` báo động đúng."""
    ranked = sorted(true, reverse=True)
    return ranked[-(-len(ranked) * share // 1).__int__() - 1]


def fired(clip, rule):
    """YOLO từ 0,44 cần VLM đạt `threshold`; YOLO từ 0,30 cần VLM đạt `rescue` (None là không cứu)."""
    strong = set(alerts_of(clip["times"], clip["scores"], dict(conf=0.44, k=2, n=3)))
    weak = set(alerts_of(clip["times"], clip["scores"], dict(conf=0.30, k=2, n=3))) if rule["rescue"] is not None else set()
    kept, last = [], float("-inf")
    for t in sorted(strong | weak):
        p = probability(clip, rule["methods"], t) if rule["methods"] else 1.0
        if (t in strong and p >= rule["threshold"] or t in weak and p >= rule["rescue"]) and t - last >= COOLDOWN_S:
            kept.append(t)
            last = t
    return kept


def main():
    clips = [c for path in sorted(Path(sys.argv[1]).glob("answers*.json")) for c in json.loads(path.read_text(encoding="utf-8"))]
    dev, val = ([c for c in clips if c["split"] == s] for s in ("dev", "val"))
    names = sorted(next(c for c in clips if c["answers"])["answers"])
    print(len(dev), "clip dev,", len(val), "clip val")
    table = []
    for methods in [(n,) for n in names] + list(combinations(names, 2)):
        true, early, normal = groups(dev, methods)
        limit = threshold_keeping(true)
        rejected = sum(p < limit for p in early + normal) / len(early + normal)
        table.append((rejected, limit, methods))
        if len(methods) == 1:
            m = summarize(val, dict(methods=methods, threshold=limit, rescue=None), alerts=fired)
            print(f"{methods[0]:15} đúng {len(true)} trước {len(early)} thường {len(normal)} | ngưỡng {limit:.4f} loại {rejected:.3f} "
                  f"(trước {sum(p < limit for p in early) / max(1, len(early)):.3f}, thường {sum(p < limit for p in normal) / max(1, len(normal)):.3f}) "
                  f"| val {m['tp']}/{m['fp']} F1 {m['f1']:.4f}")
    single, pair = max(r for r in table if len(r[2]) == 1), max(r for r in table if len(r[2]) == 2)
    best = pair if pair[0] >= single[0] + 0.05 else single
    print("một cách tốt nhất", single, "\nhai cách tốt nhất", pair, "\nCHỌN", best)
    show = lambda name, rule: print(f"{name:22}", *(f"đúng {m['tp']} nhầm {m['fp']} F1 {m['f1']:.4f} |" for m in
                                                     (summarize(val, rule, w, alerts=fired) for w in (0.5, 2.0))))
    show("val không VLM", dict(methods=(), threshold=0.0, rescue=None))
    show("val VLM cũ", dict(methods=("zoom/strict",), threshold=0.01, rescue=None))
    show("val VLM mới", dict(methods=best[2], threshold=best[1], rescue=None))
    for rescue in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995):
        show(f"  cứu khi P >= {rescue}", dict(methods=best[2], threshold=best[1], rescue=rescue))


if __name__ == "__main__":
    main()
