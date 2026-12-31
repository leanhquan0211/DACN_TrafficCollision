"""Một GPU: hỏi VLM mọi cách cắt x câu hỏi cho từng báo động. Quá 2,7 giờ thì dừng, các clip còn lại bị bỏ."""
import json, pathlib, sys, time

sys.path.insert(0, 'src')
import cv2
from verify import QUESTIONS, Verifier, cut

VIEWS, LIMIT_S = ('zoom', 'tight', 'dense'), 2.7 * 3600
clips, target = json.loads(pathlib.Path(sys.argv[1]).read_text()), pathlib.Path(sys.argv[2])
verifier, done, count, start = Verifier(), [], 0, time.time()
for number, clip in enumerate(clips, 1):
    if time.time() - start > LIMIT_S:
        print(f'Hết giờ, bỏ {len(clips) - number + 1} clip', flush=True)
        break
    clip['answers'] = {}
    frames = [cv2.imread(str(p)) for p in sorted(pathlib.Path('/tmp/data/clips', clip['clip_id']).glob('*.jpg'))] if clip['ask'] else []
    if clip['ask'] and len(frames) != len(clip['times']):
        raise ValueError(f"{clip['clip_id']}: có {len(frames)} ảnh, cần {len(clip['times'])}")
    for t in clip['ask']:
        index = clip['times'].index(t)
        for view in VIEWS:
            images = cut(frames, index, clip['boxes'][index], view)
            for question in QUESTIONS:
                clip['answers'].setdefault(f'{view}/{question}', {})[f'{t:.4f}'] = verifier.score(images, view, question)
                count += 1
    done.append(clip)
    if number % 10 == 0:
        print(f'{number}/{len(clips)} clip, {count} lần hỏi, {(time.time() - start) / max(1, count):.2f} giây/lần', flush=True)
        target.write_text(json.dumps(done))
target.write_text(json.dumps(done))
