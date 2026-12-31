"""Kaggle, GPU T4 x2: thử 3 cách cắt ảnh x 3 câu hỏi cho VLM. Không đụng tới clip test.

Hai nhóm clip:
  dev  160 clip va chạm và 86 clip bình thường lấy từ tập train. VLM không học các clip này nên dùng để chọn được.
  val  134 clip validation, dùng để xác nhận.
"""
import json, os, pathlib, random, shutil, subprocess, sys, zipfile
from concurrent.futures import ProcessPoolExecutor

REPO, OUT, DATA, RUNS = '/tmp/repo', pathlib.Path('/kaggle/working'), pathlib.Path('/tmp/data'), pathlib.Path('/tmp/runs')
MEMBERS = ['motion_s2', 'motion_mix']
subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', 'yolo-only', 'https://github.com/leanhquan0211/DACN_TrafficCollision.git', REPO], check=True)
subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.178', 'av'], check=True)
sys.path.insert(0, REPO + '/src')
os.chdir(REPO)
import csv
from prepare_data import AFTER_S, jpeg, locate, sample_video
from common import alerts_of
from evaluate import fuse_clips


def decode(row, path):
    frames, times, pts = sample_video(path)
    impact = pts[int(row['impact_frame'])] if row['impact_frame'] else None
    if impact is not None:
        times = [t for t in times if t <= impact + AFTER_S]
    folder = DATA / 'clips' / row['clip_id']
    folder.mkdir(parents=True)
    for i in range(len(times)):
        (folder / f'{i:04d}.jpg').write_bytes(jpeg(frames[i], 'rgb'))
    return dict(clip_id=row['clip_id'], split='dev', dataset=row['dataset'], impact_s=impact, duration_s=times[-1], samples=len(times), times=times)


source = pathlib.Path('/kaggle/input')
prepared = next(p.parent for p in source.rglob('clips.zip') if (p.parent / 'report.json').exists())
skip = {r['clip_id'] for r in json.loads((prepared / 'report.json').read_text())['too_similar']}
train = [r for r in csv.DictReader(open('data/clips.csv', encoding='utf-8')) if r['split'] == 'train' and r['clip_id'] not in skip]
rows = random.Random(0).sample([r for r in train if r['dataset'] == 'ACCIDENT'], 160) + [r for r in train if r['dataset'] == 'TAD']
scratch = pathlib.Path('/tmp/video')
scratch.mkdir()
paths = locate(rows, scratch)
with ProcessPoolExecutor(4) as pool:
    records = list(pool.map(decode, rows, [paths[r['clip_id']] for r in rows]))
(DATA / 'clips.json').write_text(json.dumps(records))
print(len(records), 'clip dev', sum(r['samples'] for r in records), 'ảnh', flush=True)

# YOLO chấm clip dev: mỗi GPU một mô hình.
jobs = []
for device, name in enumerate(MEMBERS):
    trained = next(p.parent for p in source.rglob('best.pt') if p.parent.parent.name == name).parent
    (RUNS / name).mkdir(parents=True)
    shutil.copy(trained / 'config.yaml', RUNS / name)
    shutil.copytree(trained / 'weights', RUNS / name / 'weights')
    jobs.append(subprocess.Popen([sys.executable, 'src/evaluate.py', 'infer', '--run', str(RUNS / name), '--clips', str(DATA), '--device', str(device)]))
codes = [job.wait() for job in jobs]
assert not any(codes), codes
dev = fuse_clips([json.loads((RUNS / name / 'scores.json').read_text()) for name in MEMBERS])
val = [c for c in json.loads(next(p for p in source.rglob('scores.json') if p.parent.name == 'duo').read_text()) if c['split'] == 'val']
assert len(val) == 134, len(val)
with zipfile.ZipFile(prepared / 'clips.zip') as z:
    wanted = {c['clip_id'] for c in val}
    z.extractall(DATA, [m for m in z.namelist() if m.split('/')[1] in wanted])

# Thời điểm cần hỏi VLM: báo động của YOLO ở ngưỡng 0,30 và 0,44; riêng dev thêm chỗ YOLO nghi nhất trong đoạn chắc chắn không có va chạm.
for clip in val + dev:
    ask = {t for conf in (0.30, 0.44) for t in alerts_of(clip['times'], clip['scores'], dict(conf=conf, k=2, n=3))}
    if clip['split'] == 'dev':
        calm = [i for i, t in enumerate(clip['times']) if clip['boxes'][i] and (clip['impact_s'] is None or t <= clip['impact_s'] - 2)]
        if calm:
            ask.add(clip['times'][max(calm, key=lambda i: clip['scores'][i])])
    clip['ask'] = sorted(ask)
random.Random(0).shuffle(dev)
clips = val + dev
print({s: sum(len(c['ask']) for c in clips if c['split'] == s) for s in ('val', 'dev')}, 'lần hỏi', flush=True)

from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-VL-4B-Instruct', revision='ebb281ec70b05090aa6165b016eac8ec08e71b17')
jobs = []
for device in range(2):
    pathlib.Path(f'/tmp/part{device}.json').write_text(json.dumps(clips[device::2]))
    jobs.append(subprocess.Popen([sys.executable, 'kaggle/verify_2/worker.py', f'/tmp/part{device}.json', str(OUT / f'answers{device}.json')],
                                 env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))))
codes = [job.wait() for job in jobs]
print('exit', codes, flush=True)
assert not any(codes)
