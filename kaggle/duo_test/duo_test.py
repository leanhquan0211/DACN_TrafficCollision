"""Kaggle, GPU T4 x2: chấm cặp mô hình đã khóa (configs/duo.yaml) trên các tập test, có và không có VLM, rồi chạy demo.

Cặp mô hình, ngưỡng và quy tắc VLM đều chọn trên validation. new226, Cohort C và SO-TAD đã mở từ trước.
Chấm lại validation bằng motion_mix trước; không khớp điểm cũ thì dừng.
"""
import json, os, pathlib, shutil, subprocess, sys, zipfile

REPO, OUT, RUNS, DATA = '/tmp/repo', pathlib.Path('/kaggle/working'), pathlib.Path('/tmp/runs'), pathlib.Path('/tmp/data')
JOBS = [['test_new226', 'val'], ['so_tad_main', 'so_tad_extra', 'test_c']]     # mỗi GPU một nhóm
DEMO = ['ALFF5620ljk_8_00', '39Ac-6i9SVM_00', 'e__4RhcKov4_00']                # clip validation
subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', 'yolo-only', 'https://github.com/leanhquan0211/DACN_TrafficCollision.git', REPO], check=True)
subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.178'], check=True)
sys.path.insert(0, REPO + '/src')
from common import load_config, summarize
from evaluate import fuse

locked, source = load_config(f'{REPO}/configs/duo.yaml'), pathlib.Path('/kaggle/input')
files = {p: json.loads(p.read_text()) for p in source.rglob('scores.json')}
so_tad = next(rows for rows in files.values() if rows[0]['split'].startswith('so_tad'))
for name in locked['members']:
    shutil.copytree(next(p.parent for p in files if p.parent.name == name), RUNS / name)
load = lambda name: json.loads((RUNS / name / 'scores.json').read_text())
first, second = load('motion_s2'), load('motion_mix')
wanted = {c['clip_id'] for c in first + so_tad}
assert len(wanted) == 844, len(wanted)
for archive in source.rglob('clips.zip'):
    with zipfile.ZipFile(archive) as z:
        z.extractall(DATA, [m for m in z.namelist() if m.split('/')[1] in wanted])

# 1. motion_mix chưa chấm SO-TAD. Chấm cùng validation để kiểm tra môi trường.
again = pathlib.Path('/tmp/again/motion_mix')
shutil.copytree(RUNS / 'motion_mix', again)
(DATA / 'clips.json').write_text(json.dumps([{k: v for k, v in c.items() if k not in ('scores', 'boxes')}
                                             for c in first + so_tad if c['split'] == 'val' or c['split'].startswith('so_tad')]))
subprocess.run([sys.executable, 'src/evaluate.py', 'infer', '--run', str(again), '--clips', str(DATA), '--device', '0'], cwd=REPO, check=True)
fresh = json.loads((again / 'scores.json').read_text())
count = lambda clips: [summarize([c for c in clips if c['split'] == 'val'], locked['rule'])[k] for k in ('tp', 'fp', 'fn')]
print('motion_mix trên validation', count(fresh), 'cũ', count(second), flush=True)
assert count(fresh) == count(second), 'Điểm validation không khớp'

# 2. Gộp điểm; ngưỡng tính lại trên validation phải đúng bằng ngưỡng đã khóa.
for name, clips in (('motion_s2', first + so_tad), ('motion_mix', second + [c for c in fresh if c['split'] != 'val'])):
    (RUNS / name / 'scores.json').write_text(json.dumps(clips))
fuse(RUNS / 'duo', [RUNS / name for name in locked['members']])
assert json.loads((RUNS / 'duo/report.json').read_text())['strict']['rule'] == locked['rule']

# 3. VLM xem từng báo động.
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-VL-4B-Instruct', revision='ebb281ec70b05090aa6165b016eac8ec08e71b17')
jobs = []
for device, splits in enumerate(JOBS):
    part = pathlib.Path(f'/tmp/part{device}')
    part.mkdir()
    for name in ('scores.json', 'report.json'):
        shutil.copy2(RUNS / 'duo' / name, part / name)
    jobs.append(subprocess.Popen([sys.executable, 'src/verify.py', 'infer', '--run', str(part), '--clips', str(DATA), '--splits', *splits, '--locked'],
                                 cwd=REPO, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))))
codes = [job.wait() for job in jobs]
print('exit', codes, flush=True)
assert not any(codes)
(RUNS / 'duo/vlm_zoom.json').write_text(json.dumps([c for d in range(len(JOBS)) for c in json.loads(pathlib.Path(f'/tmp/part{d}/vlm_zoom.json').read_text())]))
subprocess.run([sys.executable, 'src/verify.py', 'compare', '--run', str(RUNS / 'duo')], cwd=REPO, check=True)
shutil.copytree(RUNS / 'duo', OUT / 'duo')

for name in DEMO:
    video = next(source.rglob(name + '.mp4'))
    subprocess.run([sys.executable, 'src/predict_video.py', str(video), '--run', str(RUNS / 'duo'), '--verify', '--output', str(OUT / 'demo' / name)], cwd=REPO, check=True)
