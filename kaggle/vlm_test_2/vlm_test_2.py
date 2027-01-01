"""Kaggle, GPU T4 x2: chấm bước VLM mới (đã khóa trong src/verify.py) trên các tập test, rồi chạy demo.

Điểm YOLO lấy lại từ dacn-yolo-duo-test. Các tập test đã mở từ trước, chỉ dùng để so có và không có VLM.
"""
import json, os, pathlib, shutil, subprocess, sys, zipfile

REPO, OUT, RUNS, DATA = '/tmp/repo', pathlib.Path('/kaggle/working'), pathlib.Path('/tmp/runs'), pathlib.Path('/tmp/data')
JOBS = [['test_new226', 'test_c'], ['so_tad_main', 'so_tad_extra', 'val']]     # mỗi GPU một nhóm
DEMO = ['ALFF5620ljk_8_00', '39Ac-6i9SVM_00', 'e__4RhcKov4_00']                # clip validation
subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', 'yolo-only', 'https://github.com/leanhquan0211/DACN_TrafficCollision.git', REPO], check=True)
subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.178'], check=True)
source = pathlib.Path('/kaggle/input')
duo = next(p.parent for p in source.rglob('vlm_zoom.json') if p.parent.name == 'duo')
(RUNS / 'duo').mkdir(parents=True)
for name in ('scores.json', 'report.json', 'config.yaml'):
    shutil.copy(duo / name, RUNS / 'duo')
wanted = {c['clip_id'] for c in json.loads((duo / 'scores.json').read_text())}
assert len(wanted) == 844, len(wanted)
for archive in source.rglob('clips.zip'):
    with zipfile.ZipFile(archive) as z:
        z.extractall(DATA, [m for m in z.namelist() if m.split('/')[1] in wanted])

from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-VL-4B-Instruct', revision='ebb281ec70b05090aa6165b016eac8ec08e71b17')
jobs = []
for device, splits in enumerate(JOBS):
    part = pathlib.Path(f'/tmp/part{device}')
    shutil.copytree(RUNS / 'duo', part)
    jobs.append(subprocess.Popen([sys.executable, 'src/verify.py', 'infer', '--run', str(part), '--clips', str(DATA), '--splits', *splits, '--locked'],
                                 cwd=REPO, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))))
codes = [job.wait() for job in jobs]
print('exit', codes, flush=True)
assert not any(codes)
(RUNS / 'duo/vlm_dense.json').write_text(json.dumps([c for d in range(len(JOBS)) for c in json.loads(pathlib.Path(f'/tmp/part{d}/vlm_dense.json').read_text())]))
subprocess.run([sys.executable, 'src/verify.py', 'compare', '--run', str(RUNS / 'duo')], cwd=REPO, check=True)
shutil.copytree(RUNS / 'duo', OUT / 'duo')
val = json.loads((RUNS / 'duo/report_compare.json').read_text())['results']['val']['yolo_vlm']['strict']
print('validation', [val[k] for k in ('tp', 'fp', 'fn')], 'lúc chọn [48, 21, 76]', flush=True)

for name in ('motion_s2', 'motion_mix'):
    weights = next(p for p in source.rglob('best.pt') if p.parent.parent.name == name)
    shutil.copytree(weights.parent, RUNS / name / 'weights')
for name in DEMO:
    video = next(source.rglob(name + '.mp4'))
    subprocess.run([sys.executable, 'src/predict_video.py', str(video), '--run', str(RUNS / 'duo'), '--verify', '--output', str(OUT / 'demo' / name)], cwd=REPO, check=True)
