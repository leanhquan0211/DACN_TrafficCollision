"""Kaggle, GPU T4 x2: so có và không có VLM trên các tập test, rồi chạy demo cả luồng.

Quy tắc trong src/verify.py đã khóa trên validation trước lượt này. new226, Cohort C và SO-TAD đều đã
mở từ trước, nên kết quả chỉ để so có và không có VLM, không phải test nguyên vẹn.
Validation được chấm lại để kiểm tra môi trường.
"""
import json, os, pathlib, shutil, subprocess, sys, zipfile

REPO, OUT = '/tmp/repo', pathlib.Path('/kaggle/working')
JOBS = [['test_new226', 'val'], ['so_tad_main', 'so_tad_extra', 'test_c']]     # mỗi GPU một nhóm
DEMO = ['ALFF5620ljk_8_00', '39Ac-6i9SVM_00', 'e__4RhcKov4_00']                # clip validation
subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', 'yolo-only', 'https://github.com/leanhquan0211/DACN_TrafficCollision.git', REPO], check=True)
subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], check=True)
source = pathlib.Path('/kaggle/input')
files = {p: json.loads(p.read_text()) for p in source.rglob('scores.json')}
trained = next(p.parent for p in files if p.parent.name == 'motion_s2')
so_tad = next(rows for rows in files.values() if rows[0]['split'].startswith('so_tad'))
clips = json.loads((trained / 'scores.json').read_text()) + so_tad
wanted = {c['clip_id'] for c in clips}
assert len(wanted) == len(clips) == 844, len(clips)
for archive in source.rglob('clips.zip'):
    with zipfile.ZipFile(archive) as z:
        z.extractall('/tmp/data', [m for m in z.namelist() if m.split('/')[1] in wanted])
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-VL-4B-Instruct', revision='ebb281ec70b05090aa6165b016eac8ec08e71b17')
jobs = []
for device, splits in enumerate(JOBS):
    part = pathlib.Path(f'/tmp/part{device}')
    part.mkdir()
    (part / 'scores.json').write_text(json.dumps(clips))
    jobs.append(subprocess.Popen([sys.executable, 'src/verify.py', 'infer', '--run', str(part), '--clips', '/tmp/data', '--splits', *splits, '--locked'],
                                 cwd=REPO, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))))
codes = [job.wait() for job in jobs]
print('exit', codes, flush=True)
assert not any(codes)
run = OUT / 'motion_s2_vlm_test'
run.mkdir()
(run / 'vlm_zoom.json').write_text(json.dumps([c for d in range(len(JOBS)) for c in json.loads(pathlib.Path(f'/tmp/part{d}/vlm_zoom.json').read_text())]))
subprocess.run([sys.executable, 'src/verify.py', 'compare', '--run', str(run)], cwd=REPO, check=True)
val = json.loads((run / 'report_compare.json').read_text())['results']['val']['yolo_vlm']['strict']
print('validation có VLM', [val[k] for k in ('tp', 'fp', 'fn')], '- lượt trước [31, 14, 93]', flush=True)

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.178'], check=True)
for name in DEMO:
    video = next(source.rglob(name + '.mp4'))
    subprocess.run([sys.executable, 'src/predict_video.py', str(video), '--run', str(trained), '--verify', '--output', str(OUT / 'demo' / name)], cwd=REPO, check=True)