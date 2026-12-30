"""Kaggle, GPU T4 x2: thử bước VLM xác minh trên validation. Hai cách nhìn chạy song song, mỗi GPU một cách."""
import os, pathlib, shutil, subprocess, sys, zipfile, json

REPO, OUT = '/tmp/repo', pathlib.Path('/kaggle/working')
SPLITS = ['val']
subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', 'yolo-only', 'https://github.com/leanhquan0211/DACN_TrafficCollision.git', REPO], check=True)
subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], check=True)
subprocess.run([sys.executable, '-c', 'import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.device_count())'], check=True)
source = pathlib.Path('/kaggle/input')
trained = next(p.parent for p in source.rglob('scores.json') if p.parent.name == 'motion_s2')
prepared = next(p.parent for p in source.rglob('clips.zip') if (p.parent / 'report.json').exists())
wanted = {r['clip_id'] for r in json.loads((prepared / 'clips.json').read_text()) if r['split'] in SPLITS}
with zipfile.ZipFile(prepared / 'clips.zip') as z:
    z.extractall('/tmp/data', [m for m in z.namelist() if m.split('/')[1] in wanted])
run = OUT / 'motion_s2_vlm'
run.mkdir()
shutil.copy(trained / 'scores.json', run)
from huggingface_hub import snapshot_download                 # tải trước, tránh hai tiến trình cùng tải
snapshot_download('Qwen/Qwen3-VL-4B-Instruct', revision='ebb281ec70b05090aa6165b016eac8ec08e71b17')
jobs = [subprocess.Popen([sys.executable, 'src/verify.py', 'infer', '--run', str(run), '--clips', '/tmp/data', '--splits', *SPLITS, '--view', view],
                         cwd=REPO, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device))) for device, view in enumerate(('full', 'zoom'))]
codes = [job.wait() for job in jobs]
print('exit', codes, flush=True)
assert not any(codes)
subprocess.run([sys.executable, 'src/verify.py', 'score', '--run', str(run)], cwd=REPO, check=True)