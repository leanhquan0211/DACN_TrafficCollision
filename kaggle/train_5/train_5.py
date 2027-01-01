"""Kaggle, GPU T4 x2, vòng 5. Một file cho hai notebook, tự nhận ra theo dữ liệu được gắn:

  dacn-yolo-train-5      ảnh 640: motion_mix_26 và motion_mix_b, mỗi cấu hình một GPU;
  dacn-yolo-train-5-960  ảnh 960: motion_mix_960 dùng cả hai GPU.

Chỉ chấm validation. Tập test không được chạy cho tới khi chọn và khóa xong mô hình."""
import json, os, pathlib, shutil, subprocess, sys, time, zipfile

SMOKE = True        # True: chạy thử 1 epoch trên 5% ảnh để kiểm lỗi và đo tốc độ
BRANCH = 'yolo-only'
REPO = '/tmp/repo'


def run(*command, **options):
    print('>', *command, flush=True)
    return subprocess.run(command, check=True, **options)


run('git', 'clone', '-q', '--depth', '1', '-b', BRANCH, 'https://github.com/leanhquan0211/DACN_TrafficCollision.git', REPO)
run('git', '-C', REPO, 'rev-parse', 'HEAD')
run(sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.178')
run('nvidia-smi', '-L')
import torch
assert torch.cuda.device_count() >= 2, 'Cần GPU T4 x2'

reports = {p.parent: json.loads(p.read_text()) for p in pathlib.Path('/kaggle/input').rglob('report.json') if (p.parent / 'motion.zip').exists()}
first = next(f for f in reports if (f / 'rgb.zip').exists())            # bộ 640 gốc, có danh sách clip phải loại
synthetic = next(f for f, r in reports.items() if 'synthetic' in r['summary'])
other = [f for f in reports if f not in (first, synthetic)]
assert len(other) <= 1, list(reports)
wide = bool(other)
real = other[0] if wide else first
JOBS = [('0,1', 'motion_mix_960')] if wide else [('0', 'motion_mix_26'), ('1', 'motion_mix_b')]
similar = {row['clip_id'] for row in reports[first]['too_similar']}
assert len(similar) == 29, len(similar)                                 # đúng tập train của motion_s2
for weights in ('yolo11s.pt', 'yolo26s.pt', 'yolo26n.pt'):              # tải trước, tránh hai tiến trình cùng tải một file
    run(sys.executable, '-c', f"from ultralytics import YOLO; YOLO('{weights}')", cwd=REPO)

data = pathlib.Path('/tmp/data')
val = [r for r in json.loads((real / 'clips.json').read_text()) if r['split'] == 'val']
assert len(val) == 134, len(val)
keep = {r['clip_id'] for r in val}
for archive in (real / 'clips.zip', real / 'motion.zip', synthetic / 'motion.zip'):
    with zipfile.ZipFile(archive) as z:
        z.extractall(data, [m for m in z.namelist() if '/near/' not in m
                            and not (m.startswith('clips/') and m.split('/')[1] not in keep)
                            and not ('/train/' in m and pathlib.PurePath(m).stem.rsplit('_', 1)[0] in similar)])
(data / 'clips.json').write_text(json.dumps(val[:5] if SMOKE else val))
count = {name: len(list((data / 'motion/images' / name).iterdir())) for name in ('train', 'synthetic', 'val')}
print('ảnh', 960 if wide else 640, count, '; còn trống', round(shutil.disk_usage('/tmp').free / 1e9), 'GB', flush=True)
if SMOKE:
    import yaml
    for _, name in JOBS:
        path = pathlib.Path(REPO, f'configs/{name}.yaml')
        config = yaml.safe_load(path.read_text())
        config['train'].update(epochs=1, fraction=0.05)
        path.write_text(yaml.safe_dump(config, sort_keys=False))


def start(gpus, name):
    """Train rồi chấm từng mẫu của validation; log riêng để dễ đọc."""
    own = f'/tmp/{name}'                       # thư mục riêng (liên kết cứng) để hai lượt không dùng chung cache nhãn
    run('cp', '-al', str(data / 'motion'), own)
    visible = ','.join(str(i) for i in range(len(gpus.split(','))))
    steps = [[sys.executable, 'src/train.py', '--config', f'configs/{name}.yaml', '--data', own,
              '--output', '/kaggle/working', '--device', visible],
             [sys.executable, 'src/evaluate.py', 'infer', '--run', f'/kaggle/working/{name}', '--clips', str(data), '--device', '0']]
    log = open(f'/kaggle/working/{name}.log', 'w')
    return subprocess.Popen(['bash', '-c', ' && '.join(' '.join(step) for step in steps)], cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpus, WANDB_MODE='disabled'))


began = time.time()
jobs = [start(*job) for job in JOBS]
codes = [job.wait() for job in jobs]
sys.path.insert(0, REPO + '/src')
from common import summarize
from evaluate import steady_rule
for (_, name), code in zip(JOBS, codes):
    print(name, 'exit', code, '; phút', round((time.time() - began) / 60, 1))
    if code or SMOKE:
        print(pathlib.Path(f'/kaggle/working/{name}.log').read_text()[-5000:])
    if code == 0:
        clips = json.loads(pathlib.Path(f'/kaggle/working/{name}/scores.json').read_text())
        rule, steady = steady_rule(clips)
        print('validation', round(steady, 4), rule, summarize(clips, rule))
sys.exit(max(abs(code) for code in codes))
