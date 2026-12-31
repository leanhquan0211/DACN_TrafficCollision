"""Kaggle, GPU T4 x2: thêm dữ liệu mô phỏng theo hai cách, chạy song song, rồi chấm trên video.

Chỉ in điểm validation. Điểm test nằm trong scores.json nhưng chưa xem cho tới khi chọn xong mô hình."""
import json, os, pathlib, shutil, subprocess, sys, zipfile

BRANCH = 'yolo-only'
REPO = '/tmp/repo'
CONFIGS = [['motion_mix'], ['motion_pre0', 'motion_pre']]   # mỗi dòng một GPU, chạy lần lượt


def run(*command, **options):
    print('>', *command, flush=True)
    return subprocess.run(command, check=True, **options)


run('git', 'clone', '-q', '--depth', '1', '-b', BRANCH, 'https://github.com/leanhquan0211/DACN_TrafficCollision.git', REPO)
run('git', '-C', REPO, 'rev-parse', 'HEAD')
run(sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.178')
run('nvidia-smi', '-L')
import torch
assert torch.cuda.device_count() >= 2, 'Cần GPU T4 x2'
for weights in ('yolo11s.pt', 'yolo26n.pt'):   # tải trước, tránh hai tiến trình cùng tải một file
    run(sys.executable, '-c', f"from ultralytics import YOLO; YOLO('{weights}')", cwd=REPO)

folders = {p.parent for p in pathlib.Path('/kaggle/input').rglob('clips.json') if (p.parent / 'motion.zip').exists()}
real = next(f for f in folders if (f / 'rgb.zip').exists())
synthetic = next(f for f in folders if f != real)
assert len(folders) == 2, folders
similar = {row['clip_id'] for row in json.loads((real / 'report.json').read_text())['too_similar']}
assert len(similar) == 29, len(similar)                                 # đúng tập train của motion_s2
data = pathlib.Path('/tmp/data')
for archive in (real / 'clips.zip', real / 'motion.zip', synthetic / 'motion.zip'):
    with zipfile.ZipFile(archive) as z:
        z.extractall(data, [m for m in z.namelist() if '/near/' not in m and not (
            '/train/' in m and pathlib.PurePath(m).stem.rsplit('_', 1)[0] in similar)])
shutil.copy2(real / 'clips.json', data / 'clips.json')
count = {name: len(list((data / 'motion/images' / name).iterdir())) for name in ('train', 'synthetic', 'val')}
print('số ảnh', count, '; còn trống', round(shutil.disk_usage('/tmp').free / 1e9), 'GB', flush=True)


def pipeline(device, names):
    """Train lần lượt các cấu hình trên một GPU, rồi chấm từng mẫu bằng cấu hình cuối."""
    own = f'/tmp/{names[-1]}'                  # thư mục riêng (liên kết cứng) để hai lượt không dùng chung cache nhãn
    run('cp', '-al', str(data / 'motion'), own)
    steps = [[sys.executable, 'src/train.py', '--config', f'configs/{name}.yaml', '--data', own,
              '--output', '/kaggle/working', '--device', '0'] for name in names]
    steps.append([sys.executable, 'src/evaluate.py', 'infer', '--run', f'/kaggle/working/{names[-1]}', '--clips', str(data), '--device', '0'])
    log = open(f'/kaggle/working/{names[-1]}.log', 'w')
    return subprocess.Popen(['bash', '-c', ' && '.join(' '.join(step) for step in steps)], cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), WANDB_MODE='disabled'))


jobs = [pipeline(device, names) for device, names in enumerate(CONFIGS)]
codes = [job.wait() for job in jobs]
sys.path.insert(0, REPO + '/src')
from common import summarize
from evaluate import choose_rule
for names, code in zip(CONFIGS, codes):
    print(names, 'exit', code)
    if code:
        print(pathlib.Path(f'/kaggle/working/{names[-1]}.log').read_text()[-3000:])
    else:
        val = [c for c in json.loads(pathlib.Path(f'/kaggle/working/{names[-1]}/scores.json').read_text()) if c['split'] == 'val']
        rule = choose_rule(val, 'f1')
        print('validation', rule, summarize(val, rule))
sys.exit(max(codes))
