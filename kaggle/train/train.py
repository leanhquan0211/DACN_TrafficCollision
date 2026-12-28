"""Kaggle, GPU T4 x2: train hai cấu hình song song, rồi chấm trên video."""
import json, os, pathlib, shutil, subprocess, sys, zipfile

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

CONFIGS = ['motion_s2', 'motion_m2']   # mỗi cấu hình một GPU; vòng 1 là ['rgb', 'motion']
# Tải trọng số trước, tránh hai tiến trình cùng tải một file (yolo26n dùng cho phép kiểm AMP).
for weights in ('yolo11s.pt', 'yolo11m.pt', 'yolo26n.pt'):
    run(sys.executable, '-c', f"from ultralytics import YOLO; YOLO('{weights}')", cwd=REPO)
source = next(pathlib.Path('/kaggle/input').rglob('clips.zip')).parent
data = pathlib.Path('/tmp/data')
similar = {row['clip_id'] for row in json.loads((source / 'report.json').read_text())['too_similar']}
MODE = {name: next(line.split()[1] for line in open(f'{REPO}/configs/{name}.yaml') if line.startswith('mode:')) for name in CONFIGS}
for name in ['clips', *set(MODE.values())]:
    with zipfile.ZipFile(source / f'{name}.zip') as archive:
        # Bỏ clip train có nền gần trùng với clip chấm.
        archive.extractall(data, [m for m in archive.namelist() if not (
            '/train/' in m and pathlib.PurePath(m).stem.rsplit('_', 1)[0] in similar)])
shutil.copy2(source / 'clips.json', data / 'clips.json')
print('loại', len(similar), 'clip train; còn', len(list((data / MODE[CONFIGS[0]] / 'images/train').iterdir())), 'ảnh train', flush=True)


def pipeline(device, name):
    """Một model trên một GPU: train rồi chấm điểm từng mẫu; log riêng để dễ đọc."""
    steps = [[sys.executable, 'src/train.py', '--config', f'configs/{name}.yaml', '--data', str(data / MODE[name]),
              '--output', '/kaggle/working', '--device', '0'],
             [sys.executable, 'src/evaluate.py', 'infer', '--run', f'/kaggle/working/{name}', '--clips', str(data), '--device', '0']]
    script = ' && '.join(' '.join(step) for step in steps)
    log = open(f'/kaggle/working/{name}.log', 'w')
    return subprocess.Popen(['bash', '-c', script], cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), WANDB_MODE='disabled'))


jobs = [pipeline(device, name) for device, name in enumerate(CONFIGS)]
codes = [job.wait() for job in jobs]
for name, code in zip(CONFIGS, codes):
    print(name, 'exit', code)
    print(pathlib.Path(f'/kaggle/working/{name}.log').read_text()[-3000:])
    if code == 0:
        run(sys.executable, 'src/evaluate.py', 'score', '--run', f'/kaggle/working/{name}', cwd=REPO)
sys.exit(max(codes))
