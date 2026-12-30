"""Kaggle, GPU T4 x2: train hai cấu hình 960 song song, rồi chấm trên video."""
import json, os, pathlib, shutil, subprocess, sys, zipfile

BRANCH = 'yolo-only'
REPO = '/tmp/repo'
CONFIGS = ['motion_960', 'motion_960_near']   # mỗi cấu hình một GPU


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

folders = {p.parent for p in pathlib.Path('/kaggle/input').rglob('clips.json') if (p.parent / 'report.json').exists()}
first = next(f for f in folders if (f / 'rgb.zip').exists())           # bản 640: chỉ lấy danh sách clip bị loại
wide = sorted(folders - {first})
assert len(wide) == 2, wide
similar = {row['clip_id'] for row in json.loads((first / 'report.json').read_text())['too_similar']}
assert len(similar) == 29, len(similar)                                 # đúng tập train của motion_s2
data, records = pathlib.Path('/tmp/data'), []
print('trống', round(shutil.disk_usage('/tmp').free / 1e9), 'GB', flush=True)
for folder in wide:
    records += json.loads((folder / 'clips.json').read_text())
    for archive in folder.glob('*.zip'):
        with zipfile.ZipFile(archive) as z:
            z.extractall(data, [m for m in z.namelist() if not (
                ('/train/' in m or '/near/' in m) and pathlib.PurePath(m).stem.rsplit('_', 1)[0] in similar)])
(data / 'clips.json').write_text(json.dumps(records))
count = {name: len(list((data / 'motion/images' / name).iterdir())) for name in ('train', 'near', 'val')}
print('loại', len(similar), 'clip train; số ảnh', count, '; còn trống', round(shutil.disk_usage('/tmp').free / 1e9), 'GB', flush=True)


def pipeline(device, name):
    """Một model trên một GPU: train rồi chấm điểm từng mẫu; log riêng để dễ đọc."""
    own = f'/tmp/{name}'                       # thư mục riêng (liên kết cứng) để hai lượt không dùng chung cache nhãn
    run('cp', '-al', str(data / 'motion'), own)
    steps = [[sys.executable, 'src/train.py', '--config', f'configs/{name}.yaml', '--data', own,
              '--output', '/kaggle/working', '--device', '0'],
             [sys.executable, 'src/evaluate.py', 'infer', '--run', f'/kaggle/working/{name}', '--clips', str(data), '--device', '0']]
    log = open(f'/kaggle/working/{name}.log', 'w')
    return subprocess.Popen(['bash', '-c', ' && '.join(' '.join(step) for step in steps)], cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), WANDB_MODE='disabled'))


jobs = [pipeline(device, name) for device, name in enumerate(CONFIGS)]
codes = [job.wait() for job in jobs]
for name, code in zip(CONFIGS, codes):
    print(name, 'exit', code)
    print(pathlib.Path(f'/kaggle/working/{name}.log').read_text()[-3000:])
    if code == 0:
        run(sys.executable, 'src/evaluate.py', 'score', '--run', f'/kaggle/working/{name}', cwd=REPO)
sys.exit(max(codes))
