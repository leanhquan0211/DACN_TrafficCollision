"""Kaggle, GPU T4: chạy cả luồng có VLM trên vài clip validation, lưu video, clip ngắn và events.jsonl."""
import pathlib, shutil, subprocess, sys

DEMO = ['OehnhIPFm4Q_04', 'ZvegJ-6a3ow_00', 'HZXYwgLy0RE_00']     # clip validation, chọn vì thể hiện đủ các nhánh của sơ đồ
REPO, RUNS, OUT = '/tmp/repo', pathlib.Path('/tmp/runs'), pathlib.Path('/kaggle/working')
subprocess.run(['git', 'clone', '-q', '--depth', '1', '-b', 'yolo-only', 'https://github.com/leanhquan0211/DACN_TrafficCollision.git', REPO], check=True)
subprocess.run(['git', '-C', REPO, 'rev-parse', 'HEAD'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.178'], check=True)
source = pathlib.Path('/kaggle/input')
duo = next(p.parent for p in source.rglob('vlm_zoom.json') if p.parent.name == 'duo')
(RUNS / 'duo').mkdir(parents=True)
for name in ('report.json', 'config.yaml'):
    shutil.copy(duo / name, RUNS / 'duo')
for name in ('motion_s2', 'motion_mix'):
    shutil.copytree(next(p for p in source.rglob('best.pt') if p.parent.parent.name == name).parent, RUNS / name / 'weights')
for name in DEMO:
    subprocess.run([sys.executable, 'src/predict_video.py', str(next(source.rglob(name + '.mp4'))), '--run', str(RUNS / 'duo'), '--verify',
                    '--output', str(OUT / name)], cwd=REPO, check=True)
