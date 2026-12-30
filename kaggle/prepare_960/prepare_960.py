"""Kaggle, chỉ CPU: ảnh train và ảnh chấm validation ở cạnh dài 960."""
import shutil, subprocess, sys

BRANCH = 'yolo-only'
REPO = '/tmp/repo'
OPTIONS = ['--size', '960', '--splits', 'train', 'val', '--modes', 'motion']


def run(*command, **options):
    print('>', *command, flush=True)
    return subprocess.run(command, check=True, **options)


run('git', 'clone', '-q', '--depth', '1', '-b', BRANCH, 'https://github.com/leanhquan0211/DACN_TrafficCollision.git', REPO)
run('git', '-C', REPO, 'rev-parse', 'HEAD')
run(sys.executable, '-m', 'pip', 'install', '-q', 'av')
# Thử nhanh vài clip mỗi nguồn trước, lỗi thì dừng ngay.
run(sys.executable, 'src/prepare_data.py', '--output', '/tmp/smoke', '--limit', '2', *OPTIONS, cwd=REPO)
shutil.rmtree('/tmp/clips')
run(sys.executable, 'src/prepare_data.py', '--output', '/kaggle/working', *OPTIONS, cwd=REPO)
run('ls', '-l', '/kaggle/working')
