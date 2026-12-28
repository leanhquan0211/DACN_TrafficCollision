"""Tạo MP4 tương thích Edge khi cần, giữ nguyên nguồn và PTS đã dùng inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_b0 import media_timestamps
from src.data_preparation import sha256_file
from src.storage_paths import require_output_path


def stream_info(path):
    result = subprocess.run(
        ['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
         'stream=codec_name,pix_fmt', '-of', 'json', str(path)],
        capture_output=True, text=True, check=True, timeout=30)
    return json.loads(result.stdout)['streams'][0]


def prepare(source, run, report):
    info = stream_info(source)
    if info['codec_name'] == 'h264' and info['pix_fmt'] == 'yuv420p':
        return False
    if sha256_file(source) != report['source_sha256']:
        raise ValueError('SHA nguồn khác phiên bản inference.')
    receipt = run/'browser_preview.json'
    final = run/'browser_preview.mp4'
    if receipt.is_file() and final.is_file():
        previous = json.loads(receipt.read_text(encoding='utf-8'))
        if (previous['source_sha256'] == report['source_sha256']
                and previous['preview_sha256'] == sha256_file(final)):
            return True
        raise ValueError('Bản phát có SHA khác biên bản đã lưu.')
    if final.exists() or receipt.exists():
        raise ValueError('Bản phát hiện có thiếu một phần artifact.')
    tmp = run/f'.preview_{uuid4().hex}.mp4'
    try:
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-xerror', '-nostdin',
                        '-copyts', '-start_at_zero', '-i', str(source), '-map', '0:v:0',
                        '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '21', '-threads', '3',
                        '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-pix_fmt', 'yuv420p',
                        '-fps_mode', 'passthrough', '-enc_time_base', 'demux',
                        '-movflags', '+faststart', str(tmp)], check=True, timeout=240)
        count = report['frames']
        before, after = media_timestamps(source, count), media_timestamps(tmp, count)
        shift = max(abs((a-before[0])-(b-after[0])) for a,b in zip(before,after))
        if shift > .000002 or abs(after[0]) > .000002:
            raise ValueError(f'Bản phát làm lệch PTS: {shift:.6f}s')
        info_preview = stream_info(tmp)
        if info_preview != {'codec_name': 'h264', 'pix_fmt': 'yuv420p'}:
            raise ValueError('Bản phát thiếu H.264/yuv420p.')
        preview = dict(source_sha256=report['source_sha256'], preview_sha256=sha256_file(tmp),
                       frames=count, max_pts_shift_s=shift, input=info, preview=info_preview,
                       timeline='original normalized PTS; display proxy only')
        tmp.rename(final)
        with receipt.open('x', encoding='utf-8') as stream:
            json.dump(preview, stream, ensure_ascii=False, indent=2)
        return True
    finally:
        if tmp.exists():
            tmp.unlink()


def main():
    from src.dashboard_analysis import AnalysisJobs, VERSION
    from src.storage_paths import storage_root

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('versions', nargs='*', help='Version lượt inference. Mặc định kiểm các lượt đã hoàn tất.')
    args = parser.parse_args()
    analysis = AnalysisJobs(ROOT)
    base = storage_root(ROOT, 'system_evidence')
    dirs = [p.name for p in base.iterdir() if VERSION.fullmatch(p.name) and (p/'events.json').is_file()]
    failed = 0
    for version in args.versions or sorted(dirs):
        try:
            run = require_output_path(ROOT, analysis.folder(version), 'system_evidence')
            result = analysis.completed(version)
            source = analysis.source(result)
            if source is None:
                raise ValueError('Không có MP4 nguồn khớp SHA.')
            created = prepare(source, run, result)
            print(f"{version}: {'bản H.264 khớp PTS' if created else 'dùng MP4 gốc'}", flush=True)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            failed += 1
            print(f'{version}: {exc}', file=sys.stderr, flush=True)
    return bool(failed)


if __name__ == '__main__':
    raise SystemExit(main())
