"""Chọn video local, khởi chạy một tiến trình inference và đọc artifact của nó."""
from __future__ import annotations

from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import subprocess
from threading import Lock

from src.storage_paths import inside, output_path, storage_root
from src.data_preparation import sha256_file
from src.analysis_signals import PairReplay, motion_candidates

VERSION = re.compile(r'v\d{3}_collision_mvp\Z')
MEDIA = re.compile(r'event_\d{4,}\.(jpg|mp4)\Z')
CHUNK = 120
BRANCHES = ('B0', 'B1', 'B2')
LAYERS = (*BRANCHES, 'tracking', 'candidate', 'motion')

# Gắn chú thích development với đúng byte nguồn, kể cả khi tên file giống nhau.
REVIEWS = {
    'f538a825596dc7601ddcf6fe27e61b855523cc4b34ad24d17fd8f6889ad224f4':
        dict(count=1, label='CADP · Một ca va chạm đã rà', first_frame=96, last_frame=130),
    '575d83eaed48f979115583b66962f0e2fe116bf10d2f88c92f8ebb41c07113b3':
        dict(count=0, label='DETRAC · Đoạn trích từ chuỗi đã rà âm'),
    '46b7d8aab0e30a4fb0a219eb26685a4cade71638fe113fef739b0c8a1a8d81e6':
        dict(count=None, label='ACCIDENT · Tác giả đánh dấu tác động ở frame 48', first_frame=48, last_frame=48),
}


@lru_cache(maxsize=16)
def source_digest(path, stat_key):
    return sha256_file(path)


@lru_cache(maxsize=8)
def signal_index(path, stat_key, policy_json=None):
    """Đọc JSONL một lượt để lập chỉ mục seek. Chỉ giữ PTS, đoạn ON và offset."""
    stamps, offsets = [], []
    ranges = {key: [] for key in LAYERS}
    starts = dict.fromkeys(LAYERS)
    confirmations = []
    replay = PairReplay(json.loads(policy_json)) if policy_json else None
    with path.open('rb') as stream:
        while True:
            at = stream.tell()
            line = stream.readline()
            if not line:
                break
            row = json.loads(line)
            i = len(stamps)
            stamp = float(row['timestamp_s'])
            if (row['frame_index'] != i or not math.isfinite(stamp) or
                    (stamps and stamp <= stamps[-1]) or (not stamps and stamp != 0)):
                raise ValueError('Chỉ mục frame hoặc timestamp của cache không liên tục.')
            if i % CHUNK == 0:
                offsets.append(at)
            stamps.append(stamp)
            details = row.get('b2_details', {})
            flags = {key: row[key]['active'] for key in BRANCHES}
            flags.update(tracking=bool(details.get('tracks')), candidate=bool(details.get('candidates')),
                         motion=bool(replay and motion_candidates(row, replay.high)))
            if replay and 'candidates' in details:
                emitted, _ = replay.step(row)
                if emitted:
                    confirmations.append([i, len(emitted)])
            for key, active in flags.items():
                if active:
                    if starts[key] is None:
                        starts[key] = i
                elif starts[key] is not None:
                    ranges[key].append((starts[key], i))
                    starts[key] = None
    for key, start in starts.items():
        if start is not None:
            ranges[key].append((start, len(stamps)))
    return stamps, offsets, ranges, confirmations


def cache_key(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class AnalysisJobs:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.lock = Lock()
        self.process = None
        self.version = None

    def videos(self):
        """Mẫu sạch đã biết và MP4 do người dùng đặt vào thư mục chọn riêng."""
        samples = self.root/'data_samples'
        candidates = [samples/'cadp/cadp_001407_clean_display20fps.mp4']
        candidates += [samples/'ua_detrac'/f'{name}.mp4' for name in
                       ('MVI_20011_first_10s', 'MVI_20011', 'MVI_20012', 'MVI_20032')]
        candidates += sorted((samples/'mvp').glob('*'))
        return {p.relative_to(samples).as_posix(): p.resolve() for p in candidates if
                p.is_file() and p.suffix.lower() == '.mp4' and p.resolve().is_relative_to(samples)}

    def start(self, video_id, fusion, method):
        with self.lock:
            if self.process and self.process.poll() is None:
                raise BlockingIOError('Đang phân tích một video. Vui lòng đợi lượt hiện tại.')
            video = self.videos().get(video_id)
            if video is None:
                raise ValueError('Video đã chọn không còn trong danh sách.')
            python = self.root/('.venv/Scripts/python.exe' if os.name == 'nt' else '.venv/bin/python')
            if not python.is_file():
                raise ValueError('Thiếu môi trường inference .venv.')
            base = storage_root(self.root, 'system_evidence')
            used = [int(path.name[1:4]) for path in base.glob('v[0-9][0-9][0-9]_*')]
            self.version = f'v{max(used, default=0)+1:03d}_collision_mvp'
            if not VERSION.fullmatch(self.version):
                raise ValueError('Đã hết version ba chữ số cho evidence.')
            self.process = subprocess.Popen(
                [str(python), '-X', 'utf8', '-B', str(self.root/'scripts/run_collision_mvp.py'),
                 str(video), '--version', self.version, '--fusion', fusion, '--filter', method],
                cwd=self.root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
            )
            return self.version

    def folder(self, version):
        if not VERSION.fullmatch(version):
            raise ValueError('Version phân tích không hợp lệ.')
        return output_path(self.root, 'system_evidence', version)

    def list_runs(self):
        base = storage_root(self.root, 'system_evidence')
        versions = {p.name for p in base.glob('v*_collision_mvp') if (p/'status.json').is_file()}
        if self.version:
            versions.add(self.version)
        return [self.status(version, include_result=False) for version in sorted(versions, reverse=True)
                if VERSION.fullmatch(version)]

    def status(self, version, include_result=True):
        folder = self.folder(version)
        path = folder/'status.json'
        process = self.process if version == self.version else None
        if not path.is_file():
            if process is None:
                raise ValueError('Chưa có lượt phân tích này.')
            if process.poll() is None:
                return dict(version=version, stage='starting', frames_done=0, frames_total=0)
            return dict(version=version, stage='failed', error=f'Tiến trình kết thúc trước khi ghi kết quả ({process.returncode}).')
        status = json.loads(path.read_text(encoding='utf-8'))
        if status['stage'] == 'completed':
            if include_result:
                status['result'] = json.loads((folder/'events.json').read_text(encoding='utf-8'))
        elif status['stage'] != 'failed' and process is not None and process.poll() is not None:
            status.update(stage='failed', error=f'Tiến trình kết thúc ({process.returncode}).')
        elif status['stage'] != 'failed' and process is None:
            status.update(stage='untracked', error='Lượt CLI hoặc tiến trình ngoài phiên dashboard. Đang đọc trạng thái lưu trên đĩa.')
        return status

    def completed(self, version):
        status = self.status(version)
        if status['stage'] != 'completed':
            raise ValueError('Lượt phân tích chưa hoàn tất.')
        return status['result']

    def source(self, result):
        """Chỉ cho đọc MP4 trong thư mục media đã định và có SHA đúng của lượt."""
        candidates = list(self.videos().values())
        reference = result.get('source_project_path')
        if reference:
            candidate = inside(self.root, reference)
            if any(candidate.is_relative_to((self.root/name).resolve()) for name in ('data_samples', 'data_raw')):
                candidates.insert(0, candidate)
        if result['source_sha256'] == '46b7d8aab0e30a4fb0a219eb26685a4cade71638fe113fef739b0c8a1a8d81e6':
            candidates.append(self.root/'data_raw/accident/public_selected/real_videos/-FQxK6HdxNU_00.mp4')
        for candidate in dict.fromkeys(candidates):
            candidate = inside(self.root, candidate)
            if (candidate.name == result['source'] and candidate.suffix.lower() == '.mp4' and candidate.is_file()
                    and source_digest(candidate, cache_key(candidate)) == result['source_sha256']):
                return candidate
        return None

    def input_video(self, version):
        result = self.completed(version)
        path = self.source(result)
        if path is None:
            raise ValueError('Thiếu MP4 nguồn có SHA khớp lượt phân tích.')
        folder = self.folder(version)
        receipt = inside(self.root, folder/'browser_preview.json')
        preview = inside(self.root, folder/'browser_preview.mp4')
        if receipt.is_file() and preview.is_file() and preview.parent == folder and receipt.parent == folder:
            meta = json.loads(receipt.read_text(encoding='utf-8'))
            if (meta['source_sha256'] == result['source_sha256'] and meta['frames'] == result['frames']
                    and source_digest(preview, cache_key(preview)) == meta['preview_sha256']):
                return preview
        return path

    def playback_index(self, version):
        result = self.completed(version)
        path = inside(self.root, self.folder(version)/'signals.jsonl')
        policy = result.get('b2_fsm')
        stamps, offsets, ranges, confirmations = signal_index(path, cache_key(path),
                                                               json.dumps(policy, sort_keys=True) if policy else None)
        if len(stamps) != result['frames'] or not stamps:
            raise ValueError('Cache thiếu khung hình so với kết quả.')
        for event in result['events']:
            index = event['frame_index']
            if not 0 <= index < len(stamps) or abs(stamps[index] - event['timestamp_s']) > 0.000002:
                raise ValueError('Timestamp cảnh báo không khớp frame trong cache.')
        return result, path, stamps, offsets, ranges, confirmations

    def timeline(self, version):
        result, _, stamps, _, ranges, confirmations = self.playback_index(version)
        source = self.source(result)
        return dict(timestamps=stamps, ranges=ranges, chunk_size=CHUNK,
                    pair_confirmations=confirmations,
                    layer_frame_counts={key: sum(end - start for start, end in items)
                                        for key, items in ranges.items()},
                    source_available=source is not None,
                    browser_preview=source is not None and self.input_video(version) != source,
                    review=REVIEWS.get(result['source_sha256']))

    def predictions(self, version, chunk):
        _, path, stamps, offsets, _, _ = self.playback_index(version)
        if not 0 <= chunk < len(offsets):
            raise ValueError('Đoạn frame nằm ngoài cache.')
        first = chunk*CHUNK
        rows = []
        with path.open('rb') as stream:
            stream.seek(offsets[chunk])
            for _ in range(first, min(first+CHUNK, len(stamps))):
                row = json.loads(stream.readline())
                rows.append({**{k: row[k] for k in ('frame_index', 'timestamp_s', *BRANCHES)},
                             'tracks': row['b2_details']['tracks']})
        return dict(first_frame=first, rows=rows)

    def media(self, version, name):
        folder = self.folder(version)
        if not MEDIA.fullmatch(name):
            raise ValueError('Tên bằng chứng không hợp lệ.')
        path = inside(self.root, folder/'evidence'/name)
        if path.parent != folder/'evidence' or not path.is_file():
            raise ValueError('Chưa có file bằng chứng.')
        return path
