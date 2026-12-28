"""Chạy B2 độc lập trên MP4. Xuất cặp nghi va chạm và bằng chứng khi có cảnh báo."""
import argparse
import csv
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_b0 import media_timestamps
from scripts.evaluate_b2_collision import CONFIG, load_config
from scripts.run_b2_motion import track_frame
from scripts.run_collision_mvp import SceneAlerts, render_evidence, write_json
from src.alert_fsm import AlertFSM
from src.b2_collision import CollisionVerifier
from src.data_preparation import probe_video, sha256_file
from src.motion_features import MotionFeatures
from src.storage_paths import artifact_path, output_path
from src.video_pipeline import VEHICLE_NAMES

BASELINE = ROOT/'configs/b2_baseline_freeze_v1.json'


class ObservedTracks:
    """Chỉ lấy quan sát ByteTrack; verifier mới tự tạo cặp thay cho luật cũ."""

    def step(self, frame_index, observations):
        return {'tracks': observations}


class FrozenB2:
    """Dùng luật, pair FSM và scene rearm của B2 v011 trên tín hiệu B2 duy nhất."""

    def __init__(self, policy, fps, source):
        self.policy = policy
        self.pair_fsm = AlertFSM({**policy, 'pre_frames': 0, 'post_frames': 0})
        self.scene = SceneAlerts('or', quiet_frames=max(1, round(fps)))
        self.source = source
        self.events = self.scene.events

    def step(self, frame, pts, item):
        candidates = item['candidates']
        pairs = [dict(track_ids=p['track_ids'], score=p['rule_score']) for p in candidates]
        states = self.pair_fsm.step(self.source, frame, pairs)['states']
        active = [p for p in candidates if p['rule_score'] >= self.policy['high'] and
                  states.get(str(tuple(sorted(p['track_ids'])))) == 'cooldown']
        ids = sorted({i for p in active for i in p['track_ids']})
        tracks = {row['track_id']: row for row in item['tracks'] if row['track_id'] in ids}
        count = len(self.events)
        signal = dict(active=bool(active), active_pairs=active, tracks=list(tracks.values()))
        self.scene.step(dict(frame_index=frame, timestamp_s=pts, B1={'active': False}, B2=signal))
        emitted = self.events[count:]
        for event in emitted:
            boxes = [tracks[i]['bbox_norm'] for i in ids]
            region = [min(col) if j < 2 else max(col) for j,col in enumerate(zip(*boxes))]
            event.update(track_ids=ids, event_region_norm=region, pair_boxes_norm=boxes,
                         pairs_at_trigger=[dict(p, bbox_norm=[tracks[i]['bbox_norm'] for i in p['track_ids']])
                                           for p in active],
                         score=max(p['rule_score'] for p in active), score_kind='max_pair_rule_score',
                         reason='b2_scene_edge_from_confirmed_pair_fsm')
        return signal, emitted


def check_baseline(lock, tracker):
    """Chặn chạy nhầm tài nguyên; giữ cả phiên bản môi trường dùng để kiểm demo."""
    runtime = dict(python=platform.python_version(),
                   packages={name: version(name) for name in lock['runtime']['packages']})
    for binary in ('ffmpeg', 'ffprobe'):
        result = subprocess.run([binary, '-version'], text=True, stdout=subprocess.PIPE, check=True)
        runtime[binary] = result.stdout.splitlines()[0].split()[2]
    if runtime != lock['runtime']:
        raise ValueError(f'Môi trường khác B2 freeze: {runtime}')
    for name, expected in lock['source_sha256'].items():
        if sha256_file(artifact_path(ROOT, name)) != expected:
            raise ValueError(f'SHA256 không khớp B2 freeze: {name}')
    from ultralytics.utils.checks import check_yaml
    path = Path(check_yaml(tracker['tracker']))
    if not path.as_posix().endswith('/'+lock['tracker_file']) or sha256_file(path) != lock['tracker_sha256']:
        raise ValueError(f'Đã phân giải nhầm cấu hình ByteTrack: {path}')
    return runtime


def add_evidence(video, target, events, frames, fps, limit, requested_frames):
    eligible = [event for event in events if not requested_frames or event['frame_index'] in requested_frames]
    selected_events = eligible[:limit]
    selected = []
    for event in selected_events:
        tracks = [dict(track_id=ident, bbox_norm=box)
                  for ident, box in zip(event['track_ids'], event['pair_boxes_norm'])]
        selected.append(dict(event, trigger_sources=['B2'], trigger={'B2': {'tracks': tracks}}))
    render_evidence(video, target/'evidence', selected, frames, fps, lambda *a, **k: None)
    for event, marked in zip(selected_events, selected, strict=True):
        event.update({key: value for key, value in marked.items()
                      if key in ('image', 'clip') or key.startswith('clip_')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--version', required=True, help='Tên output B2 vNNN_short_description')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--baseline', action='store_true', help='Chạy B2 vận hành đã khóa.')
    mode.add_argument('--config', type=Path, help='Config PTS thử nghiệm, mặc định PTS v1.')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--evidence-limit', type=int, default=3)
    parser.add_argument('--evidence-frame', type=int, action='append', default=[],
                        help='Chỉ render cảnh báo thật tại frame được chọn. Có thể lặp lại.')
    args = parser.parse_args()
    if not args.video.is_file() or args.video.suffix.lower() != '.mp4' or args.evidence_limit < 0:
        parser.error('Cần video có sẵn và evidence-limit không âm.')
    video = args.video.resolve()
    cfg = load_config(BASELINE if args.baseline else args.config or CONFIG)
    tracker = load_config(artifact_path(ROOT, cfg['vehicle_config']))
    model_path = artifact_path(ROOT, tracker['model'])
    if sha256_file(model_path) != cfg['vehicle_checkpoint_sha256']:
        raise ValueError('SHA256 trọng số YOLO xe không khớp config.')
    meta = probe_video(video)
    count = meta['decoded_frames']
    pts = media_timestamps(video, count)
    if not all(math.isfinite(t) for t in pts):
        raise ValueError('PTS video không hữu hạn.')
    target = output_path(ROOT, 'baseline', args.version, baseline='B2')
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT/'.tmp/ultralytics'))
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    runtime = check_baseline(cfg, tracker) if args.baseline else None
    if args.baseline and args.device == 'cpu':
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    model = YOLO(str(model_path))
    target.mkdir(parents=True, exist_ok=False)
    classes = [int(k) for k, name in model.names.items() if str(name).lower() in VEHICLE_NAMES]
    capture = cv2.VideoCapture(str(video))
    if args.baseline:
        adapter = MotionFeatures(tracker)
        fsm = load_config(artifact_path(ROOT, cfg['pair_fsm']))
        verifier = FrozenB2(fsm, meta['fps'], video.stem)
    else:
        adapter = ObservedTracks()
        verifier = CollisionVerifier(cfg, meta['width_px']/meta['height_px'])
    try:
        with (target/'frames.jsonl').open('x', encoding='utf-8') as out:
            for index, timestamp in enumerate(pts):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f'Không đọc được frame {index}.')
                # ByteTrack giữ trạng thái trong video; PTS container làm trục thời gian của verifier.
                item, invalid = track_frame(model, adapter, tracker, args.device, classes, index, frame)
                relative_pts = timestamp-pts[0]
                row = dict(frame_index=index, timestamp_s=relative_pts, tracks=item['tracks'],
                           detections_without_id=item['detections_without_id'], invalid_boxes=invalid)
                if args.baseline:
                    signal, emitted = verifier.step(index, relative_pts, item)
                    row.update(candidates=item['candidates'], B2=signal, missing_track_ids=item['missing_track_ids'])
                else:
                    row['candidates'], emitted = verifier.step(index, relative_pts, item['tracks'])
                row['new_events'] = [e['id'] for e in emitted]
                out.write(json.dumps(row, allow_nan=False)+'\n')
                if (index+1) % 50 == 0:
                    print(f'{index+1}/{count} frame | {len(verifier.events)} cảnh báo', flush=True)
    finally:
        capture.release()
    events = verifier.events
    if sha256_file(video) != meta['sha256']:
        raise RuntimeError('Video đầu vào đã thay đổi trong lượt phân tích.')
    add_evidence(video, target, events, count, meta['fps'], args.evidence_limit, args.evidence_frame)
    write_json(target/'events.json', events)
    fields = ['id', 'frame_index', 'timestamp_s', 'track_ids', 'event_region_norm',
              'pair_boxes_norm', 'pairs_at_trigger', 'score', 'score_kind', 'reason', 'last_signal_frame',
              'last_signal_timestamp_s', 'image', 'clip']
    with (target/'events.csv').open('x', encoding='utf-8', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(events)
    write_json(target/'run.json', dict(video=str(video), video_sha256=meta['sha256'],
               device=args.device, ultralytics=ultralytics.__version__, media=meta, runtime=runtime,
               pts_origin_s=pts[0], config=cfg, vehicle_config=tracker, event_count=len(events),
               evidence_count=sum('clip' in event for event in events),
               evidence_clock='CFR preview; source event timestamps use decoded PTS relative to first frame'))
    print(f'{count} frames | {len(events)} cảnh báo | {target}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
