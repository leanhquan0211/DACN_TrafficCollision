"""Phân tích MP4 offline bằng B0/B1 và B2, lưu tín hiệu và bằng chứng cảnh báo."""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.storage_paths import artifact_path, output_path

FUSIONS = ('or', 'and', 'b1-only')
FILTERS = ('3-of-5', 'ema')


def write_json(path, value):
    temporary = path.with_suffix('.part')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    # Windows có thể khóa đích ngắn khi HTTP hoặc đồng bộ đang đọc status.
    for attempt in range(7):
        try:
            temporary.replace(path)
            break
        except PermissionError:
            if attempt == 6:
                raise
            time.sleep(.025 * (attempt+1))


class SceneAlerts:
    """Gom đợt tín hiệu ở cấp video. Cần một khoảng yên đủ dài để mở đợt mới."""

    def __init__(self, fusion, quiet_frames):
        self.fusion = fusion
        self.quiet_frames = quiet_frames
        self.current = None
        self.quiet = 0
        self.events = []

    def step(self, row):
        sources = [key for key in ('B1', 'B2') if row[key]['active']]
        if self.fusion == 'b1-only':
            sources = [key for key in sources if key == 'B1']
        if not sources or (self.fusion == 'and' and len(sources) != 2):
            self.quiet += 1
            if self.quiet >= self.quiet_frames:
                self.current = None
            return
        self.quiet = 0
        frame = row['frame_index']
        if self.current is None:
            self.current = dict(id=len(self.events)+1, frame_index=frame,
                                timestamp_s=row['timestamp_s'], sources=[],
                                trigger_sources=sources, trigger={key: row[key] for key in sources})
            self.events.append(self.current)
        self.current['sources'] = sorted(set(self.current['sources']) | set(sources))
        self.current['last_signal_frame'] = frame
        self.current['last_signal_timestamp_s'] = row['timestamp_s']


def accident_boxes(result, width, height):
    boxes = []
    for box, confidence in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()):
        if not all(math.isfinite(v) for v in (*box, confidence)):
            continue
        x1, y1, x2, y2 = [min(limit-1, max(0, int(round(v)))) for v, limit in
                           zip(box, (width, height, width, height))]
        if x1 < x2 and y1 < y2:
            boxes.append(dict(bbox_xyxy=[x1, y1, x2, y2], confidence=confidence))
    return boxes


def draw_evidence(image, event):
    """Vẽ vùng B0 và track B2 thật từ đúng frame kích hoạt."""
    import cv2

    height, width = image.shape[:2]
    for box in event['trigger'].get('B1', {}).get('boxes_at_frame', []):
        x1, y1, x2, y2 = box['bbox_xyxy']
        cv2.rectangle(image, (x1, y1), (x2, y2), (60, 70, 255), 2)
    for track in event['trigger'].get('B2', {}).get('tracks', []):
        x1, y1, x2, y2 = [min(limit-1, max(0, int(v*limit))) for v, limit in
                           zip(track['bbox_norm'], (width, height, width, height))]
        if x1 < x2 and y1 < y2:
            cv2.rectangle(image, (x1, y1), (x2, y2), (20, 220, 255), 2)
            cv2.putText(image, f"ID {track['track_id']}", (x1, max(14, y1-4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 220, 255), 2)
    title = f"NGHI VA CHAM | {'+'.join(event['trigger_sources'])} | frame {event['frame_index']}"
    cv2.putText(image, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, .65, (15, 15, 15), 4)
    cv2.putText(image, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, .65, (245, 245, 245), 1)
    return image


def render_evidence(video, target, events, count, fps, report):
    """Đọc tuần tự lần hai, giữ tối đa cửa sổ JPEG trước/sau trong RAM."""
    import cv2
    import numpy as np
    from src.data_preparation import H264Writer, probe_video

    if not events:
        return
    target.mkdir()
    radius = max(1, round(fps))
    ring = deque(maxlen=2*radius+1)
    pending = deque(events)
    capture = cv2.VideoCapture(str(video))
    try:
        for index in range(count):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f'Không đọc được frame bằng chứng {index}.')
            ok, jpeg = cv2.imencode('.jpg', frame)
            if not ok:
                raise RuntimeError(f'Không mã hóa được frame {index}.')
            ring.append((index, jpeg))
            while pending and min(count-1, pending[0]['frame_index']+radius) == index:
                event = pending.popleft()
                at = event['frame_index']
                first = max(0, at-radius)
                name = f"event_{event['id']:04d}"
                image_path = target/f'{name}.jpg'
                clip_path = target/f'{name}.mp4'
                height, width = frame.shape[:2]
                with H264Writer(clip_path, width+width%2, height+height%2, fps) as writer:
                    for position, encoded in ring:
                        if position < first:
                            continue
                        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                        if image is None:
                            raise RuntimeError(f'JPEG lỗi tại frame {position}.')
                        if position == at:
                            draw_evidence(image, event)
                            ok, marked = cv2.imencode('.jpg', image)
                            if not ok:
                                raise RuntimeError('Không mã hóa được ảnh cảnh báo.')
                            image_path.write_bytes(marked.tobytes())
                        writer.write(cv2.copyMakeBorder(image, 0, height%2, 0, width%2, cv2.BORDER_REPLICATE))
                if (probe_video(clip_path)['decoded_frames'] != index-first+1 or
                        cv2.imdecode(np.frombuffer(image_path.read_bytes(), dtype=np.uint8), 1) is None):
                    raise RuntimeError(f'Không đọc lại đủ bằng chứng cho {name}.')
                event.update(image=f'evidence/{name}.jpg', clip=f'evidence/{name}.mp4',
                             clip_first_frame=first, clip_last_frame=index,
                             clip_preview_fps=fps, clip_alert_offset_s=(at-first)/fps,
                             clip_full_window=first==at-radius and index==at+radius)
                report('evidence', count, count, evidence_done=len(events)-len(pending), evidence_total=len(events))
            if not pending:
                break
    finally:
        capture.release()


def analyze(video, target, fusion, method, device, report):
    from importlib.util import find_spec
    from scripts.analyze_b0 import media_timestamps
    from scripts.run_b2_motion import track_frame
    from src.alert_fsm import AlertFSM
    from src.b0_diagnostics import CausalScoreFilter
    from src.data_preparation import sha256_file
    from src.motion_features import MotionFeatures
    from src.video_pipeline import VEHICLE_NAMES

    if not video.is_file() or video.suffix.lower() != '.mp4':
        raise ValueError('Chọn một file MP4 có sẵn.')
    if not all(shutil.which(tool) for tool in ('ffmpeg', 'ffprobe')):
        raise RuntimeError('Cần ffmpeg và ffprobe trong PATH.')
    if find_spec('lap') is None:
        raise RuntimeError('Môi trường inference thiếu lap cho ByteTrack.')
    op, temporal, b2, policy = [json.loads((ROOT/'configs'/name).read_text(encoding='utf-8')) for name in
        ('b0_s960_v1_operating_point_v1.json', 'b1_causal_diagnostics_v1.json',
         'b2_motion_v2.json', 'alert_fsm_v2.json')]
    weights = artifact_path(ROOT, op['checkpoint'])
    vehicle_weights = ROOT/b2['model']
    if not weights.is_file() or sha256_file(weights) != op['checkpoint_sha256']:
        raise ValueError('Thiếu checkpoint B0 đã khóa hoặc SHA không khớp.')
    if not vehicle_weights.is_file():
        raise ValueError('Thiếu trọng số YOLO xe của B2 trên máy.')
    report('loading', 0, 0)
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT/'configs/ultralytics'))
    os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    device = ('0' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
    if device == 'cpu':
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    source_sha = sha256_file(video)
    capture = cv2.VideoCapture(str(video))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    b0_count = b1_count = b2_count = 0
    try:
        if not capture.isOpened() or not 0 < fps < 1000 or count <= 0:
            raise ValueError('Không đọc được FPS/số frame của MP4.')
        pts = media_timestamps(video, count)
        if not all(math.isfinite(value) for value in pts):
            raise ValueError('PTS video không hữu hạn.')
        clock = [value-pts[0] for value in pts]
        scene = SceneAlerts(fusion, quiet_frames=max(1, round(fps)))
        motion = MotionFeatures(b2)
        pair_fsm = AlertFSM({**policy, 'pre_frames': 0, 'post_frames': 0})
        temporal_params = temporal['temporal_policy']
        score_filter = CausalScoreFilter(op['prediction_confidence'], temporal_params['k'],
                                         temporal_params['n'], temporal_params['ema_alpha'])
        detector, tracker = YOLO(str(weights)), YOLO(str(vehicle_weights))
        classes = [int(k) for k, name in tracker.names.items() if str(name).lower() in VEHICLE_NAMES]
        report('inference', 0, count)
        with (target/'signals.jsonl').open('x', encoding='utf-8') as log:
            for frame_index, timestamp in enumerate(clock):
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f'MP4 kết thúc sớm tại frame {frame_index}/{count}.')
                height, width = frame.shape[:2]
                prediction = detector.predict(frame, device=device, imgsz=op['imgsz'], conf=.01,
                                              iou=op['nms_iou'], max_det=op['max_det'], verbose=False)[0]
                boxes = accident_boxes(prediction, width, height)
                score = max((box['confidence'] for box in boxes), default=0.)
                filtered = score_filter.step(frame_index, score)
                track, invalid = track_frame(tracker, motion, b2, device, classes, frame_index, frame)
                pairs = [dict(track_ids=item['track_ids'], score=item['rule_score']) for item in track['candidates']]
                states = pair_fsm.step(video.stem, frame_index, pairs)['states']
                # B2 chỉ đóng góp khi cặp đã qua xác nhận FSM và vẫn có score cao ở frame này.
                active_pairs = [pair for pair in pairs if pair['score'] >= policy['high'] and
                                states.get(str(tuple(sorted(pair['track_ids'])))) == 'cooldown']
                active_ids = {ident for pair in active_pairs for ident in pair['track_ids']}
                row = dict(frame_index=frame_index, timestamp_s=timestamp,
                           B0=dict(active=filtered['b0_on'], max_confidence=score, boxes=boxes),
                           B1=dict(active=filtered['kofn_on' if method == '3-of-5' else 'ema_on'],
                                   **filtered, boxes_at_frame=[box for box in boxes
                                                               if box['confidence'] > op['prediction_confidence']]),
                           B2=dict(active=bool(active_pairs),
                                   active_pairs=[dict(track_ids=pair['track_ids'], motion_score=pair['score'])
                                                 for pair in active_pairs],
                                   tracks=[item for item in track['tracks'] if item['track_id'] in active_ids]))
                log.write(json.dumps({**row, 'b2_details': track, 'invalid_track_boxes': invalid},
                                     ensure_ascii=False, allow_nan=False)+'\n')
                scene.step(row)
                b0_count += row['B0']['active']
                b1_count += row['B1']['active']
                b2_count += row['B2']['active']
                if (frame_index+1) % 10 == 0 or frame_index+1 == count:
                    report('inference', frame_index+1, count)
        if capture.read()[0]:
            raise RuntimeError('Bộ giải mã trả thêm frame ngoài danh sách PTS.')
    finally:
        capture.release()

    report('evidence', count, count, evidence_done=0, evidence_total=len(scene.events))
    if sha256_file(video) != source_sha:
        raise RuntimeError('Video đầu vào đã thay đổi trong lượt phân tích.')
    render_evidence(video, target/'evidence', scene.events, count, fps, report)
    result = dict(
        source=video.name, source_sha256=source_sha, frames=count, presentation_fps=fps,
        source_project_path=video.relative_to(ROOT).as_posix() if video.is_relative_to(ROOT) else None,
        timestamp_basis='MP4 presentation timestamps relative to first frame; camera timing unverified',
        fusion=fusion, b1_method=method, scene_rearm_quiet_frames=scene.quiet_frames,
        active_frames=dict(B0=b0_count, B1=b1_count, B2=b2_count), events=scene.events,
        b0_checkpoint_sha256=op['checkpoint_sha256'], b2_checkpoint_sha256=sha256_file(vehicle_weights),
        b0_policy=op, b1_policy=temporal_params, b2_config=b2, b2_fsm=policy,
        device=device, ultralytics_version=ultralytics.__version__,
        scope='suspected collision alerts from offline development MVP')
    write_json(target/'events.json', result)
    report('preview', count, count)
    try:
        from scripts.prepare_dashboard_video import prepare
        prepare(video, target, result)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        report('completed', count, count, preview_warning=str(exc))
    else:
        report('completed', count, count)


def run_video(video, version, fusion='or', method='3-of-5', device='auto', verbose=True):
    """Chạy một video với tracker riêng và trả về thư mục evidence canonical."""
    target = output_path(ROOT, 'system_evidence', version)
    target.mkdir(parents=True, exist_ok=False)
    write_json(target/'artifact_identity.json', dict(name=f'Phân tích nghi va chạm · {version}',
                                                    kind='collision_mvp'))
    state = dict(version=version, source=video.name, fusion=fusion, b1_method=method)

    def report(stage, frames_done, frames_total, **extra):
        state.update(stage=stage, frames_done=frames_done, frames_total=frames_total, **extra)
        if verbose or stage != 'inference' or frames_done == frames_total or frames_done % 100 == 0:
            write_json(target/'status.json', state)
            print(f'{stage}: {frames_done}/{frames_total}', flush=True)

    report('starting', 0, 0)
    try:
        analyze(video.resolve(), target, fusion, method, device, report)
    except Exception as exc:
        report('failed', state['frames_done'], state['frames_total'], error=str(exc))
        raise
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--version', required=True, help='vNNN_short_description')
    parser.add_argument('--fusion', choices=FUSIONS, default='or')
    parser.add_argument('--filter', choices=FILTERS, default='3-of-5')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    if not args.version.endswith('_collision_mvp'):
        parser.error('Version phân tích cần có dạng vNNN_collision_mvp.')
    print(run_video(args.video, args.version, args.fusion, args.filter, args.device))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
