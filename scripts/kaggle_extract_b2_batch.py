"""Checkpointed B2-parity GPU batch extractor for ACCIDENT Real videos (Kaggle / local).

Matches `scripts/run_b2_motion.py` + `configs/b2_motion_v2.json` (YOLOv8n, imgsz=640,
ByteTrack, vehicle classes, MotionFeatures). Supports atomic writes, disk-space checks,
cross-session resume (`--resume-from`), preflight gate, and temporal window export.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.motion_features import MotionFeatures
from src.pseudo_label_pairs import pseudo_label_event

VEHICLE_CLASS_NAMES = {'car', 'motorcycle', 'bus', 'truck'}
FROZEN_YOLOV8N_SHA256 = 'f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'
SCHEMA_VERSION = 'kaggle-b2-batch-v1'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def _resolve_video_path(video_root: Path, rel_path: str) -> Path:
    candidates = [
        video_root / rel_path,
        video_root / 'real_videos' / Path(rel_path).name,
        video_root / Path(rel_path).name,
    ]
    for p in candidates:
        if p.is_file():
            return p
    # Fallback recursive search only if shallow paths miss
    name = Path(rel_path).name
    for p in video_root.rglob(name):
        if p.is_file():
            return p
    raise FileNotFoundError(f'Video not found under {video_root}: {rel_path}')


def process_single_video(
    video_item: dict[str, Any],
    video_path: Path,
    motion_cfg: dict[str, Any],
    *,
    weights: str,
    device: str,
    mode: str = 'positive',
    motion_factory=MotionFeatures,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import cv2
    from ultralytics import YOLO

    model = YOLO(weights)  # Fresh tracker per video
    classes = [int(k) for k, v in model.names.items() if str(v).lower() in VEHICLE_CLASS_NAMES]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {video_path}')

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    motion = motion_factory(motion_cfg)
    rows: list[dict[str, Any]] = []
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            pts_s = (pos_msec / 1000.0) if pos_msec > 0 or frame_idx == 0 else (frame_idx / max(fps, 1.0))
            if rows and pts_s <= rows[-1]['timestamp_s']:
                pts_s = rows[-1]['timestamp_s'] + (1.0 / max(fps, 25.0))

            h, w = frame.shape[:2]
            res = model.track(
                frame,
                persist=True,
                tracker=motion_cfg['tracker'],
                imgsz=int(motion_cfg['imgsz']),
                classes=classes,
                device=device,
                verbose=False,
            )[0]

            observations = []
            boxes = res.boxes
            without_id = len(boxes) if boxes is not None and boxes.id is None else 0
            if boxes is not None and boxes.id is not None:
                for xyxy, tid, cls_id, conf in zip(
                    boxes.xyxy.cpu().tolist(),
                    boxes.id.cpu().tolist(),
                    boxes.cls.cpu().tolist(),
                    boxes.conf.cpu().tolist(),
                ):
                    box = [max(0.0, min(1.0, v / s)) for v, s in zip(xyxy, (w, h, w, h))]
                    if box[0] >= box[2] or box[1] >= box[3]:
                        continue
                    observations.append({
                        'track_id': int(tid),
                        'class_name': str(model.names[int(cls_id)]),
                        'confidence': float(conf),
                        'bbox_norm': box,
                    })

            b2_details = motion.step(frame_idx, observations)
            b2_details['detections_without_id'] = without_id
            rows.append({
                'frame_index': frame_idx,
                'timestamp_s': round(pts_s, 6),
                'b2_details': b2_details,
            })
            frame_idx += 1
    finally:
        cap.release()

    if mode == 'negative':
        cand_frames = sum(len(r['b2_details']['candidates']) for r in rows)
        pseudo = {
            'video': video_item['video_id'],
            'status': 'negative_extracted',
            'label_provenance': video_item.get('label_level', 'weak_clip_negative'),
            'frames': len(rows),
            'candidate_frames': cand_frames,
            'reason': 'negative_mode_no_positive_pseudo_labeler',
        }
    else:
        pseudo = pseudo_label_event(
            {
                'id': video_item['video_id'],
                'onset': video_item['accident_frame'],
                'author_bbox_norm': video_item['author_bbox_norm'],
            },
            rows,
        )
    return rows, pseudo


def _import_prior_checkpoints(resume_from: Path | None, cache_root: Path, status: dict[str, Any]) -> int:
    if resume_from is None or not resume_from.is_dir():
        return 0
    prior_caches = resume_from / 'caches'
    if not prior_caches.is_dir():
        return 0
    restored = 0
    for vid_dir in prior_caches.iterdir():
        if not vid_dir.is_dir():
            continue
        sig = vid_dir / 'signals.jsonl'
        meta = vid_dir / 'pseudo_result.json'
        if sig.is_file() and meta.is_file():
            dst = cache_root / vid_dir.name
            if not (dst / 'signals.jsonl').is_file():
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sig, dst / 'signals.jsonl')
                shutil.copy2(meta, dst / 'pseudo_result.json')
            pseudo = json.loads(meta.read_text(encoding='utf-8'))
            status['completed'][vid_dir.name] = {
                'frames': sum(1 for _ in sig.open(encoding='utf-8')),
                'signal_sha256': _sha256(dst / 'signals.jsonl'),
                'pseudo_status': pseudo['status'],
                'pseudo_reason': pseudo['reason'],
            }
            restored += 1
    return restored


def run_batch(
    manifest_path: Path,
    video_root: Path,
    output_dir: Path,
    motion_cfg_path: Path,
    *,
    weights: str = 'yolov8n.pt',
    device: str = '0',
    mode: str = 'positive',
    limit: int | None = None,
    resume_from: Path | None = None,
    min_free_gb: float = 2.0,
    verify_weights_sha: bool = False,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    motion_cfg = json.loads(motion_cfg_path.read_text(encoding='utf-8'))
    videos = manifest['videos'][:limit] if limit else manifest['videos']

    cache_root = output_dir / 'caches'
    ann_root = output_dir / 'annotations'
    cache_root.mkdir(parents=True, exist_ok=True)
    ann_root.mkdir(parents=True, exist_ok=True)

    free_gb = shutil.disk_usage(output_dir).free / (1024 ** 3)
    if free_gb < min_free_gb:
        raise RuntimeError(f'Insufficient free disk space: {free_gb:.2f} GB < {min_free_gb:.2f} GB')

    weights_path = Path(weights)
    if verify_weights_sha and weights_path.is_file():
        actual_sha = _sha256(weights_path)
        if actual_sha != FROZEN_YOLOV8N_SHA256:
            raise ValueError(f'yolov8n.pt SHA mismatch: {actual_sha} != {FROZEN_YOLOV8N_SHA256}')

    checkpoint_path = output_dir / 'checkpoint_status.json'
    status = json.loads(checkpoint_path.read_text(encoding='utf-8')) if checkpoint_path.is_file() else {
        'completed': {},
        'errors': {},
    }
    restored = _import_prior_checkpoints(resume_from, cache_root, status)

    import torch
    import ultralytics
    provenance = {
        'schema_version': SCHEMA_VERSION,
        'batch_id': manifest.get('batch_id', 'batch'),
        'manifest_sha256': _sha256(manifest_path),
        'motion_config_sha256': _sha256(motion_cfg_path),
        'weights': weights,
        'weights_sha256': _sha256(weights_path) if weights_path.is_file() else 'downloaded_by_ultralytics',
        'device': device,
        'torch_version': torch.__version__,
        'ultralytics_version': ultralytics.__version__,
        'restored_from_prior': restored,
    }
    _atomic_write_text(output_dir / 'config_provenance.json', json.dumps(provenance, indent=2))

    t0 = time.time()
    skipped, processed = 0, 0
    for idx, item in enumerate(videos, 1):
        vid = item['video_id']
        vid_cache_dir = cache_root / vid
        sig_file = vid_cache_dir / 'signals.jsonl'
        meta_file = vid_cache_dir / 'pseudo_result.json'
        if vid in status['completed'] and sig_file.is_file() and meta_file.is_file():
            skipped += 1
            continue

        try:
            vpath = _resolve_video_path(video_root, item['rel_path'])
            rows, pseudo = process_single_video(item, vpath, motion_cfg, weights=weights, device=device, mode=mode)
            vid_cache_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(sig_file, ''.join(json.dumps(r) + '\n' for r in rows))
            _atomic_write_text(meta_file, json.dumps(pseudo, indent=2))
            status['completed'][vid] = {
                'frames': len(rows),
                'signal_sha256': _sha256(sig_file),
                'pseudo_status': pseudo['status'],
                'pseudo_reason': pseudo['reason'],
            }
            status['errors'].pop(vid, None)
            processed += 1
            print(f'[{idx}/{len(videos)}] OK {vid}: frames={len(rows)} pseudo={pseudo["status"]} ({pseudo["reason"]})')
        except Exception as exc:
            status['errors'][vid] = str(exc)
            print(f'[{idx}/{len(videos)}] ERR {vid}: {exc}')

        _atomic_write_text(checkpoint_path, json.dumps(status, indent=2))

    pseudo_list, uncertain_list = [], []
    reason_counts: Counter[str] = Counter()
    for item in videos:
        vid = item['video_id']
        if vid not in status['completed']:
            continue
        res = json.loads((cache_root / vid / 'pseudo_result.json').read_text(encoding='utf-8'))
        reason_counts[res['reason']] += 1
        if res['status'] == 'pseudo_label':
            pseudo_list.append(res)
        else:
            uncertain_list.append(res)

    _atomic_write_text(ann_root / 'pseudo_labels.json', json.dumps(pseudo_list, indent=2))
    _atomic_write_text(ann_root / 'uncertain_cases.json', json.dumps(uncertain_list, indent=2))

    summary = {
        'schema_version': SCHEMA_VERSION,
        'batch_id': manifest.get('batch_id', 'batch'),
        'total_requested': len(videos),
        'processed_now': processed,
        'skipped_cached': skipped,
        'restored_prior': restored,
        'completed_count': len([v for v in videos if v['video_id'] in status['completed']]),
        'error_count': len(status['errors']),
        'pseudo_label_count': len(pseudo_list),
        'uncertain_count': len(uncertain_list),
        'acceptance_rate': round(len(pseudo_list) / max(1, len(pseudo_list) + len(uncertain_list)), 4),
        'reason_breakdown': dict(reason_counts),
        'elapsed_seconds': round(time.time() - t0, 2),
    }
    _atomic_write_text(output_dir / 'batch_summary.json', json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--video-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--motion-config', type=Path, default=ROOT / 'configs/b2_motion_v2.json')
    parser.add_argument('--weights', default='yolov8n.pt')
    parser.add_argument('--device', default='0')
    parser.add_argument('--mode', choices=['positive', 'negative'], default='positive')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--resume-from', type=Path, default=None)
    parser.add_argument('--verify-weights-sha', action='store_true')
    args = parser.parse_args()

    summary = run_batch(
        args.manifest,
        args.video_root,
        args.output_dir,
        args.motion_config,
        weights=args.weights,
        device=args.device,
        mode=args.mode,
        limit=args.limit,
        resume_from=args.resume_from,
        verify_weights_sha=args.verify_weights_sha,
    )
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
