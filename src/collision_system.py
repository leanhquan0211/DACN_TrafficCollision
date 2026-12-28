"""Phase 6: Unified Causal Traffic Collision Detection System Pipeline.

Supports MP4 files and camera/video streams with strict per-stream isolation and state reset.
Integrates:
- Appearance branch (B0 YOLO accident detector + B1 K-of-N/EMA)
- Motion branch (YOLO vehicle detector + ByteTrack + MotionFeatures + B2 candidates)
- Learned verifier (T0-last, T0-agg, B3-GRU, or B3-TimeAware)
- Fusion (F0_AND, F1_Confirm, F2_SpatialAssoc, F3_OOF_Logistic, F_OR)
- Pair episodes, Incident association & Notification deduplication (PairEpisodeDedupTracker)
- Event logging + Evidence JPEG image & MP4 clip export
"""
from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import torch

from scripts.run_b2_motion import track_frame
from src.fusion_verifier import fuse_frame_scores
from src.learned_verifier_inference import LearnedVerifierAdapter
from src.motion_features import MotionFeatures
from src.pair_event_decision import PairEpisodeDedupTracker
from src.video_pipeline import VEHICLE_NAMES


class CausalCollisionStreamProcessor:
    """Isolated, strictly causal per-stream collision detector."""

    def __init__(self, config: dict[str, Any], root: Path) -> None:
        self.config = config
        self.root = root
        self.mode = str(config.get('mode', 'fusion')).lower()
        self.device = str(config.get('device', '0' if torch.cuda.is_available() else 'cpu'))

        # Vehicle detector + ByteTrack (Motion branch)
        self.b2_cfg = json.loads((root / config['b2_config']).read_text(encoding='utf-8'))
        from ultralytics import YOLO
        self.veh_model = YOLO(str(root / self.b2_cfg['model']))
        self.veh_classes = [int(k) for k, v in self.veh_model.names.items() if str(v).lower() in VEHICLE_NAMES]

        # Appearance detector (B0) if needed
        self.app_model = None
        if self.mode in ('b0', 'b1', 'fusion'):
            self.app_model = YOLO(str(root / config['b0_checkpoint']))

        # Learned verifier (T0/B3) if needed
        self.verifier = None
        if self.mode in ('t0', 'b3', 'fusion') and config.get('verifier_checkpoint'):
            self.verifier = LearnedVerifierAdapter(
                config['verifier_mode'],
                root / config['verifier_checkpoint'],
                root / config['verifier_scaler'],
            )

        self.reset()

    def reset(self) -> None:
        """Reset all per-stream causal states."""
        self.motion_features = MotionFeatures(self.b2_cfg)
        if self.verifier is not None:
            self.verifier.reset()
        # Reset ByteTrack tracker state on ultralytics model if initialized
        if hasattr(self.veh_model, 'predictor') and self.veh_model.predictor is not None:
            if hasattr(self.veh_model.predictor, 'trackers'):
                delattr(self.veh_model.predictor, 'trackers')
        self.b1_hist: deque[bool] = deque(maxlen=int(self.config.get('b1_window_n', 5)))
        self.b1_ema: float = 0.0
        self.tracker = PairEpisodeDedupTracker(
            high=float(self.config.get('high_threshold', 0.60)),
            low=float(self.config.get('low_threshold', 0.25)),
            confirm_frames=int(self.config.get('confirm_frames', 2)),
            time_normalized=True,
            dedup_window_s=float(self.config.get('dedup_window_s', 1.50)),
            max_center_dist_norm=float(self.config.get('max_center_dist_norm', 0.22)),
        )
        self.active_incident_count = 0

    def step_frame(self, stream_id: str, frame_index: int, timestamp_s: float, frame_bgr: Any) -> dict[str, Any]:
        """Process one frame causally and return per-frame signals + newly opened incidents."""
        h, w = frame_bgr.shape[:2]
        t0 = time.perf_counter()

        # 1. Appearance branch (B0 + B1)
        b0_boxes: list[dict[str, Any]] = []
        b0_max_conf = 0.0
        app_ms = 0.0
        if self.app_model is not None:
            ta = time.perf_counter()
            app_res = self.app_model.predict(
                frame_bgr,
                imgsz=int(self.config.get('b0_imgsz', 960)),
                conf=float(self.config.get('b0_conf', 0.27)),
                iou=float(self.config.get('b0_nms_iou', 0.70)),
                max_det=int(self.config.get('b0_max_det', 100)),
                device=self.device,
                verbose=False,
            )
            if torch.cuda.is_available() and self.device != 'cpu':
                torch.cuda.synchronize()
            app_ms = (time.perf_counter() - ta) * 1000.0
            if app_res and app_res[0].boxes is not None and len(app_res[0].boxes) > 0:
                xyxyn = app_res[0].boxes.xyxyn.cpu().tolist()
                confs = app_res[0].boxes.conf.cpu().tolist()
                for bb, cf in zip(xyxyn, confs):
                    b0_boxes.append({'bbox_norm': [float(v) for v in bb], 'confidence': float(cf)})
                    b0_max_conf = max(b0_max_conf, float(cf))

        b0_on = b0_max_conf >= float(self.config.get('b0_conf', 0.27))
        self.b1_hist.append(b0_on)
        b1_k = int(self.config.get('b1_k', 3))
        b1_alpha = float(self.config.get('b1_ema_alpha', 0.40))
        self.b1_ema = b1_alpha * b0_max_conf + (1.0 - b1_alpha) * self.b1_ema
        b1_on = sum(1 for x in self.b1_hist if x) >= b1_k

        # 2. Motion branch (YOLO vehicle + ByteTrack + MotionFeatures)
        det_ms = 0.0
        motion_ms = 0.0
        b2_details: dict[str, Any] = {'tracks': [], 'candidates': []}
        if self.mode in ('b2', 't0', 'b3', 'fusion'):
            td = time.perf_counter()
            b2_details, _ = track_frame(
                self.veh_model, self.motion_features, self.b2_cfg,
                self.device, self.veh_classes, frame_index, frame_bgr,
            )
            if torch.cuda.is_available() and self.device != 'cpu':
                torch.cuda.synchronize()
            det_ms = (time.perf_counter() - td) * 1000.0
            motion_ms = 0.0

        row = {
            'frame_index': frame_index,
            'B0': {'active': b0_on, 'max_confidence': b0_max_conf, 'boxes': b0_boxes},
            'B1': {'active': b1_on, 'kofn_on': b1_on, 'ema_score': self.b1_ema, 'boxes_at_frame': b0_boxes},
            'b2_details': b2_details,
        }

        # 3. Learned Verifier
        clf_ms = 0.0
        if self.verifier is not None:
            tc = time.perf_counter()
            vout = self.verifier.step_frame(stream_id, frame_index, timestamp_s, b2_details)
            clf_ms = (time.perf_counter() - tc) * 1000.0
            pair_scores = vout['pair_scores']
        else:
            pair_scores = [
                {'track_ids': [int(x) for x in c['track_ids']], 'score': float(c['rule_score'])}
                for c in b2_details.get('candidates', [])
            ]

        # 4. Fusion
        fus_ms = 0.0
        app_fb = False
        if self.mode == 'fusion':
            tf = time.perf_counter()
            fmode = str(self.config.get('fusion_mode', 'F0_AND'))
            if fmode == 'F3_OOF_Logistic':
                w_m, w_a, bias = self.config.get('f3_weights', [4.0, 1.5, -3.0])
                app_s = max(self.b1_ema, 0.55 if b1_on else b0_max_conf * 0.8)
                pair_scores = [
                    {
                        'track_ids': p['track_ids'],
                        'score': 1.0 / (1.0 + math.exp(-(float(w_m) * float(p['score']) + float(w_a) * app_s + float(bias)))),
                    }
                    for p in pair_scores
                ]
            else:
                pair_scores, app_fb = fuse_frame_scores(row, pair_scores, mode=fmode)
            fus_ms = (time.perf_counter() - tf) * 1000.0

        # 5. PairEpisode + Incident Association + Dedup
        tdec = time.perf_counter()
        if self.mode in ('b0', 'b1'):
            active_now = b0_on if self.mode == 'b0' else b1_on
            new_incidents: list[dict[str, Any]] = []
            if active_now and self.active_incident_count == 0:
                self.active_incident_count += 1
                new_incidents.append({
                    'event_id': f'{stream_id}_ev_{self.active_incident_count:03d}',
                    'frame_index': frame_index,
                    'timestamp_s': round(timestamp_s, 4),
                    'track_ids': [],
                    'confidence': round(b0_max_conf if self.mode == 'b0' else self.b1_ema, 4),
                    'accident_region_norm': b0_boxes[0]['bbox_norm'] if b0_boxes else None,
                })
        else:
            self.tracker.step_with_tracks(frame_index, timestamp_s, pair_scores, b2_details.get('tracks', []))
            new_incidents = []
            while self.active_incident_count < len(self.tracker.incidents):
                inc = self.tracker.incidents[self.active_incident_count]
                self.active_incident_count += 1
                tmap = {int(t['track_id']): t['bbox_norm'] for t in b2_details.get('tracks', []) if t.get('observed', True)}
                tids = inc.get('track_ids', [])
                boxes = [tmap[tid] for tid in tids if tid in tmap]
                region = (
                    [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
                    if boxes else (b0_boxes[0]['bbox_norm'] if b0_boxes else None)
                )
                new_incidents.append({
                    'event_id': f'{stream_id}_ev_{self.active_incident_count:03d}',
                    'frame_index': frame_index,
                    'timestamp_s': round(timestamp_s, 4),
                    'track_ids': tids,
                    'confidence': round(float(inc.get('score', inc.get('peak_score', 0.0))), 4),
                    'accident_region_norm': region,
                    'b0_max_conf': round(b0_max_conf, 4),
                    'b1_on': b1_on,
                })
        dec_ms = (time.perf_counter() - tdec) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        return {
            'frame_index': frame_index,
            'timestamp_s': round(timestamp_s, 4),
            'new_incidents': new_incidents,
            'suppressed_duplicates_total': len(self.tracker.suppressed_duplicates),
            'timings_ms': {
                'app': app_ms, 'det_track': det_ms, 'motion': motion_ms,
                'clf': clf_ms, 'fusion': fus_ms, 'decision': dec_ms, 'total': total_ms,
            },
        }


def run_video_or_stream(
    source: str | int,
    stream_id: str,
    processor: CausalCollisionStreamProcessor,
    out_dir: Path,
    *,
    max_frames: int | None = None,
    save_evidence: bool = True,
) -> dict[str, Any]:
    """Run causal detection on an MP4 path or camera stream index and save evidence + event log."""
    processor.reset()
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video/stream source: {source}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    ev_dir = out_dir / stream_id
    if save_evidence:
        ev_dir.mkdir(parents=True, exist_ok=True)

    ring: deque[tuple[int, Any]] = deque(maxlen=int(fps * 2.0) + 10)
    events: list[dict[str, Any]] = []
    timings: list[dict[str, float]] = []
    idx = 0
    ev_ms_total = 0.0

    while True:
        td0 = time.perf_counter()
        ok, frame = cap.read()
        decode_ms = (time.perf_counter() - td0) * 1000.0
        if not ok:
            break
        t_s = idx / fps
        ring.append((idx, frame.copy() if save_evidence else None))
        res = processor.step_frame(stream_id, idx, t_s, frame)
        res['timings_ms']['decode'] = decode_ms
        timings.append(res['timings_ms'])

        for ev in res['new_incidents']:
            if save_evidence:
                te0 = time.perf_counter()
                img_p = ev_dir / f"{ev['event_id']}_f{idx:05d}.jpg"
                vis = frame.copy()
                reg = ev.get('accident_region_norm')
                if reg:
                    cv2.rectangle(vis, (int(reg[0] * w), int(reg[1] * h)), (int(reg[2] * w), int(reg[3] * h)), (0, 0, 255), 3)
                cv2.putText(vis, f"{ev['event_id']} conf={ev['confidence']:.2f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                cv2.imwrite(str(img_p), vis)
                clip_p = ev_dir / f"{ev['event_id']}_f{idx:05d}.mp4"
                vw = cv2.VideoWriter(str(clip_p), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                for _, rf in ring:
                    if rf is not None:
                        vw.write(rf)
                vw.release()
                ev['evidence_image'] = str(img_p)
                ev['evidence_clip'] = str(clip_p)
                ev_ms_total += (time.perf_counter() - te0) * 1000.0
            events.append(ev)

        idx += 1
        if max_frames is not None and idx >= max_frames:
            break

    cap.release()
    if save_evidence:
        (ev_dir / 'events.json').write_text(json.dumps(events, indent=2, ensure_ascii=False), encoding='utf-8')
    return {
        'stream_id': stream_id,
        'source_fps': fps,
        'frames_processed': idx,
        'events': events,
        'suppressed_duplicates': len(processor.tracker.suppressed_duplicates),
        'evidence_overhead_ms_total': round(ev_ms_total, 2),
        'timings_ms': timings,
    }
