"""Section 6 & 7: Shared-Cache 9-Config Evaluator & Local/Kaggle GPU Parity Exporter.

Each unique video runs B0 (yolov8s@960, FP32, conf=0.27) + B2 (yolov8n@640 + ByteTrack + MotionFeatures) ONCE
into a shared per-frame cache, then replays all 9 locked configurations with identical protocol.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_b2_motion import track_frame
from src.fusion_verifier import fuse_frame_scores
from src.learned_verifier_inference import LearnedVerifierAdapter
from src.motion_features import MotionFeatures
from src.pair_event_decision import PairEpisodeDedupTracker
from src.video_pipeline import VEHICLE_NAMES


def extract_shared_cache(video_path: Path, cache_path: Path, base_cfg: dict, veh_model, app_model, veh_classes: list[int], b2_cfg: dict, device: str, *, max_frames: int | None = None) -> list[dict]:
    """Extract B0 + B2/ByteTrack/MotionFeatures once per unique video with exact locked settings."""
    if cache_path.is_file():
        return [json.loads(line) for line in cache_path.read_text(encoding='utf-8').splitlines() if line.strip()]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {video_path}')
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    mf = MotionFeatures(b2_cfg)
    if hasattr(veh_model, 'predictor') and veh_model.predictor is not None and hasattr(veh_model.predictor, 'trackers'):
        delattr(veh_model.predictor, 'trackers')

    b1_hist: list[bool] = []
    b1_ema = 0.0
    rows = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_s = idx / fps
        app_res = app_model.predict(
            frame,
            imgsz=int(base_cfg['b0_imgsz']),
            conf=float(base_cfg['b0_conf']),
            iou=float(base_cfg['b0_nms_iou']),
            max_det=int(base_cfg['b0_max_det']),
            device=device,
            verbose=False,
        )
        b0_boxes = []
        b0_max_conf = 0.0
        if app_res and app_res[0].boxes is not None and len(app_res[0].boxes) > 0:
            for bb, cf in zip(app_res[0].boxes.xyxyn.cpu().tolist(), app_res[0].boxes.conf.cpu().tolist()):
                b0_boxes.append({'bbox_norm': [float(v) for v in bb], 'confidence': float(cf)})
                b0_max_conf = max(b0_max_conf, float(cf))

        b0_on = b0_max_conf >= float(base_cfg['b0_conf'])
        b1_hist.append(b0_on)
        if len(b1_hist) > int(base_cfg['b1_window_n']):
            b1_hist.pop(0)
        b1_ema = float(base_cfg['b1_ema_alpha']) * b0_max_conf + (1.0 - float(base_cfg['b1_ema_alpha'])) * b1_ema
        b1_on = sum(1 for x in b1_hist if x) >= int(base_cfg['b1_k'])

        b2_details, _ = track_frame(veh_model, mf, b2_cfg, device, veh_classes, idx, frame)
        rows.append({
            'frame_index': idx,
            'timestamp_s': round(t_s, 6),
            'source_fps': fps,
            'B0': {'active': b0_on, 'max_confidence': round(b0_max_conf, 6), 'boxes': b0_boxes},
            'B1': {'active': b1_on, 'kofn_on': b1_on, 'ema_score': round(b1_ema, 6), 'boxes_at_frame': b0_boxes},
            'b2_details': b2_details,
        })
        idx += 1
        if max_frames is not None and idx >= max_frames:
            break
    cap.release()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    return rows


def replay_9_configs_from_cache(vid: str, rows: list[dict], base_cfg: dict, adapters: dict[str, LearnedVerifierAdapter]) -> dict[str, dict]:
    """Replay all 9 locked configurations deterministically from shared detector/tracker cache."""
    # Pre-score learned verifiers once per frame
    learned_scores: dict[str, list[list[dict]]] = {}
    for mkey, ad in adapters.items():
        ad.reset()
        learned_scores[mkey] = [ad.step_frame(vid, r['frame_index'], r['timestamp_s'], r['b2_details'])['pair_scores'] for r in rows]

    def _b2_ps(r: dict) -> list[dict]:
        return [{'track_ids': [int(x) for x in c['track_ids']], 'score': float(c['rule_score'])} for c in r['b2_details'].get('candidates', [])]

    configs_spec = [
        ('B0', 'b0', None, None, float(base_cfg['b0_conf'])),
        ('B1', 'b1', None, None, 0.50),
        ('B2', 'b2', None, None, 0.50),
        ('E3_T0_last', 't0_last', None, None, 0.50),
        ('E3_T0_agg', 't0_agg', None, None, 0.50),
        ('E3_B3_GRU', 'b3_gru', None, None, 0.50),
        ('E3_B3_TimeAware', 'b3_gru_time_aware', None, None, 0.50),
        ('Secondary_F3_OOF_T0_last_thr0.70', 't0_last', 'F3_OOF_Logistic', base_cfg['f3_weights'], 0.70),
        ('Primary_F0_AND_B3_GRU_thr0.60', 'b3_gru', 'F0_AND', None, 0.60),
    ]

    out = {}
    for cname, src_key, fmode, f3w, thr in configs_spec:
        tr = PairEpisodeDedupTracker(
            high=thr, low=float(base_cfg['low_threshold']),
            confirm_frames=int(base_cfg['confirm_frames']), time_normalized=True,
            dedup_window_s=float(base_cfg['dedup_window_s']), max_center_dist_norm=float(base_cfg['max_center_dist_norm']),
        )
        events = []
        frame_scores = []
        inc_cnt = 0
        for fi, r in enumerate(rows):
            if src_key in ('b0', 'b1'):
                active = bool(r['B0']['active']) if src_key == 'b0' else bool(r['B1']['kofn_on'])
                frame_scores.append(r['B0']['max_confidence'] if src_key == 'b0' else r['B1']['ema_score'])
                if active and inc_cnt == 0:
                    inc_cnt += 1
                    events.append({'frame_index': r['frame_index'], 'timestamp_s': r['timestamp_s'], 'track_ids': [], 'confidence': frame_scores[-1]})
                continue
            ps = _b2_ps(r) if src_key == 'b2' else learned_scores[src_key][fi]
            if fmode == 'F3_OOF_Logistic' and f3w is not None:
                b0_c = float(r['B0']['max_confidence'])
                b1_on = bool(r['B1']['kofn_on'])
                app_s = max(float(r['B1']['ema_score']), 0.55 if b1_on else b0_c * 0.8)
                wm, wa, bias = f3w
                ps = [{'track_ids': p['track_ids'], 'score': 1.0 / (1.0 + math.exp(-(wm * float(p['score']) + wa * app_s + bias)))} for p in ps]
            elif fmode == 'F0_AND':
                ps, _ = fuse_frame_scores(r, ps, mode='F0_AND')
            frame_scores.append(max((p['score'] for p in ps), default=0.0))
            tr.step_with_tracks(r['frame_index'], r['timestamp_s'], ps, r['b2_details'].get('tracks', []))
            while inc_cnt < len(tr.incidents):
                inc = tr.incidents[inc_cnt]
                inc_cnt += 1
                events.append({'frame_index': inc['frame_index'], 'timestamp_s': round(inc['timestamp_s'], 4), 'track_ids': inc.get('track_ids', []), 'confidence': round(float(inc.get('score', 0.0)), 4)})
        out[cname] = {'events': events, 'max_frame_score': round(max(frame_scores, default=0.0), 6), 'frame_scores_head10': [round(x, 6) for x in frame_scores[:10]]}
    return out


def _build_models(base_cfg: dict):
    from ultralytics import YOLO
    device = '0' if torch.cuda.is_available() else 'cpu'
    b2_cfg = json.loads((ROOT / base_cfg['b2_config']).read_text(encoding='utf-8'))
    veh_model = YOLO(str(ROOT / b2_cfg['model']))
    app_model = YOLO(str(ROOT / base_cfg['b0_checkpoint']))
    veh_classes = [int(k) for k, v in veh_model.names.items() if str(v).lower() in VEHICLE_NAMES]
    adapters = {
        't0_last': LearnedVerifierAdapter('t0_last', ROOT / 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_best.pt', ROOT / 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_scaler.json'),
        't0_agg': LearnedVerifierAdapter('t0_agg', ROOT / 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_agg_best.pt', ROOT / 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_agg_scaler.json'),
        'b3_gru': LearnedVerifierAdapter('b3_gru', ROOT / 'outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/b3_gru_best.pt', ROOT / 'outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/b3_gru_scaler.json'),
        'b3_gru_time_aware': LearnedVerifierAdapter('b3_gru_time_aware', ROOT / 'outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/b3_gru_time_aware_best.pt', ROOT / 'outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/b3_gru_time_aware_scaler.json'),
    }
    return b2_cfg, veh_model, app_model, veh_classes, adapters, device


def main() -> None:
    parser = argparse.ArgumentParser(description='Shared-cache 9-config evaluator & dev parity exporter.')
    parser.add_argument('--dev-parity', action='store_true', help='Run parity export on CADP_001407 & MVI_20011 dev samples.')
    parser.add_argument('--dev-parity-out', default='.tmp/parity_local.json', help='Output JSON path for parity check.')
    parser.add_argument('--confirm-open-locked-cohort', action='store_true', help='Required to run on Cohort B / Cohort C.')
    parser.add_argument('--manifest', default='outputs/data_audits/v032_final_eval_scope_lock/cohort_c_independent_car_to_car.json')
    parser.add_argument('--track', default='strict_event', choices=['strict_event', 'video_level', 'all'], help='Track key when manifest uses final-eval-manifest-v2.')
    parser.add_argument('--cache-dir', default='outputs/shared_evaluation/v029_shared_detector_cache')
    parser.add_argument('--out-dir', default='outputs/shared_evaluation/v029_kaggle_final_eval')
    args = parser.parse_args()

    base_cfg = json.loads((ROOT / 'configs/final_fusion_system_v1.json').read_text(encoding='utf-8'))
    b2_cfg, veh_model, app_model, veh_classes, adapters, device = _build_models(base_cfg)

    if args.dev_parity:
        dev_samples = [
            ('cadp_001407', ROOT / 'data_samples/cadp/cadp_001407_clean_display20fps.mp4', 135),
            ('MVI_20011', ROOT / 'data_samples/ua_detrac/MVI_20011.mp4', 100),
        ]
        parity_res = {'device': device, 'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'videos': {}}
        for vid, vp, mf_cap in dev_samples:
            cpath = ROOT / '.tmp/parity_cache' / f'{vid}.jsonl'
            if cpath.is_file():
                cpath.unlink()
            rows = extract_shared_cache(vp, cpath, base_cfg, veh_model, app_model, veh_classes, b2_cfg, device, max_frames=mf_cap)
            replayed = replay_9_configs_from_cache(vid, rows, base_cfg, adapters)
            parity_res['videos'][vid] = {
                'frames': len(rows),
                'b0_active_frames': sum(1 for r in rows if r['B0']['active']),
                'b2_cand_frames': sum(1 for r in rows if r['b2_details']['candidates']),
                'configs': replayed,
            }
        out_p = ROOT / args.dev_parity_out
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(parity_res, indent=2), encoding='utf-8')
        print(json.dumps({'parity_export': str(out_p), 'device': parity_res['device'], 'cadp_primary_events': parity_res['videos']['cadp_001407']['configs']['Primary_F0_AND_B3_GRU_thr0.60']['events']}, indent=2))
        return

    if not args.confirm_open_locked_cohort:
        raise SystemExit('BLOCKED: Final inference requires explicit --confirm-open-locked-cohort after user approval.')

    man = json.loads((ROOT / args.manifest).read_text(encoding='utf-8'))
    cache_dir = ROOT / args.cache_dir
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_p = out_dir / 'all_9_configs_predictions.jsonl'
    seen = {json.loads(ln)['video_id'] for ln in pred_p.read_text(encoding='utf-8').splitlines() if ln.strip()} if pred_p.is_file() else set()

    if man.get('schema_version') == 'final-eval-manifest-v2':
        if args.track == 'video_level' and 'positives_video_level' in man:
            items = man['positives_video_level'] + man.get('negatives', [])
        elif 'items' in man:
            items = man['items']
        else:
            items = man.get('positives', []) + man.get('negatives', [])
    elif 'tracks' in man:
        items = man['tracks'].get(args.track, man.get('all_entries', []))
    else:
        items = man.get('positives', []) + man.get('negatives', [])

    with pred_p.open('a', encoding='utf-8') as f_out:
        for item in items:
            vid = item.get('unique_source_id') or item['video_id']
            if vid in seen:
                continue
            if item.get('mp4_rel_path'):
                vp = ROOT / item['mp4_rel_path']
            else:
                vp = ROOT / ('data_raw/accident/public_selected/' + item['rel_path'] if item.get('rel_path') else 'data_raw/tad/public_selected/' + item['zip_member'])
            if not vp.is_file():
                continue
            rows = extract_shared_cache(vp, cache_dir / f'{vid}.jsonl', base_cfg, veh_model, app_model, veh_classes, b2_cfg, device)
            replayed = replay_9_configs_from_cache(vid, rows, base_cfg, adapters)
            f_out.write(json.dumps({'video_id': vid, 'source_fps': rows[0]['source_fps'] if rows else 25.0, 'frames': len(rows), 'configs': replayed}) + '\n')


if __name__ == '__main__':
    main()
