"""Phase 9: Fair Comparative Evaluation (E0 vs E2; SceneAlerts vs Pair-Level vs Time-Normalized) + Real MP4 Checks."""
from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_b2_pairs import REVIEW_SHA, checked_read, score_pair
from scripts.evaluate_precision import load_video
from scripts.run_b2_motion import track_frame
from scripts.score_expanded_development import csv_rows, scene_edges
from src.expanded_event_evaluator import REFERENCE_ROLES, aggregate, score_episode_window
from src.learned_verifier_inference import LearnedVerifierAdapter
from src.motion_features import MotionFeatures
from src.pair_event_decision import PairEpisodeTracker
from src.storage_paths import output_path
from src.video_pipeline import VEHICLE_NAMES


def _eval_model_with_decisions(
    videos: list[dict],
    adapter: LearnedVerifierAdapter,
    policy: dict,
    *,
    decision_mode: str,
) -> dict:
    """Evaluate one adapter across videos under decision_mode in {'scene', 'pair', 'pair_time_norm'}."""
    scored = []
    for v in videos:
        info, rows, pts = load_video(v)
        quiet = info.get('scene_rearm_quiet_frames', 30)
        adapter.reset()
        tracker = PairEpisodeTracker(
            high=adapter.fsm_cfg['high'],
            low=adapter.fsm_cfg['low'],
            confirm_frames=adapter.fsm_cfg['confirm_frames'],
            time_normalized=(decision_mode == 'pair_time_norm'),
        )
        flags = []
        for row, t in zip(rows, pts, strict=True):
            out = adapter.step_frame(v['id'], row['frame_index'], t, row['b2_details'])
            if decision_mode == 'scene':
                flags.append(out['active'])
            else:
                tracker.step(row['frame_index'], t, out['pair_scores'])
                flags.append(tracker.active_flags[-1])
        episodes = scene_edges(rows, flags, quiet) if decision_mode == 'scene' else tracker.episodes
        res = score_episode_window(v, pts, flags, episodes, policy)
        v_copy = dict(v)
        v_copy['methods'] = {'m': res}
        scored.append(v_copy)
    return aggregate(scored, 'm')


def _run_real_mp4_suite(adapters: dict[str, LearnedVerifierAdapter], mp4_specs: list[dict]) -> list[dict]:
    cfg_path = ROOT / 'configs/b2_motion_v2.json'
    if not cfg_path.is_file():
        cfg_path = ROOT / 'configs/b2_motion_v1.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    model_path = ROOT / cfg['model']
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'configs/ultralytics'))
    from ultralytics import YOLO

    device = '0' if torch.cuda.is_available() else 'cpu'
    yolo = YOLO(str(model_path))
    classes = [int(k) for k, v in yolo.names.items() if str(v).lower() in VEHICLE_NAMES]

    out_list = []
    for spec in mp4_specs:
        vpath = ROOT / spec['rel_path']
        if not vpath.is_file():
            continue
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        features = MotionFeatures(cfg)
        trackers = {}
        for m, ad in adapters.items():
            ad.reset()
            trackers[m] = PairEpisodeTracker(high=0.50, low=0.25, confirm_frames=2, time_normalized=True)

        t0 = time.perf_counter()
        clf_ms = {m: 0.0 for m in adapters}
        f_idx = 0
        max_f = spec.get('max_frames', 180)
        while f_idx < max_f:
            ok, frame = cap.read()
            if not ok:
                break
            pts_s = f_idx / fps
            item, _ = track_frame(yolo, features, cfg, device, classes, f_idx, frame)
            b2d = {'tracks': item['tracks'], 'candidates': item['candidates'], 'missing_track_ids': item['missing_track_ids']}
            for m, ad in adapters.items():
                out = ad.step_frame(spec['video'], f_idx, pts_s, b2d)
                clf_ms[m] += out['classifier_ms']
                trackers[m].step(f_idx, pts_s, out['pair_scores'])
            f_idx += 1
        cap.release()
        total_ms = (time.perf_counter() - t0) * 1000.0
        base_ms = (total_ms - sum(clf_ms.values())) / max(1, f_idx)
        out_list.append({
            'video': spec['video'],
            'kind': spec['kind'],
            'fps': round(fps, 2),
            'frames_processed': f_idx,
            'device': device,
            'base_yolo_bytetrack_motion_ms_per_frame': round(base_ms, 3),
            'models': {
                m: {
                    'classifier_ms_per_frame': round(clf_ms[m] / max(1, f_idx), 4),
                    'full_pipeline_ms_per_frame': round(base_ms + clf_ms[m] / max(1, f_idx), 3),
                    'pair_episodes_emitted': len(trackers[m].episodes),
                    'first_3_episodes': [
                        {'frame': e['frame_index'], 't_s': round(e['timestamp_s'], 3), 'pair': e['track_ids'], 'score': round(e['score'], 4)}
                        for e in trackers[m].episodes[:3]
                    ],
                }
                for m in adapters
            },
        })
    return out_list


def main() -> None:
    out_dir = output_path(ROOT, 'shared_evaluation', 'v020_human_verified_event_eval')
    if out_dir.exists():
        raise FileExistsError(f'Target already exists: {out_dir}')

    v024_records = json.loads((ROOT / 'outputs/data_audits/v024_human_verified_preimpact/temporal_data.json').read_text(encoding='utf-8'))['records']
    train_vids = {r['video_id'] for r in v024_records if r['split'] == 'train'}

    v011 = json.loads((output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json').read_text(encoding='utf-8'))
    policy = v011['policy']

    heldout_videos = [
        v for v in v011['videos']
        if not (v.get('duplicate_of') or v.get('role') in REFERENCE_ROLES or v.get('scoring_note'))
        and v['id'] not in train_vids
    ]

    # B2 Motion Rules baseline on heldout_videos
    b2_scored = []
    for v in heldout_videos:
        info, rows, pts = load_video(v)
        quiet = info.get('scene_rearm_quiet_frames', 30)
        b2_flags = [r['B2']['active'] for r in rows]
        v_copy = dict(v)
        v_copy['methods'] = {'m': score_episode_window(v, pts, b2_flags, scene_edges(rows, b2_flags, quiet), policy)}
        b2_scored.append(v_copy)
    b2_summary = aggregate(b2_scored, 'm')

    # Load E0 (v001_exploratory_pilot) and E2 (v002_human_verified) adapters
    t0_e0 = output_path(ROOT, 'baseline', 'v001_exploratory_pilot', baseline='T0')
    b3_e0 = output_path(ROOT, 'baseline', 'v001_exploratory_pilot', baseline='B3')
    t0_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='T0')
    b3_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='B3')

    e0_adapters = {
        'E0_T0_last': LearnedVerifierAdapter('t0_last', t0_e0 / 't0_last_best.pt', t0_e0 / 't0_last_scaler.json'),
        'E0_T0_agg': LearnedVerifierAdapter('t0_agg', t0_e0 / 't0_agg_best.pt', t0_e0 / 't0_agg_scaler.json'),
        'E0_B3_GRU': LearnedVerifierAdapter('b3_gru', b3_e0 / 'b3_gru_best.pt', b3_e0 / 'b3_gru_scaler.json'),
    }
    e2_adapters = {
        'E2_T0_last': LearnedVerifierAdapter('t0_last', t0_e2 / 't0_last_best.pt', t0_e2 / 't0_last_scaler.json'),
        'E2_T0_agg': LearnedVerifierAdapter('t0_agg', t0_e2 / 't0_agg_best.pt', t0_e2 / 't0_agg_scaler.json'),
        'E2_B3_GRU': LearnedVerifierAdapter('b3_gru', b3_e2 / 'b3_gru_best.pt', b3_e2 / 'b3_gru_scaler.json'),
        'E2_B3_TimeAware': LearnedVerifierAdapter('b3_gru_time_aware', b3_e2 / 'b3_gru_time_aware_best.pt', b3_e2 / 'b3_gru_time_aware_scaler.json'),
    }

    comparisons = {'B2_Motion_Rules_scene': b2_summary}
    for name, ad in {**e0_adapters, **e2_adapters}.items():
        for dmode in ('scene', 'pair', 'pair_time_norm'):
            comparisons[f'{name}__{dmode}'] = _eval_model_with_decisions(heldout_videos, ad, policy, decision_mode=dmode)

    # Real MP4 validation across 5 diverse clips
    mp4_specs = [
        {'video': 'CADP_001407', 'kind': 'crowded_early_warning', 'rel_path': 'data_samples/cadp/cadp_001407_clean_display20fps.mp4', 'max_frames': 135},
        {'video': 'MVI_20011', 'kind': 'normal_detrac_negative', 'rel_path': 'data_samples/ua_detrac/MVI_20011.mp4', 'max_frames': 150},
        {'video': 'D2AHpCitweI_0_00', 'kind': 'val_positive_30fps', 'rel_path': 'data_raw/accident/public_selected/real_videos/D2AHpCitweI_0_00.mp4', 'max_frames': 120},
        {'video': '9fKAb-gGLRM_0_00', 'kind': 'val_positive_21fps', 'rel_path': 'data_raw/accident/public_selected/real_videos/9fKAb-gGLRM_0_00.mp4', 'max_frames': 200},
    ]
    real_mp4_results = _run_real_mp4_suite(e2_adapters, mp4_specs)

    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / 'artifact_identity.json').write_text(
        json.dumps({'name': 'Human-Verified Event Evaluation & Decision Comparison', 'kind': 'shared_evaluation', 'version': 'v020_human_verified_event_eval'}, indent=2),
        encoding='utf-8',
    )
    report = {
        'schema_version': 'human-verified-event-eval-v1',
        'heldout_videos_count': len(heldout_videos),
        'heldout_positive_events': b2_summary['evaluable_events'],
        'heldout_negative_seconds': round(b2_summary['labeled_negative_seconds'], 2),
        'comparisons': comparisons,
        'real_mp4_validation': real_mp4_results,
    }
    (out_dir / 'evaluation_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    csv_rows(out_dir / 'event_comparison.csv', [{'variant': k, **{fk: fv for fk, fv in v.items() if fk != 'point_probes'}} for k, v in comparisons.items()])

    compact = {
        k: {
            'tp': v['tp'], 'fp': v['fp'], 'fn': v['fn'],
            'prec': round(v['precision'], 4) if v['precision'] is not None else None,
            'rec': round(v['recall'], 4) if v['recall'] is not None else None,
            'f1': round(v['f1'], 4) if v['f1'] is not None else None,
            'fp_h': round(v['false_alerts_per_hour'], 2) if v['false_alerts_per_hour'] is not None else None,
            'preexist': v['preexisting_alerts'],
            'delay_s': round(v['mean_delay_seconds'], 3) if v['mean_delay_seconds'] is not None else None,
        }
        for k, v in comparisons.items()
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
