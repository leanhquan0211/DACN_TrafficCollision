"""Phase 7: End-to-End Video Replay & Pair-Aware Evaluation for T0-MLP, B3-GRU, and B2 Motion Rules.

Evaluates trained verifiers (`t0_last`, `t0_agg`, `b3_gru`, `b3_gru_time_aware`) against `B2 Motion Rules`
using the exact same causal candidate pool, `AlertFSM` (`confirm_frames=2`, `rearm_low_frames=2`),
`SceneAlerts(quiet=30)`, and official `score_episode_window` policy.

Clearly separates:
1. Held-out Validation Subset (`v021` `val` videos + unassigned normal videos not used in `train`)
2. Gold 7 Verified Pair Subset (`data/reviews/b2_pair_visual_review_v2.json`, reporting train vs val split membership)
3. Full 112-Video `v011` Development Benchmark (for direct apples-to-apples comparison with historical B2 reports)
4. End-to-End Real MP4 Execution Check (`data_samples/cadp/cadp_001407_clean_display20fps.mp4`) from raw pixels -> YOLO -> ByteTrack -> MotionFeatures -> LearnedVerifierAdapter.
"""
from __future__ import annotations

import argparse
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
from src.data_preparation import sha256_file
from src.expanded_event_evaluator import REFERENCE_ROLES, aggregate, score_episode_window
from src.learned_verifier_inference import LearnedVerifierAdapter
from src.motion_features import MotionFeatures
from src.storage_paths import artifact_path, output_path
from src.video_pipeline import VEHICLE_NAMES


def _run_end_to_end_mp4_check(adapters: dict[str, LearnedVerifierAdapter], max_frames: int = 135) -> dict:
    """Run raw MP4 -> YOLO -> ByteTrack -> MotionFeatures -> LearnedVerifierAdapter on CADP 001407."""
    video_path = ROOT / 'data_samples/cadp/cadp_001407_clean_display20fps.mp4'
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
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open MP4 for end-to-end check: {video_path}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    features = MotionFeatures(cfg)
    for ad in adapters.values():
        ad.reset()

    t_full0 = time.perf_counter()
    frame_idx = 0
    clf_ms_by_model = {m: 0.0 for m in adapters}
    emitted_by_model = {m: [] for m in adapters}
    peak_pair_by_model = {m: {'score': 0.0, 'frame': None, 'track_ids': None} for m in adapters}

    while frame_idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        pts_s = frame_idx / fps
        item, _ = track_frame(yolo, features, cfg, device, classes, frame_idx, frame)
        b2_details = {
            'tracks': item['tracks'],
            'candidates': item['candidates'],
            'missing_track_ids': item['missing_track_ids'],
        }
        for m, ad in adapters.items():
            out = ad.step_frame('cadp_001407_e2e', frame_idx, pts_s, b2_details)
            clf_ms_by_model[m] += out['classifier_ms']
            for ev in out['emitted']:
                emitted_by_model[m].append({
                    'frame': ev['confirmation_frame'],
                    'timestamp_s': round(pts_s, 3),
                    'track_ids': ev['track_ids'],
                    'score': round(ev['score'], 4),
                })
            for ps in out['pair_scores']:
                if ps['score'] > peak_pair_by_model[m]['score']:
                    peak_pair_by_model[m] = {
                        'score': round(ps['score'], 4),
                        'frame': frame_idx,
                        'track_ids': ps['track_ids'],
                    }
        frame_idx += 1

    cap.release()
    total_ms = (time.perf_counter() - t_full0) * 1000.0
    base_pipeline_ms_per_frame = (total_ms - sum(clf_ms_by_model.values())) / max(1, frame_idx)

    return {
        'video': str(video_path.relative_to(ROOT)).replace('\\', '/'),
        'device': device,
        'frames_processed': frame_idx,
        'base_yolo_bytetrack_motion_ms_per_frame': round(base_pipeline_ms_per_frame, 3),
        'per_model': {
            m: {
                'classifier_ms_per_frame': round(clf_ms_by_model[m] / max(1, frame_idx), 4),
                'full_pipeline_ms_per_frame': round(
                    base_pipeline_ms_per_frame + (clf_ms_by_model[m] / max(1, frame_idx)), 3
                ),
                'peak_pair_prediction': peak_pair_by_model[m],
                'emitted_events': emitted_by_model[m],
            }
            for m in adapters
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', default='v017_temporal_verifier_pilot')
    parser.add_argument('--threshold', type=float, default=0.50, help='AlertFSM high threshold for learned verifiers')
    args = parser.parse_args()

    out_dir = output_path(ROOT, 'shared_evaluation', args.version)
    if out_dir.exists():
        raise FileExistsError(f'Target shared_evaluation version already exists: {out_dir}')

    t0_dir = output_path(ROOT, 'baseline', 'v001_exploratory_pilot', baseline='T0')
    b3_dir = output_path(ROOT, 'baseline', 'v001_exploratory_pilot', baseline='B3')

    fsm_cfg = {
        'version': 'pair-fsm-rearm-v2',
        'high': float(args.threshold),
        'low': 0.25,
        'confirm_frames': 2,
        'cooldown_frames': 0,
        'rearm_low_frames': 2,
        'missing_expire_frames': 30,
        'pre_frames': 0,
        'post_frames': 0,
    }

    adapters = {
        'T0-last MLP': LearnedVerifierAdapter('t0_last', t0_dir / 't0_last_best.pt', t0_dir / 't0_last_scaler.json', fsm_config=fsm_cfg),
        'T0-agg MLP': LearnedVerifierAdapter('t0_agg', t0_dir / 't0_agg_best.pt', t0_dir / 't0_agg_scaler.json', fsm_config=fsm_cfg),
        'B3-GRU (8-frame)': LearnedVerifierAdapter('b3_gru', b3_dir / 'b3_gru_best.pt', b3_dir / 'b3_gru_scaler.json', fsm_config=fsm_cfg),
        'B3-GRU (time-aware)': LearnedVerifierAdapter('b3_gru_time_aware', b3_dir / 'b3_gru_time_aware_best.pt', b3_dir / 'b3_gru_time_aware_scaler.json', fsm_config=fsm_cfg),
    }

    # Load v021 split membership so we strictly separate train vs held-out val/unseen videos
    v021_records = json.loads((ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready/temporal_data.json').read_text(encoding='utf-8'))['records']
    train_vids = {r['video_id'] for r in v021_records if r['split'] == 'train'}
    val_vids = {r['video_id'] for r in v021_records if r['split'] == 'val'}

    v011_path = output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json'
    v011_report = json.loads(v011_path.read_text(encoding='utf-8'))
    policy = v011_report['policy']

    reviewed = checked_read(ROOT / 'data/reviews/b2_pair_visual_review_v2.json', REVIEW_SHA)
    gold_truth = {row['video']: row for row in reviewed['decisions'] if row['status'] == 'verified'}

    scored_videos = []
    clf_ms_totals = {m: 0.0 for m in adapters}
    total_frames_replayed = 0
    candidate_at_onset_count = 0
    positive_eval_videos = 0

    pair_cases = []

    for v in v011_report['videos']:
        if v.get('duplicate_of') or v.get('role') in REFERENCE_ROLES or v.get('scoring_note'):
            continue
        info, rows, pts = load_video(v)
        quiet = info.get('scene_rearm_quiet_frames', 30)
        total_frames_replayed += len(rows)

        if v['label'] != 'negative':
            positive_eval_videos += 1
            onset = int(v['onset'])
            if onset < len(rows) and rows[onset]['b2_details']['candidates']:
                candidate_at_onset_count += 1

        # 1. B2 Motion Rules baseline (exact replay)
        b2_flags = [r['B2']['active'] for r in rows]
        b2_res = score_episode_window(v, pts, b2_flags, scene_edges(rows, b2_flags, quiet), policy)
        v_methods = {'B2 Motion Rules': b2_res}

        # 2. Learned verifiers (T0-last, T0-agg, B3-GRU 8f, B3-GRU time-aware)
        active_pairs_by_model_frame = {m: [] for m in adapters}
        for m, ad in adapters.items():
            ad.reset()
            flags = []
            for row, t in zip(rows, pts, strict=True):
                step_out = ad.step_frame(v['id'], row['frame_index'], t, row['b2_details'])
                clf_ms_totals[m] += step_out['classifier_ms']
                flags.append(step_out['active'])
                active_pairs_by_model_frame[m].append(step_out['active_pairs'])
            episodes = scene_edges(rows, flags, quiet)
            v_methods[m] = score_episode_window(v, pts, flags, episodes, policy)

        v_copy = dict(v)
        v_copy['methods'] = v_methods
        v_copy['v021_membership'] = (
            'train' if v['id'] in train_vids else ('val' if v['id'] in val_vids else 'heldout_unassigned')
        )
        scored_videos.append(v_copy)

        # Pair-aware evaluation on the 7 manually verified gold events
        if v['id'] in gold_truth:
            truth = gold_truth[v['id']]
            ids = sorted(truth['track_ids'])
            first, last = truth['reviewed_frames']
            onset = v['onset']
            at_frame = [
                f for f in range(first, last + 1)
                if any(p['track_ids'] == ids for p in rows[f]['b2_details']['candidates'])
            ]
            for m_name, m_res in v_methods.items():
                if m_name == 'B2 Motion Rules':
                    def at_edge(a):
                        return [p['track_ids'] for p in rows[a['frame']]['B2']['active_pairs']]
                else:
                    ap_frames = active_pairs_by_model_frame[m_name]
                    def at_edge(a, _ap=ap_frames):
                        return [p['track_ids'] for p in _ap[a['frame']]]
                details = score_pair(ids, m_res['alerts'], at_edge)
                counts = Counter(mark['outcome'] for mark in details)
                pair_cases.append({
                    'video': v['id'],
                    'v021_split': v_copy['v021_membership'],
                    'method': m_name,
                    'truth_pair': ids,
                    'impact_frame': onset,
                    'candidate_at_impact': onset in at_frame,
                    'any_time_match': any(mark['in_window'] for mark in details),
                    'correct_pair_tp': counts['correct_pair_tp'],
                    'correct_pair_duplicates': counts['correct_pair_duplicate'],
                    'wrong_pair_in_window': counts['in_window_wrong_pair'],
                    'same_pair_outside_window': counts['correct_pair_outside_window'],
                })

    method_names = ['B2 Motion Rules', *adapters.keys()]

    # Aggregate 1: Held-out videos (not in v021 train split: includes v021 val positive/negative videos + unassigned negatives incl. 5 TAD/test/normal)
    heldout_videos = [v for v in scored_videos if v['v021_membership'] != 'train']
    heldout_summary = {m: aggregate(heldout_videos, m) for m in method_names}

    # Aggregate 2: Strictly v021 val videos only
    val_only_videos = [v for v in scored_videos if v['v021_membership'] == 'val']
    val_only_summary = {m: aggregate(val_only_videos, m) for m in method_names}

    # Aggregate 3: Full 103 scored videos in v011 development batch (with train/val note)
    full_v011_summary = {m: aggregate(scored_videos, m) for m in method_names}

    # Aggregate 4: 5 reserved TAD/test/normal clips (false alerts & FP/hour on untouched normal test clips)
    tad_test_normal_videos = [
        v for v in scored_videos
        if v['dataset'] == 'TAD' and v['label'] == 'negative' and 'test/normal' in v.get('path', '').replace('\\', '/')
    ]
    tad_test_summary = {m: aggregate(tad_test_normal_videos, m) for m in method_names} if tad_test_normal_videos else {}

    # Aggregate 5: Correct-pair recall on the 7 gold events (overall and split by train vs val)
    gold_pair_summary = {}
    for m in method_names:
        m_cases = [c for c in pair_cases if c['method'] == m]
        val_cases = [c for c in m_cases if c['v021_split'] != 'train']
        gold_pair_summary[m] = {
            'total_gold_events': len(m_cases),
            'candidate_at_impact': sum(int(c['candidate_at_impact']) for c in m_cases),
            'any_time_tp': sum(int(c['any_time_match']) for c in m_cases),
            'correct_pair_tp': sum(c['correct_pair_tp'] for c in m_cases),
            'correct_pair_event_recall': round(sum(1 for c in m_cases if c['correct_pair_tp'] > 0) / max(1, len(m_cases)), 4),
            'wrong_pair_in_window': sum(c['wrong_pair_in_window'] for c in m_cases),
            'heldout_val_gold_events': len(val_cases),
            'heldout_val_correct_pair_tp': sum(1 for c in val_cases if c['correct_pair_tp'] > 0),
        }

    # Run end-to-end raw MP4 check on CADP 001407
    e2e_check = _run_end_to_end_mp4_check(adapters)

    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / 'artifact_identity.json').write_text(
        json.dumps(
            {
                'name': 'T0/B3 Learned Verifier Video Replay & Pair-Aware Pilot Evaluation',
                'kind': 'shared_evaluation',
                'version': args.version,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding='utf-8',
    )

    report = {
        'schema_version': 'temporal-verifier-video-eval-v1',
        'scope_disclaimer': 'EXPLORATORY PILOT EVALUATION: Connects T0-MLP and B3-GRU pilot checkpoints to the causal B2 streaming pipeline. Held-out metrics (excluding v021 train videos) are reported separately from full v011 development replay.',
        'candidate_coverage_v011_scored_positives': {
            'positive_videos': positive_eval_videos,
            'candidate_present_at_exact_onset': candidate_at_onset_count,
            'candidate_coverage_rate': round(candidate_at_onset_count / max(1, positive_eval_videos), 4),
        },
        'classifier_replay_latency_ms_per_frame': {
            m: round(clf_ms_totals[m] / max(1, total_frames_replayed), 4) for m in adapters
        },
        'end_to_end_mp4_verification': e2e_check,
        'heldout_non_train_video_evaluation': heldout_summary,
        'v021_val_split_video_evaluation': val_only_summary,
        'reserved_tad_test_normal_5_clips': tad_test_summary,
        'gold_7_verified_pair_evaluation': {
            'summary_by_method': gold_pair_summary,
            'cases': pair_cases,
        },
        'full_v011_development_103_scored_videos': full_v011_summary,
    }

    (out_dir / 'evaluation_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    csv_rows(
        out_dir / 'heldout_comparison.csv',
        [{'subset': 'heldout_non_train', 'method': m, **{k: v for k, v in st.items() if k != 'point_probes'}} for m, st in heldout_summary.items()],
    )
    csv_rows(out_dir / 'gold_pair_cases.csv', pair_cases)

    print(json.dumps({
        'heldout_non_train': {
            m: {
                'videos': st['videos'],
                'evaluable_events': st['evaluable_events'],
                'tp': st['tp'],
                'fn': st['fn'],
                'fp': st['fp'],
                'precision': round(st['precision'], 4) if st['precision'] is not None else None,
                'recall': round(st['recall'], 4) if st['recall'] is not None else None,
                'f1': round(st['f1'], 4) if st['f1'] is not None else None,
                'fp_per_hour': round(st['false_alerts_per_hour'], 2) if st['false_alerts_per_hour'] is not None else None,
                'mean_delay_s': round(st['mean_delay_seconds'], 3) if st['mean_delay_seconds'] is not None else None,
            }
            for m, st in heldout_summary.items()
        },
        'gold_7_pair_recall': gold_pair_summary,
        'end_to_end_mp4_latency': e2e_check['per_model'],
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
