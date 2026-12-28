"""Phase 8.3 & Preflight Section 5: Locked Independent Final Evaluation Runner.

Supports:
- `--dry-run`: Validates lock hashes, manifests, dependencies, and runs a 1-video dev smoke test (CADP_001407).
- `--confirm-open-locked-cohort`: Executes locked evaluation across B0, B1, B2, E3_T0_last, E3_B3_GRU,
  Secondary F3_OOF_Logistic__E3_T0_last__thr0.70, and Primary F0_AND__E3_B3_GRU__thr0.60.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.collision_system import CausalCollisionStreamProcessor, run_video_or_stream
from src.expanded_event_evaluator import aggregate, score_episode_window
from src.storage_paths import output_path


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def validate_lock(locked: dict) -> dict[str, bool]:
    checks = {
        'system_config': _sha256(ROOT / locked['system_config_path']) == locked['system_config_sha256'],
        'B0_ckpt': _sha256(ROOT / locked['checkpoints']['B0_yolov8s_960']['path']) == locked['checkpoints']['B0_yolov8s_960']['sha256'],
        'B2_ckpt': _sha256(ROOT / locked['checkpoints']['B2_yolov8n_640']['path']) == locked['checkpoints']['B2_yolov8n_640']['sha256'],
        'E3_B3_GRU_ckpt': _sha256(ROOT / locked['checkpoints']['E3_B3_GRU_v003']['path']) == locked['checkpoints']['E3_B3_GRU_v003']['sha256'],
        'E3_B3_GRU_scaler': _sha256(ROOT / 'outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/b3_gru_scaler.json') == locked['checkpoints']['E3_B3_GRU_v003']['scaler_sha256'],
        'E3_T0_last_ckpt': _sha256(ROOT / locked['checkpoints']['E3_T0_last_v003']['path']) == locked['checkpoints']['E3_T0_last_v003']['sha256'],
        'E3_T0_last_scaler': _sha256(ROOT / 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_scaler.json') == locked['checkpoints']['E3_T0_last_v003']['scaler_sha256'],
    }
    if not all(checks.values()):
        raise RuntimeError(f'Lock hash validation failed: {checks}')
    return checks


def _build_eval_configs(base_cfg: dict) -> list[tuple[str, dict]]:
    return [
        ('B0', {**base_cfg, 'mode': 'b0'}),
        ('B1', {**base_cfg, 'mode': 'b1'}),
        ('B2', {**base_cfg, 'mode': 'b2'}),
        ('E3_T0_last', {
            **base_cfg, 'mode': 't0', 'verifier_mode': 't0_last',
            'verifier_checkpoint': 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_best.pt',
            'verifier_scaler': 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_scaler.json',
        }),
        ('E3_B3_GRU', {**base_cfg, 'mode': 'b3'}),
        ('Secondary_F3_OOF_T0_last_thr0.70', {
            **base_cfg, 'mode': 'fusion', 'fusion_mode': 'F3_OOF_Logistic',
            'verifier_mode': 't0_last',
            'verifier_checkpoint': 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_best.pt',
            'verifier_scaler': 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_scaler.json',
            'high_threshold': 0.70,
        }),
        ('Primary_F0_AND_B3_GRU_thr0.60', {**base_cfg, 'mode': 'fusion', 'fusion_mode': 'F0_AND', 'high_threshold': 0.60}),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description='Run locked independent final evaluation.')
    parser.add_argument('--dry-run', action='store_true', help='Validate lock hashes, manifest, and run dev smoke test only.')
    parser.add_argument('--confirm-open-locked-cohort', action='store_true', help='Explicitly confirm opening locked cohorts.')
    parser.add_argument('--locked-config', default='configs/final_locked_evaluation_v1.json')
    parser.add_argument('--corrected-gt', default=None, help='Optional blind human-verified GT JSON for dual reporting.')
    args = parser.parse_args()

    locked = json.loads((ROOT / args.locked_config).read_text(encoding='utf-8'))
    hash_checks = validate_lock(locked)
    manifest = json.loads((ROOT / locked['final_eval_manifest_path']).read_text(encoding='utf-8'))
    base_cfg = json.loads((ROOT / locked['system_config_path']).read_text(encoding='utf-8'))

    if args.dry_run:
        smoke_mp4 = ROOT / 'data_samples/cadp/cadp_001407_clean_display20fps.mp4'
        if not smoke_mp4.is_file():
            raise FileNotFoundError(f'Missing dev smoke test MP4: {smoke_mp4}')
        proc = CausalCollisionStreamProcessor(base_cfg, ROOT)
        out_tmp = ROOT / '.tmp/independent_eval_dry_run'
        res = run_video_or_stream(str(smoke_mp4), 'dry_run_cadp_001407', proc, out_tmp, max_frames=135, save_evidence=False)
        print(json.dumps({
            'dry_run_status': 'PASSED',
            'lock_hash_checks': hash_checks,
            'manifest_status': manifest['status'],
            'positive_cohort_count': manifest['positive_cohort']['video_count'],
            'negative_cohort_count': manifest['negative_cohort']['count'],
            'smoke_test_frames': res['frames_processed'],
            'smoke_test_events': res['events'],
            'eval_configs_configured': [name for name, _ in _build_eval_configs(base_cfg)],
        }, indent=2, ensure_ascii=False))
        return

    if not args.confirm_open_locked_cohort:
        raise SystemExit(
            'BLOCKED: Locked final evaluation requires explicit --confirm-open-locked-cohort '
            'after user approval (or use --dry-run for dev smoke test).'
        )

    v011_policy = json.loads((output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json').read_text(encoding='utf-8'))['policy']
    res_manifest = json.loads((ROOT / manifest['positive_cohort']['manifest_path']).read_text(encoding='utf-8'))
    pos_items = res_manifest.get('videos', [])
    neg_files = manifest['negative_cohort']['clips']
    corr_gt = json.loads(Path(args.corrected_gt).read_text(encoding='utf-8')) if args.corrected_gt else {}

    out_dir = output_path(ROOT, 'shared_evaluation', 'v028_final_independent_eval')
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for cfg_name, cfg in _build_eval_configs(base_cfg):
        proc = CausalCollisionStreamProcessor(cfg, ROOT)
        scored_orig = []
        scored_corr = []
        per_vid_preds = []
        neg_fp_vids = 0

        for item in pos_items:
            vp = ROOT / 'data_raw/accident/public_selected' / item['rel_path']
            vid_id = item['video_id']
            run_res = run_video_or_stream(str(vp), f'{cfg_name}__{vid_id}', proc, out_dir / cfg_name, save_evidence=True)
            pts = [i / max(1e-6, run_res['source_fps']) for i in range(run_res['frames_processed'])]
            flags = [False] * run_res['frames_processed']
            for ev in run_res['events']:
                if 0 <= ev['frame_index'] < len(flags):
                    flags[ev['frame_index']] = True
            eps = [{'frame_index': ev['frame_index'], 'last_signal_frame': ev['frame_index'], 'start_frame': ev['frame_index'], 'end_frame': ev['frame_index'], 'start_time_s': ev['timestamp_s'], 'end_time_s': ev['timestamp_s'], 'score': ev['confidence'], 'track_ids': ev['track_ids']} for ev in run_res['events']]

            v_orig = {'id': vid_id, 'label': 'interval', 'onset': int(item['accident_frame'])}
            r_orig = score_episode_window(v_orig, pts, flags, eps, v011_policy)
            scored_orig.append({'id': vid_id, 'label': 'interval', 'methods': {'m': r_orig}})
            per_vid_preds.append({'video_id': vid_id, 'label': 'positive', 'events': run_res['events'], 'orig_eval': r_orig})

            if vid_id in corr_gt and corr_gt[vid_id].get('actual_impact_frame') is not None:
                v_corr = {'id': vid_id, 'label': 'interval', 'onset': int(corr_gt[vid_id]['actual_impact_frame'])}
                scored_corr.append({'id': vid_id, 'label': 'interval', 'methods': {'m': score_episode_window(v_corr, pts, flags, eps, v011_policy)}})
            else:
                scored_corr.append({'id': vid_id, 'label': 'interval', 'methods': {'m': r_orig}})

        for fn in neg_files:
            p1 = ROOT / 'data_raw/tad/public_selected/TAD-benchmark/test/normal' / fn
            vp = p1 if p1.is_file() else (ROOT / 'data_raw/tad/public_selected/test/normal' / fn)
            vid_id = vp.stem
            run_res = run_video_or_stream(str(vp), f'{cfg_name}__{vid_id}', proc, out_dir / cfg_name, save_evidence=True)
            pts = [i / max(1e-6, run_res['source_fps']) for i in range(run_res['frames_processed'])]
            flags = [False] * run_res['frames_processed']
            for ev in run_res['events']:
                if 0 <= ev['frame_index'] < len(flags):
                    flags[ev['frame_index']] = True
            eps = [{'frame_index': ev['frame_index'], 'last_signal_frame': ev['frame_index'], 'start_frame': ev['frame_index'], 'end_frame': ev['frame_index'], 'start_time_s': ev['timestamp_s'], 'end_time_s': ev['timestamp_s'], 'score': ev['confidence'], 'track_ids': ev['track_ids']} for ev in run_res['events']]
            v_neg = {'id': vid_id, 'label': 'negative'}
            r_neg = score_episode_window(v_neg, pts, flags, eps, v011_policy)
            if any(a['classification'] == 'fp' for a in r_neg['alerts']):
                neg_fp_vids += 1
            scored_orig.append({'id': vid_id, 'label': 'negative', 'methods': {'m': r_neg}})
            scored_corr.append({'id': vid_id, 'label': 'negative', 'methods': {'m': r_neg}})
            per_vid_preds.append({'video_id': vid_id, 'label': 'negative', 'events': run_res['events'], 'orig_eval': r_neg})

        agg_orig = aggregate(scored_orig, 'm')
        agg_orig['recall_wilson_95ci'] = _wilson_ci(agg_orig['tp'], agg_orig['evaluable_events'])
        agg_orig['false_alarm_negative_videos'] = neg_fp_vids
        agg_orig['false_alarm_video_rate'] = round(neg_fp_vids / max(1, len(neg_files)), 4)
        agg_orig['neg_fp_rate_wilson_95ci'] = _wilson_ci(neg_fp_vids, len(neg_files))
        summary[cfg_name] = {'original_gt': agg_orig}
        if args.corrected_gt:
            summary[cfg_name]['corrected_gt'] = aggregate(scored_corr, 'm')
        (out_dir / f'{cfg_name}_per_video.json').write_text(json.dumps(per_vid_preds, indent=2, default=str), encoding='utf-8')

    (out_dir / 'independent_eval_summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
    print(json.dumps(summary, indent=2, default=str))


if __name__ == '__main__':
    main()
