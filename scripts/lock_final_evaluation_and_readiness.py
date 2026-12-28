"""Phase 8: Verify Final Data Readiness (without opening locked cohorts) & Lock Final Configuration."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.storage_paths import output_path


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    res_p = ROOT / 'outputs/data_audits/v015_kaggle_manifests/reserved_project_eval_manifest.json'
    reserved = json.loads(res_p.read_text(encoding='utf-8'))
    res_items = reserved if isinstance(reserved, list) else reserved.get('videos', reserved.get('items', []))
    res_ids = {x.get('video_id') or x.get('id') for x in res_items}
    res_groups = {x.get('source_group') or x.get('group_id') for x in res_items if (x.get('source_group') or x.get('group_id'))}

    # Check zero overlap with T0/B3 training (v026) and dev calibration (75 common dev)
    v026 = json.loads((ROOT / 'outputs/data_audits/v026_hardneg_release/temporal_data.json').read_text(encoding='utf-8'))['records']
    v026_train_vids = {r['video_id'] for r in v026 if r['split'] == 'train'}
    v026_train_groups = {r['group_id'] for r in v026 if r['split'] == 'train'}
    reconcile = json.loads((ROOT / 'outputs/data_audits/v025_common_dev_benchmark/reconciliation_report.json').read_text(encoding='utf-8'))
    dev_ids = set(reconcile['common_dev_video_ids'])

    # Negative final evaluation manifest: 5 locked TAD/test/normal clips (metadata only)
    neg_plan = json.loads((ROOT / 'outputs/data_audits/v015_kaggle_manifests/negative_expansion_plan.json').read_text(encoding='utf-8'))
    locked_tad_neg = neg_plan.get('reserved_eval_negatives', {}).get('files', [])

    final_eval_manifest = {
        'schema_version': 'final-independent-eval-manifest-v1',
        'status': 'LOCKED_UNOPENED_WAIT_USER_CONFIRMATION',
        'positive_cohort': {
            'name': 'reserved_project_eval',
            'manifest_path': 'outputs/data_audits/v015_kaggle_manifests/reserved_project_eval_manifest.json',
            'manifest_sha256': _sha256(res_p),
            'video_count': len(res_ids),
            'source_group_count': len(res_groups),
            'overlap_with_v026_train_videos': sorted(res_ids & v026_train_vids),
            'overlap_with_v026_train_groups': sorted(res_groups & v026_train_groups),
            'overlap_with_75_dev_calibration': sorted(res_ids & dev_ids),
            'note': '50 reserved ACCIDENT author-train sources never used in T0/B3 training or dev calibration; check B0 image training source list before claiming B0 independence.',
        },
        'negative_cohort': {
            'name': 'locked_tad_test_normal',
            'count': len(locked_tad_neg),
            'clips': locked_tad_neg,
            'note': '5 locked TAD/test/normal clips. Because 5 clips have limited scenario diversity, supplement with untouched UA-DETRAC test sequences before final deployment claims.',
        },
        'quarantine_cohort_v009': {
            'count': 31,
            'status': 'QUARANTINED_DO_NOT_OPEN_OR_COUNT_AS_APPROVED',
        },
        'human_gt_review_protocol': {
            'blind_gt_only': True,
            'hide_model_predictions': True,
            'preserve_original_and_corrected': True,
            'no_post_eval_threshold_tuning': True,
        },
    }

    sys_cfg_p = ROOT / 'configs/final_fusion_system_v1.json'
    sys_cfg = json.loads(sys_cfg_p.read_text(encoding='utf-8'))
    b0_ckpt = ROOT / sys_cfg['b0_checkpoint']
    b3_ckpt = ROOT / sys_cfg['verifier_checkpoint']
    b3_sc = ROOT / sys_cfg['verifier_scaler']
    t0_ckpt = ROOT / 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_best.pt'
    t0_sc = ROOT / 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_scaler.json'
    proto_p = ROOT / 'configs/temporal_eval_protocol_v1.json'

    locked_cfg = {
        'schema_version': 'final-locked-evaluation-v1',
        'locked_date': '2026-11-26',
        'primary_selected_system': sys_cfg['selected_model_tag'],
        'secondary_high_precision_option': 'F3_OOF_Logistic__E3_T0_last__thr0.70',
        'system_config_path': 'configs/final_fusion_system_v1.json',
        'system_config_sha256': _sha256(sys_cfg_p),
        'checkpoints': {
            'B0_yolov8s_960': {'path': sys_cfg['b0_checkpoint'], 'sha256': _sha256(b0_ckpt)},
            'B2_yolov8n_640': {'path': 'yolov8n.pt', 'sha256': _sha256(ROOT / 'yolov8n.pt')},
            'E3_B3_GRU_v003': {'path': sys_cfg['verifier_checkpoint'], 'sha256': _sha256(b3_ckpt), 'scaler_sha256': _sha256(b3_sc)},
            'E3_T0_last_v003': {'path': 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_best.pt', 'sha256': _sha256(t0_ckpt), 'scaler_sha256': _sha256(t0_sc)},
        },
        'candidate_generator_config': json.loads((ROOT / sys_cfg['b2_config']).read_text(encoding='utf-8')),
        'decision_and_dedup': {
            'high_threshold': sys_cfg['high_threshold'],
            'low_threshold': sys_cfg['low_threshold'],
            'confirm_frames': sys_cfg['confirm_frames'],
            'time_normalized': True,
            'dedup_window_s': sys_cfg['dedup_window_s'],
            'max_center_dist_norm': sys_cfg['max_center_dist_norm'],
        },
        'evaluation_protocol': json.loads(proto_p.read_text(encoding='utf-8')),
        'primary_metrics': ['event_f1', 'event_precision', 'event_recall', 'fp_count', 'mean_delay_seconds'],
        'secondary_metrics': ['pair_pr_auc', 'pair_ap', 'negative_video_fp_rate', 'e2e_fps'],
        'final_eval_manifest_path': 'configs/final_independent_eval_manifest_v1.json',
        'environment': {
            'os': platform.platform(),
            'python': platform.python_version(),
            'torch': torch.__version__,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        },
    }

    (ROOT / 'configs/final_independent_eval_manifest_v1.json').write_text(json.dumps(final_eval_manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    (ROOT / 'configs/final_locked_evaluation_v1.json').write_text(json.dumps(locked_cfg, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({
        'reserved_count': len(res_ids),
        'overlap_v026_train': final_eval_manifest['positive_cohort']['overlap_with_v026_train_videos'],
        'overlap_75_dev': final_eval_manifest['positive_cohort']['overlap_with_75_dev_calibration'],
        'locked_tad_neg_count': len(locked_tad_neg),
        'locked_primary': locked_cfg['primary_selected_system'],
    }, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
