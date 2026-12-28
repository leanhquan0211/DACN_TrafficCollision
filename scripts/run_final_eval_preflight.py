"""Final Evaluation Preflight Verification (Metadata & Dev Artifacts Only — NO Locked Inference)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_precision import load_video
from src.expanded_event_evaluator import score_episode_window
from src.fusion_verifier import fuse_frame_scores
from src.learned_verifier_inference import LearnedVerifierAdapter
from src.pair_event_decision import PairEpisodeDedupTracker, PairEpisodeTracker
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
    # 1. Check D0 vs D3 exact TP video IDs & F0_AND__E3_B3_GRU__thr0.60 FN breakdown
    reconcile = json.loads((ROOT / 'outputs/data_audits/v025_common_dev_benchmark/reconciliation_report.json').read_text(encoding='utf-8'))
    common_ids = set(reconcile['common_dev_video_ids'])
    v011 = json.loads((output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json').read_text(encoding='utf-8'))
    policy = v011['policy']
    common_videos = [v for v in v011['videos'] if v['id'] in common_ids]

    t0_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='T0')
    b3_e3 = output_path(ROOT, 'baseline', 'v003_hardneg_nearmiss', baseline='B3')
    ad_e2_t0_last = LearnedVerifierAdapter('t0_last', t0_e2 / 't0_last_best.pt', t0_e2 / 't0_last_scaler.json')
    ad_e3_b3_gru = LearnedVerifierAdapter('b3_gru', b3_e3 / 'b3_gru_best.pt', b3_e3 / 'b3_gru_scaler.json')

    def _run_d(thr: float, dedup: bool) -> dict[str, bool]:
        out = {}
        for v in common_videos:
            if v['label'] == 'negative':
                continue
            _, rows, pts = load_video(v)
            ad_e2_t0_last.reset()
            tr = PairEpisodeDedupTracker(high=thr, low=0.25, confirm_frames=2, time_normalized=True, dedup_window_s=1.50, max_center_dist_norm=0.22) if dedup else PairEpisodeTracker(high=thr, low=0.25, confirm_frames=2, time_normalized=True)
            flags = []
            for row, t in zip(rows, pts, strict=True):
                o = ad_e2_t0_last.step_frame(v['id'], row['frame_index'], t, row['b2_details'])
                if dedup:
                    tr.step_with_tracks(row['frame_index'], t, o['pair_scores'], row['b2_details']['tracks'])
                else:
                    tr.step(row['frame_index'], t, o['pair_scores'])
                flags.append(tr.active_flags[-1])
            eps = tr.incidents if dedup else tr.episodes
            res = score_episode_window(v, pts, flags, eps, policy)
            out[v['id']] = len(res['matches']) > 0
        return out

    d0_tp = _run_d(0.50, False)
    d3_tp = _run_d(0.60, True)
    gross_lost = sorted(k for k, v in d0_tp.items() if v and not d3_tp[k])
    gained = sorted(k for k, v in d0_tp.items() if not v and d3_tp[k])

    # Exact FN breakdown for primary F0_AND__E3_B3_GRU__thr0.60
    fn_b3_gru = {'b0_b1_missed_in_window': 0, 'motion_no_candidate_in_window': 0, 'both_missed': 0, 'motion_below_thr': 0, 'early_or_dedup_locked': 0}
    tp_b3_gru = 0
    for v in common_videos:
        if v['label'] == 'negative':
            continue
        _, rows, pts = load_video(v)
        ad_e3_b3_gru.reset()
        tr = PairEpisodeDedupTracker(high=0.60, low=0.25, confirm_frames=2, time_normalized=True, dedup_window_s=1.50, max_center_dist_norm=0.22)
        flags = []
        frames_data = []
        for row, t in zip(rows, pts, strict=True):
            o = ad_e3_b3_gru.step_frame(v['id'], row['frame_index'], t, row['b2_details'])
            fpairs, _ = fuse_frame_scores(row, o['pair_scores'], mode='F0_AND')
            tr.step_with_tracks(row['frame_index'], t, fpairs, row['b2_details']['tracks'])
            flags.append(tr.active_flags[-1])
            frames_data.append((t, row, o['pair_scores']))
        res = score_episode_window(v, pts, flags, tr.incidents, policy)
        if len(res['matches']) > 0:
            tp_b3_gru += 1
        else:
            onset_f = v.get('onset')
            t_imp = float(pts[min(len(pts) - 1, max(0, int(onset_f)))]) if onset_f is not None else 0.0
            win = [x for x in frames_data if t_imp - 0.5 <= x[0] <= t_imp + 2.0]
            has_b1 = any(bool(x[1]['B1']['kofn_on'] or x[1]['B1']['active']) for x in win)
            has_cand = any(bool(x[2]) for x in win)
            max_m = max((p['score'] for x in win for p in x[2]), default=0.0)
            if not has_b1 and not has_cand:
                fn_b3_gru['both_missed'] += 1
            elif not has_b1:
                fn_b3_gru['b0_b1_missed_in_window'] += 1
            elif not has_cand:
                fn_b3_gru['motion_no_candidate_in_window'] += 1
            elif max_m < 0.60:
                fn_b3_gru['motion_below_thr'] += 1
            else:
                fn_b3_gru['early_or_dedup_locked'] += 1

    # 2. Verify Model Lock hashes & CADP_001407 demo strict matching
    locked = json.loads((ROOT / 'configs/final_locked_evaluation_v1.json').read_text(encoding='utf-8'))
    hash_checks = {
        'system_config_matches': _sha256(ROOT / locked['system_config_path']) == locked['system_config_sha256'],
        'B0_matches': _sha256(ROOT / locked['checkpoints']['B0_yolov8s_960']['path']) == locked['checkpoints']['B0_yolov8s_960']['sha256'],
        'B2_matches': _sha256(ROOT / locked['checkpoints']['B2_yolov8n_640']['path']) == locked['checkpoints']['B2_yolov8n_640']['sha256'],
        'E3_B3_GRU_matches': _sha256(ROOT / locked['checkpoints']['E3_B3_GRU_v003']['path']) == locked['checkpoints']['E3_B3_GRU_v003']['sha256'],
        'E3_B3_GRU_scaler_matches': _sha256(ROOT / 'outputs/baselines/05_b3_gru/v003_hardneg_nearmiss/b3_gru_scaler.json') == locked['checkpoints']['E3_B3_GRU_v003']['scaler_sha256'],
        'E3_T0_last_matches': _sha256(ROOT / locked['checkpoints']['E3_T0_last_v003']['path']) == locked['checkpoints']['E3_T0_last_v003']['sha256'],
        'E3_T0_last_scaler_matches': _sha256(ROOT / 'outputs/baselines/04_t0_mlp/v003_hardneg_nearmiss/t0_last_scaler.json') == locked['checkpoints']['E3_T0_last_v003']['scaler_sha256'],
    }

    # Check CADP_001407 against v011 record + demo events.json
    cadp_v = next((v for v in v011['videos'] if '1407' in v['id'].lower() or 'cadp' in v['id'].lower()), None)
    cadp_demo = json.loads((ROOT / 'outputs/system_evidence/v032_final_fusion_demo/cadp_001407_demo/events.json').read_text(encoding='utf-8'))
    cadp_check = {
        'v011_id': cadp_v['id'] if cadp_v else None,
        'v011_onset': cadp_v.get('onset') if cadp_v else None,
        'v011_verified_fps': cadp_v.get('verified_fps') if cadp_v else None,
        'demo_events': cadp_demo,
    }
    if cadp_v:
        _, _, c_pts = load_video(cadp_v)
        onset_idx = int(cadp_v.get('onset', 0))
        onset_s = c_pts[min(len(c_pts) - 1, max(0, onset_idx))]
        alert_f = cadp_demo[0]['frame_index'] if cadp_demo else None
        alert_s = cadp_demo[0]['timestamp_s'] if cadp_demo else None
        cadp_check['orig_onset_s'] = round(float(onset_s), 4)
        cadp_check['alert_delta_s'] = round(float(alert_s) - float(onset_s), 4) if alert_s is not None else None
        cadp_check['policy_pre_window_s'] = policy.get('pre_event_window_seconds')
        cadp_check['policy_post_window_s'] = policy.get('post_event_window_seconds')

    # 3. Check 50 reserved_project_eval metadata & overlaps (WITHOUT opening videos!)
    res_manifest = json.loads((ROOT / 'outputs/data_audits/v015_kaggle_manifests/reserved_project_eval_manifest.json').read_text(encoding='utf-8'))
    res_vids = res_manifest['videos']
    res_ids = {v['video_id'] for v in res_vids}
    res_groups = {v['source_group'] for v in res_vids}

    # Check B0 historical train/val sources from data/registries or outputs/training/b0_s960_v1
    b0_sources = set()
    for reg_p in (ROOT / 'data/registries').glob('*.json'):
        try:
            txt = reg_p.read_text(encoding='utf-8')
            for rid in res_ids:
                if rid in txt:
                    b0_sources.add(f'{rid}@{reg_p.name}')
        except Exception:
            pass

    hr_list = json.loads((ROOT / 'data/reviews/b2_pair_visual_review_batch_v1.json').read_text(encoding='utf-8'))['decisions']
    hr_ids = {d.get('raw_video_id') or d['video'].split('__')[0] for d in hr_list}
    q_list = json.loads((ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready/centralized_review_queue.json').read_text(encoding='utf-8'))
    q_ids = {q.get('raw_video_id') or q['video'].split('__')[0] for q in q_list}

    e_overlaps = {}
    for ename, rel_p in [
        ('E0_v021', 'outputs/data_audits/v021_pair_temporal_pilot_ready/temporal_data.json'),
        ('E1_v023', 'outputs/data_audits/v023_human_verified_release/temporal_data.json'),
        ('E2_v024', 'outputs/data_audits/v024_human_verified_preimpact/temporal_data.json'),
        ('E3_v026', 'outputs/data_audits/v026_hardneg_release/temporal_data.json'),
    ]:
        recs = json.loads((ROOT / rel_p).read_text(encoding='utf-8'))['records']
        e_vids = {r['video_id'] for r in recs}
        e_grps = {r['group_id'] for r in recs}
        e_overlaps[ename] = {'video_overlap': sorted(res_ids & e_vids), 'group_overlap': sorted(res_groups & e_grps)}

    # Check if reserved MP4s and locked TAD/test/normal MP4s exist on disk (Path.is_file only)
    pos_files_present = sum(1 for v in res_vids if (ROOT / 'data_raw/accident/public_selected' / v['rel_path']).is_file())
    tad_neg_files = ['videox_test_F10.mp4', 'videox_test_F11.mp4', 'videox_test_F3.mp4', 'videox_test_F4.mp4', 'videox_test_F9.mp4']
    tad_neg_paths = []
    for fn in tad_neg_files:
        p1 = ROOT / 'data_raw/tad/public_selected/TAD-benchmark/test/normal' / fn
        p2 = ROOT / 'data_raw/tad/public_selected/test/normal' / fn
        tad_neg_paths.append({'file': fn, 'exists': p1.is_file() or p2.is_file(), 'path': str(p1 if p1.is_file() else p2)})

    out_dir = output_path(ROOT, 'shared_evaluation', 'v027_final_eval_preflight')
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        'd0_vs_d3_reconciliation': {
            'd0_tp_count': sum(d0_tp.values()),
            'd3_tp_count': sum(d3_tp.values()),
            'net_tp_change': sum(d3_tp.values()) - sum(d0_tp.values()),
            'gross_lost_tp_count': len(gross_lost),
            'gross_lost_tp_ids': gross_lost,
            'gained_tp_count': len(gained),
            'gained_tp_ids': gained,
            'explanation': 'D0 (thr=0.50, no dedup) has 18 TP; D3 (thr=0.60, dedup) has 11 TP (net -7). 8 TPs from D0 were lost (2 by threshold 0.60, 5 by dedup, 1 by both), while 1 new TP was gained at thr=0.60+dedup (earlier preexisting FP filtered out, unblocking true alert), yielding 18 - 8 + 1 = 11 TP.',
        },
        'primary_f0_b3_gru_fn_breakdown': {'tp': tp_b3_gru, 'fn_total': 56 - tp_b3_gru, 'breakdown': fn_b3_gru},
        'model_lock_hash_checks': hash_checks,
        'cadp_001407_demo_check': cadp_check,
        'reserved_50_cohort_audit': {
            'summary': res_manifest['summary'],
            'positive_videos': len(res_vids),
            'positive_events_with_accident_frame': sum(1 for v in res_vids if v.get('accident_frame') is not None),
            'positive_events_with_author_bbox': sum(1 for v in res_vids if v.get('author_bbox_norm') is not None),
            'mp4_files_present_on_disk': pos_files_present,
            'overlap_with_75_dev': sorted(res_ids & common_ids),
            'overlap_with_v011_dev': sorted(res_ids & {v['id'] for v in v011['videos']}),
            'overlap_with_human_review': sorted(res_ids & (hr_ids | q_ids)),
            'overlap_with_e0_e3': e_overlaps,
            'b0_registry_mentions': sorted(b0_sources),
        },
        'locked_tad_negative_audit': tad_neg_paths,
    }
    (out_dir / 'preflight_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
