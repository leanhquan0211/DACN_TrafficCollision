"""Phase 9: Controlled Fusion Evaluation on 75 Common Development Videos (B0/B1 + T0/B3)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_precision import load_video
from scripts.score_expanded_development import csv_rows, scene_edges
from src.expanded_event_evaluator import aggregate, score_episode_window
from src.fusion_verifier import fuse_frame_scores
from src.learned_verifier_inference import LearnedVerifierAdapter
from src.pair_event_decision import PairEpisodeDedupTracker
from src.storage_paths import output_path


def main() -> None:
    reconcile = json.loads((ROOT / 'outputs/data_audits/v025_common_dev_benchmark/reconciliation_report.json').read_text(encoding='utf-8'))
    common_ids = set(reconcile['common_dev_video_ids'])
    v011 = json.loads((output_path(ROOT, 'shared_evaluation', 'v011_development_batch') / 'development_report.json').read_text(encoding='utf-8'))
    policy = v011['policy']
    common_videos = [v for v in v011['videos'] if v['id'] in common_ids]

    t0_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='T0')
    b3_e2 = output_path(ROOT, 'baseline', 'v002_human_verified', baseline='B3')

    motion_branches = {
        'T0-last': LearnedVerifierAdapter('t0_last', t0_e2 / 't0_last_best.pt', t0_e2 / 't0_last_scaler.json'),
        'T0-agg': LearnedVerifierAdapter('t0_agg', t0_e2 / 't0_agg_best.pt', t0_e2 / 't0_agg_scaler.json'),
        'B3-GRU': LearnedVerifierAdapter('b3_gru', b3_e2 / 'b3_gru_best.pt', b3_e2 / 'b3_gru_scaler.json'),
    }

    # Single-branch baselines on common_videos: B0, B1
    results = {}
    for bname, key_fn in [
        ('B0_only', lambda r: bool(r['B0']['active'])),
        ('B1_only', lambda r: bool(r['B1']['kofn_on'])),
    ]:
        scored = []
        for v in common_videos:
            info, rows, pts = load_video(v)
            quiet = info.get('scene_rearm_quiet_frames', 30)
            fl = [key_fn(r) for r in rows]
            vc = dict(v)
            vc['methods'] = {'m': score_episode_window(v, pts, fl, scene_edges(rows, fl, quiet), policy)}
            scored.append(vc)
        results[bname] = aggregate(scored, 'm')

    # Fusion modes evaluated with PairEpisodeDedupTracker (high=0.60)
    fusion_modes = ('F0_AND', 'F1_Confirm', 'F2_SpatialAssoc', 'F3_CalibratedScore', 'F_OR')
    for mname, ad in motion_branches.items():
        for fmode in fusion_modes:
            scored = []
            neg_fp_vids = 0
            neg_total = 0
            for v in common_videos:
                info, rows, pts = load_video(v)
                ad.reset()
                tr = PairEpisodeDedupTracker(high=0.60, low=0.25, confirm_frames=2, time_normalized=True)
                flags = []
                for row, t in zip(rows, pts, strict=True):
                    out = ad.step_frame(v['id'], row['frame_index'], t, row['b2_details'])
                    fpairs, app_fb = fuse_frame_scores(row, out['pair_scores'], mode=fmode)
                    tr.step_with_tracks(row['frame_index'], t, fpairs, row['b2_details']['tracks'])
                    flags.append(tr.active_flags[-1] or app_fb)
                res = score_episode_window(v, pts, flags, tr.incidents, policy)
                if v['label'] == 'negative':
                    neg_total += 1
                    if any(a['classification'] == 'fp' for a in res['alerts']):
                        neg_fp_vids += 1
                vc = dict(v)
                vc['methods'] = {'m': res}
                scored.append(vc)
            agg = aggregate(scored, 'm')
            agg['false_alarm_negative_videos'] = neg_fp_vids
            agg['false_alarm_video_rate'] = round(neg_fp_vids / max(1, neg_total), 4)
            results[f'{fmode}__{mname}'] = agg

    out_dir = output_path(ROOT, 'shared_evaluation', 'v022_fusion_development_eval')
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'fusion_evaluation.json').write_text(json.dumps({
        'b0_exposure_disclaimer': 'Common dev cohort includes ACCIDENT sources used during B0 image training; results measure development complementarity, not independent B0 generalization.',
        'results': results,
    }, indent=2, ensure_ascii=False), encoding='utf-8')
    csv_rows(out_dir / 'fusion_comparison.csv', [{'variant': k, **{fk: fv for fk, fv in v.items() if fk != 'point_probes'}} for k, v in results.items()])
    print(json.dumps({
        k: {
            'tp': v['tp'], 'fp': v['fp'], 'fn': v['fn'],
            'prec': round(v['precision'], 4) if v['precision'] is not None else 0.0,
            'rec': round(v['recall'], 4) if v['recall'] is not None else 0.0,
            'f1': round(v['f1'], 4) if v['f1'] is not None else 0.0,
            'neg_fp_vids': v.get('false_alarm_negative_videos'),
        }
        for k, v in results.items()
    }, indent=2))


if __name__ == '__main__':
    main()
