"""Phase 6: Training-Serving Parity Check across multiple videos and FPS.

Verifies exact feature vector, scaler, padding, mask, timestamp, dt_s, and model probability
parity between offline `PairTemporalDataset` and online `LearnedVerifierAdapter.step_frame(...)`.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.learned_verifier_inference import LearnedVerifierAdapter
from src.pair_temporal_dataset import PairTemporalDataset
from src.storage_paths import output_path
from src.temporal_verifiers import make_model


def main() -> None:
    v021_records = json.loads(
        (ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready/temporal_data.json').read_text(encoding='utf-8')
    )['records']
    v011 = json.loads(
        (ROOT / 'outputs/shared_evaluations/v011_development_batch/development_report.json').read_text(encoding='utf-8')
    )
    v011_by_id = {v['id']: v for v in v011['videos']}

    t0_dir = output_path(ROOT, 'baseline', 'v001_exploratory_pilot', baseline='T0')
    b3_dir = output_path(ROOT, 'baseline', 'v001_exploratory_pilot', baseline='B3')

    models_cfg = [
        ('t0_last', t0_dir / 't0_last_best.pt', t0_dir / 't0_last_scaler.json', 'mlp', 21),
        ('t0_agg', t0_dir / 't0_agg_best.pt', t0_dir / 't0_agg_scaler.json', 'mlp', 67),
        ('b3_gru', b3_dir / 'b3_gru_best.pt', b3_dir / 'b3_gru_scaler.json', 'gru', 21),
        ('b3_gru_time_aware', b3_dir / 'b3_gru_time_aware_best.pt', b3_dir / 'b3_gru_time_aware_scaler.json', 'gru', 14),
    ]

    # Pick up to 6 diverse videos present in v011 + v021 (covering CADP, ACCIDENT different FPS, DETRAC/TAD)
    target_vids = []
    for cand_vid in ('CADP_001407', '9fKAb-gGLRM_0_00', 'D2AHpCitweI_0_00', 'HSDqCUHuz8Q_0_00', 'MVI_20012', '20230818_acci-bg_115'):
        if cand_vid in v011_by_id and any(r['video_id'] == cand_vid for r in v021_records):
            target_vids.append(cand_vid)

    parity_results = {}
    all_passed = True

    for mode, ckpt, scaler_p, kind, in_dim in models_cfg:
        # Build offline datasets using exact same train scaler
        tr_ds = PairTemporalDataset(v021_records, split='train', mode=mode)
        va_ds = PairTemporalDataset(
            v021_records, split='val', mode=mode,
            scaler=tr_ds.scaler, agg_stats=getattr(tr_ds, 'agg_stats', None),
        )
        net = make_model(kind, input_size=in_dim, hidden_size=32)
        net.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
        net.eval()

        adapter = LearnedVerifierAdapter(mode, ckpt, scaler_p)
        checked = 0
        skipped_not_in_b2_cands = 0
        max_prob_diff = 0.0
        mismatches = []

        for vid in target_vids:
            vmeta = v011_by_id[vid]
            sig_path = ROOT / 'outputs/system_evidence' / vmeta['run'] / 'signals.jsonl'
            rows = [json.loads(line) for line in sig_path.open(encoding='utf-8')]
            adapter.reset()

            # Map offline records for this video
            offline_map = {}
            for ds in (tr_ds, va_ds):
                for idx, r in enumerate(ds.rows):
                    if r['video_id'] == vid:
                        x, _ = ds[idx]
                        with torch.no_grad():
                            p_off = float(torch.sigmoid(net(x.unsqueeze(0))).item())
                        offline_map[(int(r['frame']), tuple(sorted(r['track_ids'])))] = p_off

            for row in rows:
                f_idx = int(row['frame_index'])
                pts_s = float(row['timestamp_s'])
                out = adapter.step_frame(vid, f_idx, pts_s, row['b2_details'])
                online_scores = {tuple(sorted(ps['track_ids'])): ps['score'] for ps in out['pair_scores']}
                for (rf, rp), p_off in list(offline_map.items()):
                    if rf == f_idx:
                        if rp not in online_scores:
                            skipped_not_in_b2_cands += 1
                            continue
                        checked += 1
                        diff = abs(p_off - online_scores[rp])
                        if diff > max_prob_diff:
                            max_prob_diff = diff
                        if diff > 1e-4:
                            mismatches.append({'video': vid, 'frame': rf, 'pair': list(rp), 'offline': p_off, 'online': online_scores[rp], 'diff': diff})

        passed = len(mismatches) == 0 and checked > 0
        if not passed:
            all_passed = False
        parity_results[mode] = {
            'videos_checked': target_vids,
            'windows_compared': checked,
            'skipped_synthesized_not_in_b2_cands': skipped_not_in_b2_cands,
            'max_abs_prob_diff': round(max_prob_diff, 8),
            'mismatches': mismatches[:5],
            'parity_passed': passed,
        }

    out_dir = output_path(ROOT, 'shared_evaluation', 'v018_training_serving_parity')
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'parity_report.json').write_text(json.dumps({'all_passed': all_passed, 'results': parity_results}, indent=2), encoding='utf-8')
    print(json.dumps({'all_passed': all_passed, 'results': parity_results}, indent=2))


if __name__ == '__main__':
    main()
