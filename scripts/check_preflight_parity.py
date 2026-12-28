"""Compare Kaggle preflight output for HSDqCUHuz8Q_0_00 against local v011 cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-zip', type=Path, required=True)
    parser.add_argument('--video-id', default='HSDqCUHuz8Q_0_00')
    args = parser.parse_args()

    v011 = json.loads((ROOT / 'outputs/shared_evaluations/v011_development_batch/development_report.json').read_text(encoding='utf-8'))
    local_meta = next((v for v in v011['videos'] if v['id'] == args.video_id), None)
    if not local_meta:
        raise ValueError(f'{args.video_id} not found in v011')

    local_sig = ROOT / 'outputs/system_evidence' / local_meta['run'] / 'signals.jsonl'
    local_rows = [json.loads(ln) for ln in local_sig.open(encoding='utf-8')]

    with zipfile.ZipFile(args.preflight_zip) as zf:
        sig_member = f'caches/{args.video_id}/signals.jsonl'
        pseudo_member = f'caches/{args.video_id}/pseudo_result.json'
        if sig_member not in zf.namelist():
            raise FileNotFoundError(f'Missing {sig_member} in {args.preflight_zip}')
        k_rows = [json.loads(ln) for ln in zf.read(sig_member).decode('utf-8').splitlines() if ln.strip()]
        k_pseudo = json.loads(zf.read(pseudo_member).decode('utf-8'))

    onset = int(local_meta['onset'])
    l_onset = local_rows[onset]['b2_details']
    k_onset = k_rows[onset]['b2_details']
    report = {
        'video_id': args.video_id,
        'local_frames': len(local_rows),
        'kaggle_frames': len(k_rows),
        'frame_count_match': len(local_rows) == len(k_rows),
        'onset_frame': onset,
        'local_tracks_at_onset': len(l_onset['tracks']),
        'kaggle_tracks_at_onset': len(k_onset['tracks']),
        'local_cands_at_onset': len(l_onset['candidates']),
        'kaggle_cands_at_onset': len(k_onset['candidates']),
        'kaggle_pseudo_result': k_pseudo,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
