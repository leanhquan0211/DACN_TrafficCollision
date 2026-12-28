"""Section 3: Verify File Integrity, SHA256, MP4 Readability, Frame Count, FPS, PTS & Duration (NO Model Inference)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for ch in iter(lambda: f.read(1024 * 1024), b''):
            h.update(ch)
    return h.hexdigest()


def _probe_mp4(p: Path) -> dict:
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        return {'readable': False, 'error': 'cv2_open_failed'}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    ok_first, _ = cap.read()
    last_pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
    cap.release()
    dur_s = round(n_reported / fps, 3) if fps > 0 and n_reported > 0 else 0.0
    return {
        'readable': bool(ok_first and n_reported > 0),
        'width': w,
        'height': h,
        'fps': round(fps, 4),
        'reported_frames': n_reported,
        'duration_s': dur_s,
        'first_pts_ms': round(last_pts_ms, 2),
        'size_bytes': p.stat().st_size,
        'sha256': _sha256(p),
    }


def main() -> None:
    out_dir = ROOT / 'outputs/data_audits/v028_global_inventory_and_cohorts'
    cohort_b = json.loads((out_dir / 'cohort_b_extended_eval_manifest.json').read_text(encoding='utf-8'))
    cohort_c = json.loads((out_dir / 'cohort_c_fully_independent_manifest.json').read_text(encoding='utf-8'))

    unique_videos: dict[str, Path] = {}
    for x in cohort_b['positives'] + cohort_c['positives']:
        if x.get('rel_path'):
            unique_videos[x['video_id']] = ROOT / 'data_raw/accident/public_selected' / x['rel_path']
        elif x.get('zip_member'):
            unique_videos[x['video_id']] = ROOT / 'data_raw/tad/public_selected' / x['zip_member']
    for x in cohort_b['negatives'] + cohort_c['negatives']:
        if x.get('zip_member'):
            unique_videos[x['video_id']] = ROOT / 'data_raw/tad/public_selected' / x['zip_member']

    records = {}
    readable_ok = 0
    missing = []
    unreadable = []
    for vid, vp in sorted(unique_videos.items()):
        if not vp.is_file():
            missing.append(vid)
            continue
        info = _probe_mp4(vp)
        records[vid] = info
        if info['readable']:
            readable_ok += 1
        else:
            unreadable.append(vid)

    summary = {
        'unique_videos_across_b_and_c': len(unique_videos),
        'present_on_disk': len(records),
        'readable_ok': readable_ok,
        'missing_count': len(missing),
        'missing_ids': missing[:20],
        'unreadable_count': len(unreadable),
        'unreadable_ids': unreadable[:20],
        'total_duration_s': round(sum(r['duration_s'] for r in records.values() if r.get('readable')), 2),
    }
    (out_dir / 'materialized_media_integrity.json').write_text(json.dumps({'summary': summary, 'videos': records}, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
