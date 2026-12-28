"""Phase 2 & 4: Build centralized stratified review queue and analyze Kaggle candidate coverage.

Produces:
- outputs/data_audits/v021_pair_temporal_pilot_ready/centralized_review_queue.json
- outputs/data_audits/v021_pair_temporal_pilot_ready/candidate_coverage_analysis.json
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _box_iou(a: list[float], b: list[float]) -> float:
    x = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = x * y
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _union_box(a: list[float], b: list[float]) -> list[float]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _accident_rel_path(meta: dict) -> str:
    rp = meta.get('local_rel_path') or meta.get('rel_path', '')
    if rp.startswith('real_videos/'):
        return f'data_raw/accident/public_selected/{rp}'
    return rp


def _build_proposals(row: dict, zone: list[float] | None) -> list[dict]:
    tracks = {int(t['track_id']): t for t in row['b2_details']['tracks'] if t.get('observed', True)}
    out = []
    for c in row['b2_details'].get('candidates', []):
        tids = [int(x) for x in c['track_ids']]
        if tids[0] not in tracks or tids[1] not in tracks:
            continue
        ta, tb = tracks[tids[0]], tracks[tids[1]]
        ub = _union_box(ta['bbox_norm'], tb['bbox_norm'])
        gt_iou = _box_iou(ub, zone) if (zone and len(zone) == 4) else 0.0
        out.append({
            'track_ids': tids,
            'overlap_with_impact_region': round(gt_iou, 4),
            'pair_iou': round(float(c.get('iou') or 0.0), 4),
            'distance_norm': round(float(c.get('distance_norm') or 0.0), 4),
            'track_ages': [int(ta.get('track_age', 1)), int(tb.get('track_age', 1))],
        })
    out.sort(key=lambda p: (-p['overlap_with_impact_region'], p['distance_norm']))
    return out[:6]


def main() -> None:
    rel_dir = ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready'
    v015_dir = ROOT / 'outputs/data_audits/v015_kaggle_manifests'
    v011_rep = json.loads((ROOT / 'outputs/shared_evaluations/v011_development_batch/development_report.json').read_text(encoding='utf-8'))
    v011_by_vid = {v['id']: v for v in v011_rep.get('videos', [])}

    b1_man = {v['video_id']: v for v in json.loads((v015_dir / 'positive_batch_001_manifest.json').read_text(encoding='utf-8'))['videos']}
    b2_man = {v['video_id']: v for v in json.loads((v015_dir / 'positive_batch_002_manifest.json').read_text(encoding='utf-8'))['videos']}
    neg_man = {v['video_id']: v for v in json.loads((v015_dir / 'negative_batch_001_manifest.json').read_text(encoding='utf-8'))['videos']}

    # Load ACCIDENT metadata for stratified attributes (type, day_time, quality)
    acc_meta = {}
    meta_path = ROOT / 'data_raw/accident/public_selected/metadata/matched_annotations.jsonl'
    if meta_path.is_file():
        for line in meta_path.open(encoding='utf-8'):
            if line.strip():
                obj = json.loads(line)
                acc_meta[obj['video_id']] = obj

    # Phase 4: Analyze all 146 Kaggle videos across Batch 1 (kaggle_raw_0) & Batch 2 (kaggle_raw_1)
    coverage_items = []
    near_onset_cases = []
    pseudo_pool = []
    uncertain_pool = []

    for batch_tag, raw_sub, man_map in [
        ('kaggle_batch_1', 'kaggle_raw_0', b1_man),
        ('kaggle_batch_2', 'kaggle_raw_1', b2_man),
    ]:
        caches_dir = rel_dir / raw_sub / 'caches'
        for vid, meta in sorted(man_map.items()):
            sig_path = caches_dir / vid / 'signals.jsonl'
            pseudo_path = caches_dir / vid / 'pseudo_result.json'
            if not sig_path.is_file() or not pseudo_path.is_file():
                continue
            rows = [json.loads(line) for line in sig_path.open(encoding='utf-8')]
            pseudo = json.loads(pseudo_path.read_text(encoding='utf-8'))
            onset = int(meta['accident_frame'])
            row_onset = rows[onset] if onset < len(rows) else rows[-1]
            cands_onset = row_onset['b2_details']['candidates']
            tracks_onset = [t for t in row_onset['b2_details']['tracks'] if t.get('observed', True)]
            cands_pm2 = sum(
                len(rows[f]['b2_details']['candidates'])
                for f in range(max(0, onset - 2), min(len(rows), onset + 3))
            )
            near_only = (len(cands_onset) == 0 and cands_pm2 > 0)
            am = acc_meta.get(vid, {})
            info = {
                'video': vid,
                'batch': batch_tag,
                'status': pseudo['status'],
                'reason': pseudo.get('reason'),
                'track_ids': pseudo.get('track_ids', []),
                'onset': onset,
                'total_frames': len(rows),
                'impact_timestamp_s': float(row_onset.get('timestamp_s', 0.0)),
                'track_count_at_onset': len(tracks_onset),
                'candidate_count_at_onset': len(cands_onset),
                'candidate_count_pm2': cands_pm2,
                'has_candidate_at_onset': len(cands_onset) > 0,
                'has_candidate_near_onset_only': near_only,
                'accident_type': am.get('type', 'unknown'),
                'day_time': am.get('day_time', 'unknown'),
                'quality': am.get('quality', 'unknown'),
                'source_group': meta.get('source_video_id') or meta.get('source_group'),
                'author_bbox_norm': meta.get('author_bbox_norm'),
                'path': _accident_rel_path(meta),
                'signal_rel_path': str(sig_path.relative_to(ROOT)).replace('\\', '/'),
                'video_sha256': meta.get('video_sha256', ''),
                'cache_sha256': _sha256(sig_path),
                'proposals': _build_proposals(row_onset, meta.get('author_bbox_norm')),
                'metrics': pseudo.get('metrics', {}),
            }
            coverage_items.append(info)
            if near_only:
                near_onset_cases.append(info)
            if pseudo['status'] == 'pseudo_label':
                pseudo_pool.append(info)
            else:
                uncertain_pool.append(info)

    # Also include the 22 local v011 pseudo-labels in the positive pool
    tdata = json.loads((rel_dir / 'temporal_data.json').read_text(encoding='utf-8'))
    pairs = json.loads((rel_dir / 'pair_annotations.json').read_text(encoding='utf-8'))
    for p in pairs:
        if p.get('label_provenance') == 'pseudo_label' and p.get('review_basis') != 'kaggle_4_gate_pseudo_label':
            vid = p['video']
            v = v011_by_vid.get(vid)
            if not v:
                continue
            sig_path = ROOT / 'outputs/system_evidence' / v['run'] / 'signals.jsonl'
            rows = [json.loads(line) for line in sig_path.open(encoding='utf-8')]
            onset = int(p['impact_frame'])
            row_onset = rows[onset] if onset < len(rows) else rows[-1]
            am = acc_meta.get(vid, {})
            pseudo_pool.append({
                'video': vid,
                'batch': 'local_v011',
                'status': 'pseudo_label',
                'reason': 'passed_4_gates',
                'track_ids': p['track_ids'],
                'onset': onset,
                'impact_timestamp_s': float(p['impact_timestamp_s']),
                'track_count_at_onset': len([t for t in row_onset['b2_details']['tracks'] if t.get('observed', True)]),
                'candidate_count_at_onset': len(row_onset['b2_details']['candidates']),
                'candidate_count_pm2': len(row_onset['b2_details']['candidates']),
                'has_candidate_at_onset': True,
                'has_candidate_near_onset_only': False,
                'accident_type': am.get('type', 'unknown'),
                'day_time': am.get('day_time', 'unknown'),
                'quality': am.get('quality', 'unknown'),
                'source_group': p['source_group'],
                'author_bbox_norm': v.get('author_bbox_norm'),
                'path': v['path'],
                'signal_rel_path': f"outputs/system_evidence/{v['run']}/signals.jsonl",
                'video_sha256': v['sha256'],
                'cache_sha256': v['signal_sha256'],
                'proposals': _build_proposals(row_onset, v.get('author_bbox_norm')),
                'metrics': p.get('metrics', {}),
            })

    # Stratified selection of 28 positive pseudo-labels across local_v011 (8), kaggle_batch_1 (12), kaggle_batch_2 (8)
    by_batch = defaultdict(list)
    for item in pseudo_pool:
        by_batch[item['batch']].append(item)

    selected_pos = []
    quotas = {'local_v011': 8, 'kaggle_batch_1': 12, 'kaggle_batch_2': 8}
    for bname, q in quotas.items():
        pool = sorted(
            by_batch[bname],
            key=lambda x: (
                x['accident_type'],
                x['day_time'],
                float(x.get('metrics', {}).get('env_iou', 0.5)),
                x['video'],
            ),
        )
        if len(pool) <= q:
            chosen = pool
        else:
            # Even stride across sorted stratum list so high- and low-confidence + all collision types are covered
            chosen = [pool[int(round(i * (len(pool) - 1) / (q - 1)))] for i in range(q)]
        for c in chosen:
            c_copy = dict(c)
            c_copy['priority'] = 'group_a_positive_pseudo'
            c_copy['review_group'] = 'A_positive_pseudo_stratified'
            c_copy['suggested_track_ids'] = c['track_ids']
            selected_pos.append(c_copy)

    # Group B: 11 near-onset (+/-2 frames) cases + 7 representative uncertain cases (18 total)
    selected_unc = []
    for item in near_onset_cases:
        # Find nearest frame in [onset-2, onset+2] that actually has candidates for proposals
        sig_path = ROOT / item['signal_rel_path']
        rows = [json.loads(line) for line in sig_path.open(encoding='utf-8')]
        onset = item['onset']
        best_f = onset
        for delta in (-1, 1, -2, 2):
            f = onset + delta
            if 0 <= f < len(rows) and rows[f]['b2_details']['candidates']:
                best_f = f
                break
        c_copy = dict(item)
        c_copy['priority'] = 'group_b_near_onset_pm2'
        c_copy['review_group'] = 'B_near_onset_and_uncertain'
        c_copy['nearest_candidate_frame'] = best_f
        c_copy['proposals'] = _build_proposals(rows[best_f], item.get('author_bbox_norm'))
        c_copy['suggested_track_ids'] = c_copy['proposals'][0]['track_ids'] if c_copy['proposals'] else []
        selected_unc.append(c_copy)

    other_unc = [u for u in uncertain_pool if not u['has_candidate_near_onset_only'] and u['has_candidate_at_onset']]
    other_unc.sort(key=lambda x: (x['reason'] or '', x['batch'], x['video']))
    for i in range(min(7, len(other_unc))):
        idx = int(round(i * (len(other_unc) - 1) / max(1, min(7, len(other_unc)) - 1)))
        c_copy = dict(other_unc[idx])
        c_copy['priority'] = 'group_b_uncertain_at_onset'
        c_copy['review_group'] = 'B_near_onset_and_uncertain'
        c_copy['suggested_track_ids'] = c_copy['proposals'][0]['track_ids'] if c_copy['proposals'] else []
        selected_unc.append(c_copy)

    # Group C: 18 hard & same-source negative pairs (10 weak_same_source_negative + 8 TAD/DETRAC hard negatives)
    neg_records = [r for r in tdata['records'] if r['label'] == 0]
    ss_negs = [r for r in neg_records if r.get('label_provenance') == 'weak_same_source_negative']
    ext_negs = [r for r in neg_records if r.get('label_provenance') != 'weak_same_source_negative']

    # Sort by highest peak IoU / lowest min distance in window (hardest negatives first)
    def _neg_hardness(rec: dict) -> tuple[float, float, str]:
        agg = rec.get('t0_aggregate_features', [])
        max_iou = float(agg[3]) if len(agg) > 3 else 0.0
        min_dist = float(agg[0]) if len(agg) > 0 else 1.0
        return (-max_iou, min_dist, f"{rec['video_id']}_{rec['frame']}")

    ss_negs.sort(key=_neg_hardness)
    ext_negs.sort(key=_neg_hardness)

    def _record_to_queue_item(rec: dict, priority: str) -> dict | None:
        vid = rec['video_id']
        frame_idx = int(rec['frame'])
        if vid in b1_man:
            meta = b1_man[vid]
            vpath = _accident_rel_path(meta)
            spath = f"outputs/data_audits/v021_pair_temporal_pilot_ready/kaggle_raw_0/caches/{vid}/signals.jsonl"
            zone = meta.get('author_bbox_norm')
            vsha = meta.get('video_sha256', '')
        elif vid in b2_man:
            meta = b2_man[vid]
            vpath = _accident_rel_path(meta)
            spath = f"outputs/data_audits/v021_pair_temporal_pilot_ready/kaggle_raw_1/caches/{vid}/signals.jsonl"
            zone = meta.get('author_bbox_norm')
            vsha = meta.get('video_sha256', '')
        elif vid in neg_man:
            meta = neg_man[vid]
            vpath = _accident_rel_path(meta)
            spath = f"outputs/data_audits/v021_pair_temporal_pilot_ready/kaggle_neg_raw_0/caches/{vid}/signals.jsonl"
            zone = None
            vsha = meta.get('video_sha256', '')
        elif vid in v011_by_vid:
            v = v011_by_vid[vid]
            vpath = v['path']
            spath = f"outputs/system_evidence/{v['run']}/signals.jsonl"
            zone = v.get('author_bbox_norm')
            vsha = v['sha256']
        else:
            return None
        sig_full = ROOT / spath
        if not sig_full.is_file():
            return None
        rows = [json.loads(line) for line in sig_full.open(encoding='utf-8')]
        row_f = rows[frame_idx] if frame_idx < len(rows) else rows[-1]
        win_frames = [f for f in (rec.get('window_frame_indices') or [frame_idx]) if f is not None]
        win_pts = [float(t) for t in (rec.get('window_pts_s') or []) if t is not None]
        w_start_f = min(win_frames) if win_frames else frame_idx
        w_end_f = max(win_frames) if win_frames else frame_idx
        w_start_s = min(win_pts) if win_pts else float(rows[w_start_f].get('timestamp_s', 0.0))
        w_end_s = max(win_pts) if win_pts else float(rows[w_end_f].get('timestamp_s', 0.0))
        return {
            'video': f"{vid}__neg_f{frame_idx}_{rec['track_ids'][0]}_{rec['track_ids'][1]}",
            'raw_video_id': vid,
            'batch': rec.get('label_source', 'negative_pool'),
            'dataset': rec.get('source_dataset', 'unknown'),
            'status': 'negative_candidate',
            'reason': rec.get('scenario', 'hard_negative'),
            'track_ids': rec['track_ids'],
            'suggested_track_ids': rec['track_ids'],
            'onset': frame_idx,
            'end': frame_idx,
            'total_frames': len(rows),
            'impact_timestamp_s': float(row_f.get('timestamp_s', 0.0)),
            'window_start_frame': w_start_f,
            'window_end_frame': w_end_f,
            'window_start_s': round(w_start_s, 3),
            'window_end_s': round(w_end_s, 3),
            'window_frame_indices': win_frames,
            'track_count_at_onset': len([t for t in row_f['b2_details']['tracks'] if t.get('observed', True)]),
            'candidate_count_at_onset': len(row_f['b2_details']['candidates']),
            'source_group': rec['group_id'],
            'author_bbox_norm': zone,
            'path': vpath,
            'signal_rel_path': spath,
            'video_sha256': vsha,
            'cache_sha256': _sha256(sig_full),
            'priority': priority,
            'review_group': 'C_hard_and_same_source_negatives',
            'proposals': _build_proposals(row_f, zone),
        }

    selected_neg = []
    seen_neg_vids = set()
    for r in ss_negs:
        if r['video_id'] in seen_neg_vids:
            continue
        item = _record_to_queue_item(r, 'group_c_same_source_negative')
        if item:
            selected_neg.append(item)
            seen_neg_vids.add(r['video_id'])
        if len(selected_neg) >= 10:
            break

    for r in ext_negs:
        if r['video_id'] in seen_neg_vids:
            continue
        item = _record_to_queue_item(r, 'group_c_hard_negative')
        if item:
            selected_neg.append(item)
            seen_neg_vids.add(r['video_id'])
        if len(selected_neg) >= 18:
            break

    full_queue = selected_pos + selected_unc + selected_neg
    queue_out = rel_dir / 'centralized_review_queue.json'
    queue_out.write_text(json.dumps(full_queue, indent=2, ensure_ascii=False), encoding='utf-8')

    # Phase 4: Candidate coverage analysis report
    reason_counts = Counter((x['batch'], x['status'], x['reason'], x['has_candidate_at_onset'], x['has_candidate_near_onset_only']) for x in coverage_items)
    coverage_report = {
        'total_kaggle_author_train_videos': len(coverage_items),
        'candidate_at_exact_onset': sum(1 for x in coverage_items if x['has_candidate_at_onset']),
        'candidate_at_exact_onset_rate': round(sum(1 for x in coverage_items if x['has_candidate_at_onset']) / max(1, len(coverage_items)), 4),
        'pseudo_labels_accepted': sum(1 for x in coverage_items if x['status'] == 'pseudo_label'),
        'uncertain_total': sum(1 for x in coverage_items if x['status'] != 'pseudo_label'),
        'candidate_near_onset_pm2_only_count': len(near_onset_cases),
        'candidate_near_onset_pm2_videos': [
            {
                'video': x['video'],
                'batch': x['batch'],
                'onset': x['onset'],
                'reason_at_onset': x['reason'],
                'track_count_at_onset': x['track_count_at_onset'],
                'candidate_count_pm2': x['candidate_count_pm2'],
            }
            for x in near_onset_cases
        ],
        'breakdown_by_batch_and_reason': [
            {
                'batch': k[0],
                'status': k[1],
                'reason': k[2],
                'has_candidate_at_onset': k[3],
                'has_candidate_near_onset_only': k[4],
                'count': v,
            }
            for k, v in sorted(reason_counts.items(), key=lambda item: (item[0][0], item[0][1], str(item[0][2])))
        ],
        'centralized_review_queue_summary': {
            'queue_path': str(queue_out.relative_to(ROOT)).replace('\\', '/'),
            'total_items': len(full_queue),
            'group_a_positive_pseudo_stratified': len(selected_pos),
            'group_b_near_onset_and_uncertain': len(selected_unc),
            'group_c_hard_and_same_source_negatives': len(selected_neg),
        },
    }
    cov_out = rel_dir / 'candidate_coverage_analysis.json'
    cov_out.write_text(json.dumps(coverage_report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(coverage_report['centralized_review_queue_summary'], indent=2, ensure_ascii=False))
    print(f"Near-onset (+/-2 frames) cases: {len(near_onset_cases)}")


if __name__ == '__main__':
    main()
