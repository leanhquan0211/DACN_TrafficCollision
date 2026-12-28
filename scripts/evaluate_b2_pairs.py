"""Chấm riêng bảy ca có nhãn cặp, dựa trên cảnh báo và cache development đã khóa."""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_b2_collision import read
from scripts.evaluate_precision import load_video
from scripts.run_collision_mvp import write_json
from scripts.score_expanded_development import csv_rows
from src.b2_collision import candidate_pairs
from src.data_preparation import sha256_file
from src.storage_paths import artifact_path, output_path


SNAPSHOTS = {
    'B2 frozen': ('v011_development_batch', '3dc09d1f9f5792bea948c777250fa3764ecb283e7dabdaf64b1433dcd027342a'),
    'PTS v1': ('v014_b2_collision_pts', '716f083a8f58e586cf8a735dc39ee97eed2ff5a15feac43f66f0a202f11ea7c7'),
    'PTS v2': ('v015_b2_collision_pts_confirmed', '3619c49ce2847bfff3dd5d185fdcbbe56e7fba3af1b3e0726c58e7d48af16ca5'),
}
REVIEW_SHA = '25d4d594a3ea0b1eccafba0acda51674194edb915191e370bebec92c1a7aaa72'
PROTOCOL = 'b2-pair-aware-v1'


def checked_read(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f'Snapshot sai SHA: {path}')
    return read(path)


def score_pair(verified_ids, alerts, candidates_at_edge):
    """Cạnh đúng thời gian và đúng ID đầu tiên được match; các cạnh đúng cặp sau là lặp."""
    same_seen = False
    marks = []
    for alert in alerts:
        candidates = sorted({tuple(sorted(ids)) for ids in candidates_at_edge(alert)})
        pair_ok = tuple(sorted(verified_ids)) in candidates
        in_window = alert['classification'] in ('tp', 'duplicate')
        if pair_ok and in_window:
            outcome = 'correct_pair_duplicate' if same_seen else 'correct_pair_tp'
            same_seen = True
        elif in_window:
            outcome = 'in_window_wrong_pair' if candidates else 'in_window_pair_unavailable'
        elif pair_ok:
            outcome = 'correct_pair_outside_window'
        else:
            outcome = 'outside_window_no_correct_pair'
        marks.append(dict(frame=alert['frame'], timestamp_s=alert['timestamp_s'],
                          official_time_class=alert['classification'], in_window=in_window,
                          pairs_at_trigger=candidates, same_verified_track_ids=pair_ok, outcome=outcome))
    return marks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    snapshots = {name: checked_read(output_path(ROOT,'shared_evaluation',folder)/'development_report.json',digest)
                 for name,(folder,digest) in SNAPSHOTS.items()}
    baseline = snapshots['B2 frozen']
    lock = read(ROOT/'configs/b2_baseline_freeze_v1.json')
    evaluator = 'src/expanded_event_evaluator.py'
    if sha256_file(ROOT/evaluator) != lock['source_sha256'][evaluator]:
        raise ValueError('Evaluator chính thức khác freeze.')
    reviewed = checked_read(ROOT/'data/reviews/b2_pair_visual_review_v2.json', REVIEW_SHA)
    verified = [row for row in reviewed['decisions'] if row['status']=='verified']
    if len(verified)!=7 or len({row['video'] for row in verified})!=7:
        raise ValueError('Cần đúng bảy ca có nhãn cặp.')
    videos = {name:{v['id']:v for v in report['videos']} for name,report in snapshots.items()}
    comparisons, edges = [], []
    for truth in verified:
        key = truth['video']
        video = videos['B2 frozen'][key]
        info, rows, pts = load_video(video)
        if (video['sha256']!=truth['video_sha256'] or video['signal_sha256']!=truth['cache_sha256'] or
                sha256_file(artifact_path(ROOT,truth['evidence']))!=truth['evidence_sha256']):
            raise ValueError(f'Nhãn cặp khác SHA: {key}')
        first,last = truth['reviewed_frames']
        ids = sorted(truth['track_ids'])
        onset = video['onset']
        policy = baseline['policy']
        end = (pts[onset]+policy['impact_detection_post_s'] if video['label']=='point'
               else pts[video['end']]+policy['interval_post_grace_s'])
        if not first<=onset<=last or video['label']=='negative':
            raise ValueError(f'Impact ngoài vùng nhãn xác minh: {key}')
        frame_indexes = range(first,last+1)
        for name,report in snapshots.items():
            legacy = name=='B2 frozen'
            method = videos[name][key]['methods']['B2' if legacy else 'B2 PTS collision']
            if method['censored']:
                raise ValueError(f'Ca bị censor trong phép chấm chính thức: {key}')
            if legacy:
                at_frame = [row for row in frame_indexes
                            if any(p['track_ids']==ids for p in rows[row]['b2_details']['candidates'])]
                def at_edge(a):
                    return [p['track_ids'] for p in rows[a['frame']]['B2']['active_pairs']]
            else:
                cfg = report.get('resolved_config') or read(ROOT/'configs/b2_collision_pts_v1.json')
                # Tỉ lệ khung hình lấy từ cùng helper đã dùng cho replay PTS.
                from scripts.evaluate_region_dedup import dimensions
                width,height = dimensions(video)
                at_frame = [i for i in frame_indexes if tuple(ids) in
                            dict(candidate_pairs(rows[i]['b2_details']['tracks'],width/height,cfg))]
                def at_edge(a):
                    return [a['track_ids']]
            details = score_pair(ids, method['alerts'], at_edge)
            counts = Counter(mark['outcome'] for mark in details)
            if any(mark['in_window'] != (pts[onset]<=mark['timestamp_s']<=end+1e-8) for mark in details):
                raise ValueError(f'Cửa sổ chính thức không khớp: {key}')
            comparisons.append(dict(video=key,method=name,truth_pair=ids,impact_frame=onset,
                                    reviewed_frames=[first,last],candidate_at_impact=onset in at_frame,
                                    candidate_reviewed_frames=len(at_frame),num_reviewed_frames=len(frame_indexes),
                                    official_window_s=[pts[onset],end],
                                    any_time_match=any(mark['in_window'] for mark in details),
                                    correct_pair_tp=counts['correct_pair_tp'],
                                    correct_pair_duplicates=counts['correct_pair_duplicate'],
                                    wrong_pair_in_window=counts['in_window_wrong_pair'],
                                    pair_unavailable_in_window=counts['in_window_pair_unavailable'],
                                    same_pair_outside_window=counts['correct_pair_outside_window']))
            edges.extend(dict(video=key,method=name,**mark) for mark in details)

    fields = ('candidate_at_impact','candidate_reviewed_frames','num_reviewed_frames','any_time_match',
              'correct_pair_tp','correct_pair_duplicates','wrong_pair_in_window',
              'pair_unavailable_in_window','same_pair_outside_window')
    summary = {name:{field:sum(row[field] for row in comparisons if row['method']==name) for field in fields}
               for name in snapshots}
    target = output_path(ROOT,'shared_evaluation',args.version)
    target.mkdir(parents=True,exist_ok=False)
    csv_rows(target/'pair_summary.csv',[dict(method=name,events=7,**counts) for name,counts in summary.items()])
    csv_rows(target/'pair_cases.csv',comparisons)
    csv_rows(target/'pair_alerts.csv',edges)
    write_json(target/'pair_evaluation.json',dict(protocol=PROTOCOL, official_policy=baseline['policy']['version'],
               snapshots=SNAPSHOTS, review_sha256=REVIEW_SHA,
               evaluator_sha256=lock['source_sha256'][evaluator], summary=summary,cases=comparisons,alerts=edges,
               scope='Seven selected development cases. Pair identity beyond reviewed frames uses cached ID continuity.'))


if __name__=='__main__':
    main()
