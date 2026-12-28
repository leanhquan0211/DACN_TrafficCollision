"""Replay các cấu hình đã khóa, chấm sự kiện theo PTS và xuất chi tiết lỗi."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_development_signals import diagnostic_spans, explain, trigger_trace
from scripts.evaluate_development_batch import history_branch, read
from scripts.run_collision_mvp import SceneAlerts, write_json
from src.analysis_signals import PairReplay
from src.data_preparation import sha256_file
from src.development_reconfirmation import renew_scene_edges
from src.expanded_event_evaluator import REFERENCE_ROLES, aggregate, score_episode_window
from src.storage_paths import artifact_path, output_path

COMPARE = {'B1 EMA': 'B1', 'B2 history': 'B2', 'B2 coherent': 'B2', 'Fusion AND history': 'Fusion AND'}
RENEW_COMPARE = {'Fusion OR branch renew': 'Fusion OR', 'Fusion AND history pair renew': 'Fusion AND history'}


def signals(rows, report, policy):
    """Mỗi biến thể dùng cùng frame và cùng FSM cấp video, chỉ đổi tín hiệu đầu vào."""
    history_trace, coherent_trace = [], []
    # Giá trị đã khóa trong mô tả protocol v1, trước khi đọc kết quả batch.
    history_seconds = policy.get('pair_history_s', 0.25)
    history, _ = history_branch(rows, report['b2_fsm'], history_seconds, trace=history_trace)
    coherent, _ = history_branch(rows, report['b2_fsm'], history_seconds,
                                 ('overlap', 'approaching'), coherent_trace)
    raw = {
        'B0': [r['B0']['active'] for r in rows],
        'B1': [r['B1']['kofn_on'] for r in rows],
        'B1 EMA': [r['B1']['ema_on'] for r in rows],
        'B2': [r['B2']['active'] for r in rows],
        'B2 history': history,
        'B2 coherent': coherent,
    }
    aligned = list(zip(raw['B1'], raw['B2'], history, strict=True))
    raw.update({'Fusion OR': [a or b for a, b, _ in aligned],
                'Fusion AND': [a and b for a, b, _ in aligned],
                'Fusion AND history': [a and h for a, _, h in aligned]})
    return raw, {'B2 history': history_trace, 'B2 coherent': coherent_trace, 'Fusion AND history': history_trace}


def scene_edges(rows, signal, quiet):
    """Lấy cạnh mở đợt thực tế và frame cuối có tín hiệu trong mỗi đợt."""
    merger = SceneAlerts('b1-only', quiet)
    for row, on in zip(rows, signal, strict=True):
        merger.step(dict(frame_index=row['frame_index'], timestamp_s=row['timestamp_s'],
                         B1={'active': on}, B2={'active': False}))
    return merger.events


def explain_miss(name, onset, end, rows, raw, episodes, high, minimum_track_age):
    """Chẩn đoán bằng dấu vết trong cửa sổ nhãn, không suy danh tính hay vận tốc xe."""
    window = slice(onset, end+1)
    image = any(raw['B0'][window])
    b1 = any(raw['B1 EMA' if name == 'B1 EMA' else 'B1'][window])
    peak = max(r['B0']['max_confidence'] for r in rows[window])
    candidates = [p for r in rows[window] for p in r['b2_details']['candidates']]
    high_frames = defaultdict(list)
    for row in rows[window]:
        for pair in row['b2_details']['candidates']:
            if pair['rule_score'] >= high:
                high_frames[tuple(pair['track_ids'])].append(row['frame_index'])
    b2_name = 'B2 history' if name.startswith('Fusion AND history') else name if name.startswith('B2 ') else 'B2'
    b2 = any(raw[b2_name][window])
    already_open = any(e['frame_index'] < onset <= e['last_signal_frame'] for e in episodes)
    if any(raw[name][window]):
        reason = 'scene_fsm_already_open' if already_open else 'scene_edge_missing'
    elif name == 'B0' or (name.startswith('B1') and not image):
        reason = 'b0_below_threshold'
    elif name.startswith('B1'):
        reason = 'b1_filtered_threshold_peaks'
    elif name.startswith('Fusion'):
        reason = 'fusion_no_joint_frame' if b1 and b2 else 'fusion_missing_branch'
    elif not candidates:
        reason = 'b2_no_candidate_pair'
    elif max(p['rule_score'] for p in candidates) < high:
        reason = 'b2_no_high_score'
    else:
        reason = 'b2_gate_or_pair_fsm'
    return dict(reason=reason, last_label_frame=end, b0_peak=peak, b0_on=image, b1_on=b1, b2_on=b2,
                candidate_frames=sum(bool(r['b2_details']['candidates']) for r in rows[window]),
                max_motion_score=max((p['rule_score'] for p in candidates), default=None),
                high_pairs_in_window=len(high_frames),
                max_observations_for_one_high_pair=max(map(len, high_frames.values()), default=0),
                any_consecutive_high_pair=any(b==a+1 for frames in high_frames.values()
                                              for a,b in zip(frames, frames[1:])),
                candidate_cap_frames=sum(bool(r['b2_details']['candidate_cap_reached']) for r in rows[window]),
                frames_with_tracks=sum(bool(r['b2_details']['tracks']) for r in rows[window]),
                frames_with_two_tracks=sum(len(r['b2_details']['tracks'])>=2 for r in rows[window]),
                frames_with_two_mature_tracks=sum(
                    sum(t['track_age']>=minimum_track_age for t in r['b2_details']['tracks'])>=2
                    for r in rows[window]),
                track_observation_gaps=sum(bool(r['b2_details']['missing_track_ids']) for r in rows[window]))


def inspect(spec, saved, policy):
    folder = output_path(ROOT, 'system_evidence', saved['run'])
    report = read(folder/'events.json')
    status = read(folder/'status.json')
    signal_file = folder/'signals.jsonl'
    if (status['stage'] != 'completed' or report['source_sha256'] != spec['sha256'] or
            sha256_file(signal_file) != saved['signal_sha256']):
        raise ValueError(f"Cache khác receipt của {spec['id']}.")
    with signal_file.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    pts = [row['timestamp_s'] for row in rows]
    if len(rows) != spec['count'] or pts[0] != 0 or any(
            row['frame_index'] != i or (i and pts[i-1] >= pts[i]) for i, row in enumerate(rows)):
        raise ValueError(f"Trục frame/PTS sai ở {spec['id']}.")
    if 'impact_pts_s' in spec and abs(spec['impact_pts_s']-pts[spec['onset']]) > .001:
        raise ValueError(f"Mốc impact không khớp PTS cache của {spec['id']}.")
    fps = report['presentation_fps']
    verified_fps = spec.get('verified_fps')
    if verified_fps and abs(verified_fps-fps) > .001:
        raise ValueError(f"FPS không khớp ở {spec['id']}.")
    video = dict(**spec, run=folder.name, duration_seconds=pts[-1]+1/fps,
                 duration_basis='relative MP4 PTS plus final nominal frame interval',
                 presentation_fps=fps, signal_sha256=saved['signal_sha256'])
    if spec.get('duplicate_of') or spec['role'] in REFERENCE_ROLES:
        note = 'same_source_event_visual_duplicate' if spec.get('duplicate_of') else 'historical_holdout_reference_only'
        return dict(**video, methods={}, scoring_note=note), [], []
    quiet = report['scene_rearm_quiet_frames']
    high = report['b2_fsm']['high']
    active, variants = signals(rows, report, policy)
    all_edges = {name:scene_edges(rows, flags, quiet) for name, flags in active.items()}
    if policy.get('reconfirmation'):
        stimulus = {
            'Fusion OR branch renew': [e['frame_index'] for branch in ('B1','B2') for e in all_edges[branch]],
            'Fusion AND history pair renew': [i for i, trace in enumerate(variants['B2 history'])
                                               if trace['emitted']],
        }
        for name, original in RENEW_COMPARE.items():
            active[name] = active[original]
            all_edges[name] = renew_scene_edges(rows, active[name], all_edges[original], stimulus[name], quiet)
        variants['Fusion AND history pair renew'] = variants['B2 history']
    methods = {}
    false_cases = []
    case_id = dict(video=spec['id'], dataset=spec['dataset'], run=folder.name)
    if spec['label'] == 'negative':
        pair_replay, baseline_trace = PairReplay(report['b2_fsm']), []
        for row in rows:
            emitted, states = pair_replay.step(row)
            baseline_trace.append(dict(emitted=emitted, states=states, active_pairs=row['B2']['active_pairs']))
    for name, flags in active.items():
        episodes = all_edges[name]
        result = score_episode_window(spec, pts, flags, episodes, policy)
        methods[name] = result
        if result['missed']:
            onset = spec['onset']
            last = (spec['end'] if spec['label'] == 'interval' else
                    bisect_right(pts, pts[onset]+policy['impact_detection_post_s']+1e-8)-1)
            result['missed'][0].update(explain_miss(name, onset, last, rows, active, episodes, high,
                                                   report['b2_config']['min_track_age']))
        if spec['label'] != 'negative':
            continue
        trace = variants.get(name, baseline_trace)
        for alert in result['alerts']:
            i = alert['frame']
            detail = trigger_trace(rows, i, report['b2_fsm'], trace[i])
            image = not name.startswith('B2') and (not name.startswith('Fusion OR') or active['B1'][i])
            motion = (name.startswith('B2') or name.startswith('Fusion AND') or
                      (name.startswith('Fusion OR') and active['B2'][i]))
            reasons = explain([detail], detail, motion, image)
            recent_gaps = {ident for row in rows[max(0, i-4):i+1]
                           for ident in row['b2_details']['missing_track_ids']}
            if motion and any(recent_gaps.intersection(p['track_ids']) for p in detail['high_pairs']
                              if p['confirmed_active']):
                reasons.append('observation_gap_near_trigger')
            if motion:
                for pair in detail['high_pairs']:
                    if pair['confirmed_active']:
                        pair['recent_scores'] = [
                            dict(frame=row['frame_index'], timestamp_s=row['timestamp_s'],
                                 score=next((p['rule_score'] for p in row['b2_details']['candidates']
                                             if p['track_ids']==pair['track_ids']), None))
                            for row in rows[max(0, i-4):i+1]]
            branches = (['B0'] if name == 'B0' else
                        [branch for branch, on in [('B1', image), ('B2', motion)] if on])
            false_cases.append(dict(**case_id, **alert, method=name, flags=reasons, trigger=detail,
                                    trigger_branches=branches,
                                    scene_quiet_frames=quiet,
                                    scene_state='renewed_scene_edge' if alert.get('renewed') else 'new_scene_edge'))
    span_cases = [dict(**case_id, **span) for span in diagnostic_spans(rows, report, quiet)]
    return dict(**video, methods=methods), false_cases, span_cases


def csv_rows(path, rows):
    if rows:
        temporary = path.with_suffix('.part')
        with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True)
    parser.add_argument('--reconfirm-from', help='Replay từ batch đóng băng theo protocol tái xác nhận.')
    args = parser.parse_args()
    target = output_path(ROOT, 'shared_evaluation', args.version)
    if (target/'development_report.json').exists():
        raise FileExistsError('Báo cáo đã hoàn thành. Giữ nguyên evidence của version này.')
    source_target = target
    if args.reconfirm_from:
        source_target = output_path(ROOT, 'shared_evaluation', args.reconfirm_from)
    provenance = read(source_target/'batch_manifest.json')
    manifest_path = artifact_path(ROOT, provenance['manifest'])
    if sha256_file(manifest_path) != provenance['manifest_sha256']:
        raise ValueError('Manifest đã thay đổi.')
    manifest = read(manifest_path)
    review_path = manifest_path.with_name('duplicate_review.json')
    duplicates = {}
    if review_path.is_file():
        review = read(review_path)
        if review['manifest_sha256'] != provenance['manifest_sha256']:
            raise ValueError('Phiếu rà trùng thuộc manifest khác.')
        if sha256_file(review_path.with_name('accident_duplicate_visual_review.jpg')) != review['comparison_sha256']:
            raise ValueError('Ảnh đối chiếu không khớp fingerprint trong phiếu rà trùng.')
        sources = {v['id']:v for v in manifest['videos']}
        duplicates = {row['reference_only']:row['retained'] for row in review['confirmed_pairs']}
        for duplicate, keeper in duplicates.items():
            if (keeper in duplicates or duplicate not in sources or keeper not in sources or
                    sources[duplicate]['dataset'] != sources[keeper]['dataset'] or
                    sources[keeper]['count'] <= sources[duplicate]['count']):
                raise ValueError('Quyết định giữ bản dài hơn không khớp manifest.')
    policy_path = artifact_path(ROOT, manifest['config'])
    if sha256_file(policy_path) not in {e['sha256'] for e in manifest['files'] if e['path']==manifest['config']}:
        raise ValueError('Protocol đã thay đổi sau khi khóa tập development.')
    policy = read(policy_path)
    comparisons = COMPARE
    if args.reconfirm_from:
        source_report = source_target/'development_report.json'
        reconfirm_file = ROOT/'configs/development_reconfirmation_v1.json'
        experiment = read(reconfirm_file)
        if (experiment['base_batch'] != args.reconfirm_from or experiment['event_protocol'] != policy['version']
                or not source_report.is_file()):
            raise ValueError('Batch nguồn hoặc protocol tái xác nhận không đúng cấu hình đã khóa.')
        policy['reconfirmation'] = experiment
        comparisons = {**COMPARE, **RENEW_COMPARE}
        target.mkdir(parents=True, exist_ok=False)
        write_json(target/'artifact_identity.json', dict(name='Đối chứng tái xác nhận sự kiện', kind='shared_evaluation'))
        write_json(target/'batch_manifest.json', dict(**provenance, replay_from=args.reconfirm_from,
                      source_report_sha256=sha256_file(source_report), reconfirmation_sha256=sha256_file(reconfirm_file),
                      reconfirmation_code_sha256=sha256_file(ROOT/'src/development_reconfirmation.py')))
    state = read(source_target/'inference_status.json')
    if not state.get('finished'):
        raise ValueError('Inference đang chạy. Chờ trạng thái finished trước khi chấm.')
    videos, cases, spans = [], [], []
    failures = {ident:f'{error["type"]}: {error["message"]}' for ident, error in state['errors'].items()}
    for spec in manifest['videos']:
        ident = spec['id']
        if ident in duplicates:
            spec = dict(**spec, duplicate_of=duplicates[ident])
        if ident in state['completed']:
            try:
                video, video_cases, video_spans = inspect(spec, state['completed'][ident], policy)
            except (OSError, ValueError, KeyError, IndexError) as exc:
                failures[ident] = f'{type(exc).__name__}: {exc}'
                continue
            videos.append(video)
            cases.extend(video_cases)
            spans.extend(video_spans)
    scoring = [v for v in videos if not v.get('scoring_note')]
    if not scoring:
        raise ValueError('Không có video giải mã và chấm được.')
    names = list(scoring[0]['methods'])
    sources = sorted({v['dataset'] for v in scoring})
    overall = {name: aggregate(scoring, name) for name in names}
    by_dataset = {source: {name: aggregate([v for v in scoring if v['dataset']==source], name)
                           for name in names} for source in sources}
    misses = [dict(video=v['id'], dataset=v['dataset'], run=v['run'], method=name, **item)
              for v in scoring for name, result in v['methods'].items() for item in result['missed']]
    changes = []
    for v in scoring:
        for name, before in comparisons.items():
            a, b = v['methods'][before], v['methods'][name]
            first, second = bool(a['matches']), bool(b['matches'])
            fp_a, fp_b = (sum(x['classification']=='fp' for x in r['alerts']) for r in (a,b))
            delay_a, delay_b = (r['matches'][0]['delay_seconds'] if r['matches'] else None for r in (a,b))
            if first != second or fp_a != fp_b or delay_a != delay_b:
                link = min((x['frame'] for r in (a,b) for x in r['alerts'] if x['classification']=='fp'),
                           default=v.get('onset', 0))
                if first != second:
                    change = 'gained_detection' if second else 'lost_detection'
                elif fp_a != fp_b:
                    change = 'fewer_false_alerts' if fp_b < fp_a else 'more_false_alerts'
                else:
                    change = 'shorter_delay' if delay_b < delay_a else 'longer_delay'
                changes.append(dict(video=v['id'], dataset=v['dataset'], before=before, after=name,
                                    change=change,
                                    tp_before=first, tp_after=second, fp_before=fp_a, fp_after=fp_b,
                                    delay_before_s=delay_a, delay_after_s=delay_b,
                                    analysis=f'/analysis?run={v["run"]}&frame={link}'))
    for row in [*cases,*misses]:
        row['analysis'] = f'/analysis?run={row["run"]}&frame={row["frame"]}'
    flags = Counter(flag for case in cases for flag in case['flags'])
    fusion_diagnostics = Counter()
    for video in scoring:
        methods = video['methods']
        if video['label'] == 'negative' or methods['B1']['censored']:
            continue
        b1, b2, either = (bool(methods[name]['matches']) for name in ('B1', 'B2', 'Fusion OR'))
        fusion_diagnostics['both_branch_tp'] += b1 and b2
        fusion_diagnostics['only_b1_tp'] += b1 and not b2
        fusion_diagnostics['only_b2_tp'] += b2 and not b1
        fusion_diagnostics['neither_branch_tp'] += not b1 and not b2
        fusion_diagnostics['branch_tp_without_or_tp'] += (b1 or b2) and not either
    report = dict(scope='expanded development only; includes B0 training sources',
                  evaluation_protocol=policy['version'], policy=policy,
                  duplicate_review_sha256=sha256_file(review_path) if duplicates else None,
                  scorer_sha256=sha256_file(Path(__file__)),
                  evaluator_sha256=sha256_file(ROOT/'src/expanded_event_evaluator.py'),
                  total_videos=len(videos), positive_videos=sum(v['label']!='negative' for v in videos),
                  negative_videos=sum(v['label']=='negative' for v in videos),
                  scored_videos=len(scoring),
                  scored_negative_videos=sum(v['label']=='negative' for v in scoring),
                  historical_reference_videos=sum(v.get('scoring_note')=='historical_holdout_reference_only'
                                                  for v in videos),
                  duplicate_reference_videos=sum(bool(v.get('duplicate_of')) for v in videos),
                  labeled_events=next(iter(overall.values()))['evaluable_events'],
                  total_duration_seconds=sum(v['duration_seconds'] for v in videos),
                  methods=overall, by_dataset=by_dataset, videos=videos, failures=failures,
                  fusion_diagnostics=fusion_diagnostics,
                  false_alert_audit=dict(cases=[{k:c[k] for k in ('video','method','frame','flags')} for c in cases],
                                         flags=flags, without_scene_edge=spans),
                  false_alert_flags_by_method_dataset=[dict(method=m,dataset=d,flag=f,count=n)
                    for (m,d,f),n in Counter((c['method'],c['dataset'],f) for c in cases for f in c['flags']).items()],
                  missed_by_method_dataset_reason=[dict(method=m,dataset=d,reason=r,count=n)
                    for (m,d,r),n in Counter((c['method'],c['dataset'],c['reason']) for c in misses).items()])
    write_json(target/'false_alert_details.json', cases)
    csv_rows(target/'missed_events.csv', misses)
    csv_rows(target/'video_changes.csv', changes)
    csv_rows(target/'comparison.csv', [dict(dataset=dataset, method=name, comparison_to=comparisons.get(name),
                                            **{k:v for k,v in row.items() if k!='point_probes'})
                                     for dataset, methods in [('ALL', overall), *by_dataset.items()]
                                     for name,row in methods.items()])
    csv_rows(target/'false_alerts.csv', [{k:v for k,v in c.items() if k!='trigger'} for c in cases])
    write_json(target/'development_report.json', report)
    print(f'{len(videos)}/{len(manifest["videos"])} video, {len(cases)} báo sai theo phương pháp, {len(misses)} FN', flush=True)


if __name__ == '__main__':
    main()
