"""Replay 23 video từ cache, lưu nguyên nhân kích hoạt và so ba biến thể cố định."""
from collections import Counter
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_development_batch import METHODS, history_branch, read, score_video, summarize
from scripts.run_collision_mvp import write_json
from src.analysis_signals import PairReplay, motion_candidates
from src.data_preparation import sha256_file
from src.storage_paths import output_path

TRIAL_FILE = ROOT/'configs/development_signal_trials_v1.json'


def past_support(rows, seconds):
    last = float('-inf')
    active = []
    for row in rows:
        if row['B2']['active']:
            last = row['timestamp_s']
        active.append(row['B1']['kofn_on'] and row['timestamp_s']-last <= seconds+1e-8)
    return active


def spans(flags):
    start = None
    for index, on in enumerate([*flags, False]):
        if on and start is None:
            start = index
        elif not on and start is not None:
            yield start, index-1
            start = None


def diagnostic_spans(rows, report, quiet):
    events = report['events']
    for first, last in spans([r['B2']['active'] for r in rows]):
        starts = [e['frame_index'] for e in events if first <= e['frame_index'] <= last]
        if starts:
            continue
        episode_overlap = [e['id'] for e in events if e['frame_index'] < first and
                           first <= e['last_signal_frame']]
        if report['fusion'] == 'b1-only':
            reason = 'b2_not_used_in_fusion'
        elif episode_overlap:
            reason = 'inside_previous_scene_episode'
        elif report['fusion'] == 'and' and not any(r['B1']['active'] for r in rows[first:last+1]):
            reason = 'and_missing_b1'
        else:
            reason = 'no_scene_edge_check_grouping'
        yield dict(frame=first, last_frame=last, frames=last-first+1, timestamp_s=rows[first]['timestamp_s'],
                   last_timestamp_s=rows[last]['timestamp_s'], reason=reason,
                   earlier_events=episode_overlap, scene_quiet_frames=quiet)


def trigger_trace(rows, i, baseline_fsm, variant, support_index=None):
    row = rows[i]
    tracks = {track['track_id']: track for track in row['b2_details']['tracks']}
    high = motion_candidates(row, baseline_fsm['high'])
    states = variant['states']
    emitted = variant.get('emitted', [])
    active = {tuple(p['track_ids']) for p in variant['active_pairs']}
    pairs = [{**p, 'tracks': [tracks[ident] for ident in p['track_ids'] if ident in tracks],
              'fsm_state': states.get(str(tuple(sorted(p['track_ids']))), 'ineligible_or_absent'),
              'confirmed_active': tuple(p['track_ids']) in active}
             for p in high]
    return dict(frame=i, timestamp_s=row['timestamp_s'], B0=row['B0'], B1=row['B1'], B2=row['B2'],
                fsm_confirmed_pair_ids=[p['track_ids'] for p in emitted],
                candidate_count=len(row['b2_details']['candidates']), high_pairs=pairs,
                support_frame=support_index)


def explain(traces, at, uses_motion, uses_image):
    flags = []
    if uses_motion:
        motion = traces[-1]
        pairs = [p for p in motion['high_pairs'] if p['confirmed_active']]
        if any(t['track_age'] <= 4 for p in pairs for t in p['tracks']):
            flags.append('short_track_le_4')
        if any(p['signals']['overlap'] for p in pairs):
            flags.append('overlap_in_image')
        if any(p['signals']['speed_change'] or p['signals']['direction_change'] for p in pairs):
            flags.append('motion_change')
        if any(p['signals']['approaching'] for p in pairs):
            flags.append('approaching')
        if not pairs:
            flags.append('no_current_confirmed_pair')
    if uses_image and not at['B0']['active']:
        flags.append('b1_held_without_current_b0')
    elif uses_image:
        flags.append('b0_above_threshold')
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    reference = output_path(ROOT, 'shared_evaluation', 'v005_development_batch')/'development_report.json'
    baseline = read(reference)
    trials = read(TRIAL_FILE)
    target = output_path(ROOT, 'shared_evaluation', args.version)
    if not args.version.endswith('_development_batch'):
        parser.error('Version cần đuôi _development_batch để dashboard nhận báo cáo.')
    target.mkdir(parents=True, exist_ok=False)
    write_json(target/'artifact_identity.json', {'name': 'Phân tích báo sai và đối chứng tín hiệu'})
    specs = ('id', 'dataset', 'path', 'sha256', 'count', 'label', 'label_source',
             'role', 'verified_fps', 'event_id', 'onset', 'end')
    cases, no_scene_edge, completed = [], [], {}
    for video in baseline['videos']:
        run = output_path(ROOT, 'system_evidence', video['run'])
        signals = run/'signals.jsonl'
        if sha256_file(signals) != video['signal_sha256']:
            raise ValueError(f'Cache đổi SHA: {video["id"]}')
        with signals.open(encoding='utf8') as stream:
            rows = [json.loads(line) for line in stream]
        report = read(run/'events.json')
        config = trials['B2 coherent']
        coherent_trace = []
        coherent, _ = history_branch(rows, report['b2_fsm'], config['history_seconds'],
                                     config['conditions'], coherent_trace)
        extra = {'B1 EMA': [r['B1']['ema_on'] for r in rows], 'B2 coherent': coherent,
                 'Fusion B1+recent B2': past_support(rows, trials['Fusion B1+recent B2']['past_seconds'])}
        result = score_video({k: video[k] for k in specs if k in video}, run, report, extra)
        for method in METHODS:
            if result['methods'][method]['metrics'] != video['methods'][method]['metrics']:
                raise ValueError(f'Đối chứng lệch v005 ở {video["id"]}: {method}')
        completed[video['id']] = result
        if video['label'] != 'negative':
            continue
        engine = PairReplay(report['b2_fsm'])
        replay, old_history, last_supported = [], [], []
        prev = None
        for row in rows:
            emitted, states = engine.step(row)
            high = motion_candidates(row, engine.high)
            expected = {tuple(p['track_ids']) for p in high
                        if states.get(str(tuple(sorted(p['track_ids'])))) == 'cooldown'}
            if expected != {tuple(p['track_ids']) for p in row['B2']['active_pairs']}:
                raise ValueError(f'Tái hiện B2 lệch cache: {video["id"]} frame {row["frame_index"]}')
            replay.append(dict(emitted=emitted, states=states, active_pairs=row['B2']['active_pairs']))
            if expected:
                prev = row['frame_index']
            last_supported.append(prev)
        history_branch(rows, report['b2_fsm'], baseline['policy']['event_policy']['history_trial_seconds'], trace=old_history)
        for name, scored in result['methods'].items():
            state_rows = coherent_trace if name == 'B2 coherent' else old_history if name.endswith(' history') else replay
            episodes = {e['frame_index']: e for e in scored['scene_episodes']}
            for alert in scored['alerts']:
                if alert['classification'] != 'fp':
                    continue
                i = alert['frame']
                support = last_supported[i] if name == 'Fusion B1+recent B2' else i
                trace = trigger_trace(rows, i, report['b2_fsm'], state_rows[i], support)
                window = [trigger_trace(rows, j, report['b2_fsm'], state_rows[j])
                          for j in range(max(0, i-2), i+1)]
                if support is not None and support != i:
                    window.append(trigger_trace(rows, support, report['b2_fsm'], state_rows[support]))
                uses_motion = name.startswith('B2') or (name.startswith('Fusion') and
                    bool(state_rows[support]['active_pairs']) if support is not None else False)
                uses_image = name.startswith(('B0', 'B1')) or (name.startswith('Fusion') and rows[i]['B1']['kofn_on'])
                cases.append(dict(video=video['id'], dataset=video['dataset'], run=video['run'],
                                  method=name, frame=i, timestamp_s=alert['timestamp_s'],
                                  flags=explain(window, trace, uses_motion, uses_image),
                                  scene_fsm=dict(state='new_scene_episode', quiet_frames=report['scene_rearm_quiet_frames'],
                                                 evidence=episodes[i]),
                                  uses_image=uses_image, uses_motion=uses_motion, trigger=trace, context=window))
        no_scene_edge.extend(dict(video=video['id'], run=video['run'], **row)
                             for row in diagnostic_spans(rows, report, report['scene_rearm_quiet_frames']))
    names = (*METHODS, 'B1 EMA', 'B2 coherent', 'Fusion B1+recent B2')
    result = summarize(completed, {}, {**baseline['policy'], 'trials': trials,
                       'baseline_sha256': sha256_file(reference), 'audit_sha256': sha256_file(Path(__file__))}, names)
    counts = Counter(flag for case in cases for flag in case['flags'])
    result['false_alert_audit'] = dict(cases=[{k: c[k] for k in
        ('video', 'dataset', 'run', 'method', 'frame', 'timestamp_s', 'flags')} for c in cases],
        flags=dict(counts), without_scene_edge=no_scene_edge)
    write_json(target/'development_report.json', result)
    write_json(target/'false_alert_details.json', cases)
    with (target/'comparison.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        fields = ['method','tp','false_alerts','fn','recall','precision','f1',
                  'false_alerts_per_hour','mean_delay_frames','duplicates','censored']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(dict(method=name, **score) for name, score in result['methods'].items())
    print(f"{len(completed)} video · {len(cases)} báo sai theo phương pháp · {len(no_scene_edge)} đoạn B2 thiếu mốc mới")


if __name__ == '__main__':
    main()
