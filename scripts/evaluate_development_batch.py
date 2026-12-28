"""Chấm B0/B1/B2/Fusion trên các video development có hồ sơ nguồn hiện hành."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_collision_mvp import SceneAlerts, write_json
from src.dashboard_analysis import REVIEWS, VERSION
from src.data_preparation import sha256_file
from src.event_evaluator import evaluate
from src.alert_fsm import AlertFSM
from src.storage_paths import artifact_path, output_path, storage_root

METHODS = ('B0', 'B1', 'B2', 'Fusion OR', 'Fusion AND', 'B2 history', 'Fusion OR history', 'Fusion AND history')
POLICY_FILE = ROOT/'configs/development_event_protocol_v2.json'
POLICY = json.loads(POLICY_FILE.read_text(encoding='utf-8'))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def profile():
    cfg = ROOT/'configs'
    return dict(
        b0_policy=read(cfg/'b0_s960_v1_operating_point_v1.json'),
        b1_policy=read(cfg/'b1_causal_diagnostics_v1.json')['temporal_policy'],
        b2_config=read(cfg/'b2_motion_v2.json'),
        b2_fsm=read(cfg/'alert_fsm_v2.json'),
    )


def inputs():
    """Tái dùng ba DETRAC đã rà toàn clip, một khoảng CADP và một mốc ACCIDENT."""
    temporal = read(ROOT/'configs/b1_causal_diagnostics_v1.json')['sequences']
    sources = [dict(id=r['sequence'], dataset='UA-DETRAC', path=r['path'], sha256=r['sha256'],
                    count=r['frames'], label='negative', label_source=r['label_origin'],
                    role=r['role'], verified_fps=r['display_fps'])
               for r in temporal if r.get('source_fps_verified') and r['label'] == 'negative'
               and r['role'] == 'training_source_operational_diagnostic']
    sources.extend(dict(id=r['sequence'], dataset='TAD', path=r['path'], sha256=r['sha256'],
                        count=r['frames'], label='negative', label_source=r['label_origin'],
                        role=r['role'])
                   for r in temporal if r.get('kind') == 'video' and r['label'] == 'negative'
                   and '/train/normal/' in r['path'] and r['label_origin'] == 'author_normal_folder_clip_label')
    config = read(ROOT/'configs/b1_causal_diagnostics_v1.json')
    normal_manifest = artifact_path(ROOT, config['normal_manifest'])
    known = {r['sha256'] for r in sources}
    if normal_manifest.is_file():
        expected = next(r['sha256'] for r in config['evidence_files']
                        if r['path'] == config['normal_manifest'])
        if sha256_file(normal_manifest) != expected:
            raise ValueError('Manifest TAD đã chuẩn bị khác SHA đã lưu trong cấu hình B1.')
        for r in read(normal_manifest)['clips']:
            if (r['video_sha256'] in known or r['label_origin'] != 'author_normal_folder_clip_label'
                    or not r['source_member'].startswith('TAD-benchmark/train/normal/')):
                continue
            sources.append(dict(id=r['sequence'], dataset='TAD', path=r['source_video'], sha256=r['video_sha256'],
                                count=r['decoded_frames'], label='negative', label_source=r['label_origin'],
                                role='author_train_normal_development', manifest_sha256=expected))
            known.add(r['video_sha256'])
    cadp = next(r for r in temporal if r['sequence'] == 'CADP_001407')
    interval = cadp['intervals'][0]
    cadp_sha = next(sha for sha, row in REVIEWS.items() if row['label'].startswith('CADP'))
    sources.append(dict(id=cadp['sequence'], dataset='CADP', path='data_samples/cadp/cadp_001407_clean_display20fps.mp4',
                        sha256=cadp_sha, count=cadp['frames'], label='interval',
                        label_source=cadp['label_origin'], role=cadp['role'],
                        event_id=interval['event_id'], onset=interval['start_frame'], end=interval['end_frame_inclusive']))
    point = next(r for r in read(ROOT/'data/registries/temporal_development_v1.json')['videos']
                 if r.get('event_id') and r['role'] == 'development_consumed')
    sources.append(dict(id=point['video_id'], dataset=point['source_dataset'], path=point['source_video'],
                        sha256=point['video_sha256'], count=point['decoded_frames'], label='point',
                        label_source=point['label_origin'], role=point['role'],
                        event_id=point['event_id'], onset=point['onset_frame'], end=None))
    return sources


def cache(base, spec, expected):
    """Kiểm provenance trước khi tái dùng, kể cả khi tên video giống nhau."""
    for folder in sorted(base.glob('v*_collision_mvp')):
        if not VERSION.fullmatch(folder.name) or not (folder/'events.json').is_file():
            continue
        report = read(folder/'events.json')
        if (report.get('source_sha256') == spec['sha256'] and report.get('frames') == spec['count']
                and all(report.get(k) == v for k, v in expected.items())
                and (folder/'signals.jsonl').is_file() and read(folder/'status.json')['stage'] == 'completed'):
            return folder, report
    return None


def history_branch(rows, config, minimum_seconds, required_signals=(), trace=None):
    """Gate causal trước FSM, giữ điểm luật và xác nhận theo cặp của baseline."""
    fsm = AlertFSM({**config, 'pre_frames': 0, 'post_frames': 0})
    filtered = []
    blocked = 0
    for i, row in enumerate(rows):
        tracks = {item['track_id']: item['track_age'] for item in row['b2_details']['tracks']}
        restarted = {ident for ident, age in tracks.items() if age == 1}
        if restarted:
            for pair in tuple(fsm.states):
                if restarted.intersection(pair):
                    fsm.states.pop(pair)
        mature = {ident for ident, age in tracks.items() if 1 <= age <= i + 1 and
                  row['timestamp_s'] - rows[i-age+1]['timestamp_s'] + 1e-8 >= minimum_seconds}
        pairs = row['b2_details']['candidates']
        valid = [dict(track_ids=p['track_ids'], score=p['rule_score']) for p in pairs
                 if all(ident in mature for ident in p['track_ids']) and
                 all(p['signals'][key] for key in required_signals)]
        replay = fsm.step('video', i, valid)
        states = replay['states']
        active = [p for p in valid if p['score'] >= config['high'] and
                  states.get(str(tuple(sorted(p['track_ids'])))) == 'cooldown']
        filtered.append(bool(active))
        if trace is not None:
            trace.append(dict(active_pairs=active, states=states, emitted=replay['emitted']))
        blocked += sum(p['rule_score'] >= config['high'] and not all(ident in mature for ident in p['track_ids'])
                       for p in pairs)
    return filtered, blocked


def signal_groups(rows, name, quiet, history):
    use_history = name.endswith(' history')
    name = name.removesuffix(' history')
    merger = SceneAlerts('and' if name == 'Fusion AND' else 'or', quiet)
    for i, row in enumerate(rows):
        a, b = row['B1']['kofn_on'], history[i] if use_history else row['B2']['active']
        if name in ('B0', 'B1', 'B2'):
            a, b = {'B0': row['B0']['active'], 'B1': a, 'B2': b}[name], False
        merger.step(dict(frame_index=row['frame_index'], timestamp_s=row['timestamp_s'],
                         B1=dict(active=a), B2=dict(active=b)))
    return merger.events


def score_video(spec, folder, report, extra_signals=None):
    signal_file = folder/'signals.jsonl'
    with signal_file.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    if (len(rows) != spec['count'] or any(r['frame_index'] != i for i, r in enumerate(rows))
            or rows[0]['timestamp_s'] != 0 or
            any(b['timestamp_s'] <= a['timestamp_s'] for a, b in zip(rows, rows[1:]))):
        raise ValueError('Cache không đầy đủ hoặc không khớp trục frame/PTS.')
    fps = report['presentation_fps']
    verified_fps = spec.get('verified_fps')
    if verified_fps and abs(verified_fps-fps) > .001:
        raise ValueError('FPS video không khớp hồ sơ nguồn âm.')
    seconds = len(rows)/verified_fps if verified_fps else rows[-1]['timestamp_s']+1/fps
    vid = spec['id']
    video = dict(video_id=vid, camera_id=None, source_fps=verified_fps,
                 source_timing_verified=bool(verified_fps), duration_verified=bool(verified_fps),
                 duration_seconds=seconds, fully_labeled_negative=spec['label']=='negative',
                 first_frame=0, last_frame=len(rows)-1)
    label = spec['label']
    events = [] if label == 'negative' else [
        dict(video_id=vid, camera_id=None, event_id=spec['event_id'], onset_frame=spec['onset'],
             end_frame=spec['end'], status='verified', label_source=spec['label_source'])]
    provenance = sha256_file(signal_file)
    history, blocked = history_branch(rows, report['b2_fsm'], POLICY['history_trial_seconds'])
    results = {}
    extra = extra_signals or {}
    for name in (*METHODS, *extra):
        if name in extra:
            merger = SceneAlerts('b1-only', report['scene_rearm_quiet_frames'])
            for row, active in zip(rows, extra[name], strict=True):
                merger.step(dict(frame_index=row['frame_index'], timestamp_s=row['timestamp_s'],
                                 B1=dict(active=active), B2=dict(active=False)))
            groups = merger.events
        else:
            groups = signal_groups(rows, name, report['scene_rearm_quiet_frames'], history)
        # Một đợt kéo dài qua những khoảng tắt ngắn mà FSM đã gộp.
        active = {frame for group in groups for frame in range(group['frame_index'], group['last_signal_frame']+1)}
        end = spec.get('end') if spec.get('end') is not None else spec.get('onset')
        samples = [
            dict(video_id=vid, camera_id=None, frame=i, timestamp_s=row['timestamp_s'],
                 score=int(i in active), provenance=provenance,
                 label='negative' if label == 'negative' else 'positive' if spec['onset'] <= i <= end else 'unknown')
            for i, row in enumerate(rows)
        ]
        scored = evaluate(dict(videos=[video], events=events, samples=samples), POLICY)
        scored['scene_episodes'] = [
            {key: group[key] for key in ('frame_index', 'last_signal_frame', 'timestamp_s', 'last_signal_timestamp_s')}
            for group in groups
        ]
        for alert in scored['alerts']:
            if alert['classification'] == 'fp' and label == 'interval':
                alert['classification_detail'] = 'duplicate'
            elif alert.get('early_for_events'):
                alert['classification_detail'] = 'early'
                alert['early_lead_frames'] = spec['onset'] - alert['frame']
        for item in scored['missed'] + scored['censored']:
            item.update(frame=spec['onset'], timestamp_s=rows[spec['onset']]['timestamp_s'])
        if label == 'point':
            scored['metrics'].update(recall=None, precision=None, f1=None)
        results[name] = scored
    return dict(**spec, run=folder.name, duration_seconds=seconds, presentation_fps=fps,
                ultralytics_version=report['ultralytics_version'], history_blocked_pair_frames=blocked,
                b1_hold_without_current_bbox_frames=sum(row['B1']['kofn_on'] and
                    not row['B1']['boxes_at_frame'] for row in rows),
                duration_basis='verified source/cfr' if verified_fps else 'MP4 presentation estimate',
                signal_sha256=provenance, methods=results)


def summarize(completed, failures, policy, names=METHODS):
    videos = list(completed.values())
    negative = [v for v in videos if v['label']=='negative']
    interval = [v for v in videos if v['label']=='interval']
    hours = sum(v['duration_seconds'] for v in negative if v.get('verified_fps'))/3600
    methods = {}
    for name in names:
        m = [v['methods'][name]['metrics'] for v in interval]
        tp, fn, censored = (sum(x[k] for x in m) for k in ('tp', 'fn', 'censored_events'))
        delay = [r['delay_frames'] for v in interval for r in v['methods'][name]['matches']]
        duplicate = sum(a.get('classification_detail') == 'duplicate'
                        for v in interval for a in v['methods'][name]['alerts'])
        all_fp = sum(v['methods'][name]['metrics']['fp'] for v in negative)
        timed_fp = sum(v['methods'][name]['metrics']['fp'] for v in negative if v.get('verified_fps'))
        precision = tp/(tp+all_fp+duplicate) if tp+fn and tp+all_fp+duplicate else None
        methods[name] = dict(tp=tp, fn=fn, censored=censored, recall=tp/(tp+fn) if tp+fn else None,
                             precision=precision, f1=2*tp/(2*tp+all_fp+duplicate+fn)
                             if tp+fn else None,
                             false_alerts=all_fp, timed_false_alerts=timed_fp,
                             false_alerts_per_hour=timed_fp/hours if hours else None,
                             labeled_negative_seconds=hours*3600, duplicates=duplicate,
                             mean_delay_frames=sum(delay)/len(delay) if delay else None,
                             early_lead_frames=[a['early_lead_frames'] for v in videos
                                               for a in v['methods'][name]['alerts'] if 'early_lead_frames' in a],
                             point_probes=[dict(video=v['id'], metrics=v['methods'][name]['metrics'])
                                           for v in videos if v['label']=='point'])
    by_dataset = {dataset: {name: sum(v['methods'][name]['metrics']['fp'] for v in videos
                    if v['dataset']==dataset and v['label']=='negative') for name in names}
                  for dataset in sorted({v['dataset'] for v in videos})}
    return dict(scope='development diagnostic only', policy=policy, methods=methods, by_dataset_false_alerts=by_dataset,
                videos=videos, failures=failures,
                total_videos=len(videos), positive_videos=len(videos)-len(negative), negative_videos=len(negative),
                labeled_events=len(videos)-len(negative), total_duration_seconds=sum(v['duration_seconds'] for v in videos))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    target = output_path(ROOT, 'shared_evaluation', args.version)
    base = storage_root(ROOT, 'system_evidence')
    sources, expected = inputs(), profile()
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True)
    policy = dict(event_policy=POLICY, inference=expected, git_commit=git.stdout.strip(),
                  runner_sha256=sha256_file(Path(__file__)), evaluator_sha256=sha256_file(ROOT/'src/event_evaluator.py'),
                  temporal_filter='3-of-5 on all videos', merge='MVP scene FSM, quiet round(container FPS)',
                  recall='verified interval only; point probes separately; censored excluded',
                  far='fully reviewed negative, verified source duration only')
    manifest = dict(sources=sources, policy=policy, vehicle_sha256=sha256_file(ROOT/expected['b2_config']['model']))
    if args.resume:
        if read(target/'batch_manifest.json') != manifest:
            raise ValueError('Manifest hoặc cấu hình đã đổi. Cấp version mới.')
        checkpoint = read(target/'batch_status.json')
    else:
        target.mkdir(parents=True, exist_ok=False)
        write_json(target/'batch_manifest.json', manifest)
        write_json(target/'artifact_identity.json', dict(name='Đánh giá development B0/B1/B2/Fusion'))
        checkpoint = dict(completed={}, errors={})
        write_json(target/'batch_status.json', checkpoint)
    for index, spec in enumerate(sources, 1):
        ident = spec['id']
        print(f'[{index}/{len(sources)}] {ident}', flush=True)
        try:
            source = ROOT/spec['path']
            if sha256_file(source) != spec['sha256']:
                raise ValueError('SHA video khác hồ sơ nguồn.')
            criteria = {**expected, 'b2_checkpoint_sha256':manifest['vehicle_sha256'],
                        'b0_checkpoint_sha256':expected['b0_policy']['checkpoint_sha256']}
            found = cache(base, spec, criteria)
            previous = checkpoint['completed'].get(ident)
            if (previous and found and found[0].name == previous['run'] and
                    sha256_file(found[0]/'signals.jsonl') == previous['signal_sha256']):
                print('  Dùng checkpoint đã kiểm lại SHA.', flush=True)
                continue
            checkpoint['completed'].pop(ident, None)
            if found is None:
                used = [int(path.name[1:4]) for path in base.glob('v[0-9][0-9][0-9]_*')]
                version = f'v{max(used, default=0)+1:03d}_collision_mvp'
                subprocess.run([sys.executable, '-X', 'utf8', '-B', str(ROOT/'scripts/run_collision_mvp.py'),
                                str(source), '--version', version, '--device', args.device], cwd=ROOT, check=True)
                found = cache(base, spec, criteria)
            if found is None:
                raise ValueError('Kết quả inference thiếu provenance tương ứng.')
            checkpoint['completed'][ident] = score_video(spec, *found)
            checkpoint['errors'].pop(ident, None)
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            checkpoint['completed'].pop(ident, None)
            checkpoint['errors'][ident] = str(exc)
            print(f'  Bỏ qua: {exc}', flush=True)
        write_json(target/'batch_status.json', checkpoint)
    report = summarize(checkpoint['completed'], checkpoint['errors'], policy)
    write_json(target/'development_report.json', report)
    with (target/'comparison.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        fields = ['method'] + [k for k in next(iter(report['methods'].values())) if k != 'point_probes']
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(dict(method=name, **metrics) for name, metrics in report['methods'].items())
    print(f"{report['total_videos']}/{len(sources)} video · {target}", flush=True)
    return 0 if report['total_videos'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
