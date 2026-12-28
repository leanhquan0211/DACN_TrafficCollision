"""Đối chứng Precision-first trên đúng 112 clip development đã chấm ở v009."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.evaluate_development_batch import history_branch, read
from scripts.run_collision_mvp import write_json
from scripts.score_expanded_development import csv_rows, scene_edges
from src.data_preparation import sha256_file
from src.expanded_event_evaluator import aggregate, score_episode_window
from src.precision_replay import image_trial, replay_motion, spatial_trial
from src.storage_paths import artifact_path, output_path

CONFIG = ROOT/'configs/development_precision_v1.json'
SPATIAL = ('Fusion spatial additive', 'Fusion spatial confirmation')


def load_video(video):
    folder = output_path(ROOT, 'system_evidence', video['run'])
    signal = folder/'signals.jsonl'
    info = read(folder/'events.json')
    if sha256_file(signal)!=video['signal_sha256'] or info['source_sha256']!=video['sha256']:
        raise ValueError(f"Cache sai SHA: {video['id']}")
    with signal.open(encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows)!=video['count'] or any(row['frame_index']!=i for i,row in enumerate(rows)):
        raise ValueError(f"Cache sai frame index: {video['id']}")
    return info, rows, [r['timestamp_s'] for r in rows]


def score_variant(video, name, rows, pts, flags, edges, protocol, source_trace=None, source_rows=None, spatial=None):
    result = score_episode_window(video, pts, flags, edges, protocol)
    video['methods'][name] = result
    for item in [*result['alerts'], *result['missed']]:
        i = item['frame']
        if spatial is not None:
            item['association'] = spatial[i]
        if item in result['missed']:
            last = video.get('end') if video['label']=='interval' else None
            end = pts[last] if last is not None else pts[i]+protocol['impact_detection_post_s']
            active = any(on for t,on in zip(pts, flags, strict=True) if pts[i]<=t<=end+1e-8)
            item['reason'] = ('scene_fsm_already_open' if active else
                              'spatial_no_confirmation' if spatial and spatial[i]['status']=='unconfirmed_local_tracks' else
                              'motion_gate_below_confirmation' if name.startswith('B2') else 'image_score_filtered')
        if item.get('classification') != 'fp':
            continue
        if source_trace is None:
            item['flags'] = ['b0_above_threshold' if rows[i]['B0']['active'] else 'b1_held_without_current_b0']
            item['image_confidence'] = rows[i]['B0']['max_confidence']
        else:
            active_ids = {tuple(p['track_ids']) for p in source_trace[i]['active_pairs']}
            tracks = {t['track_id']:t for t in source_rows[i]['b2_details']['tracks']}
            pairs = [dict(**p, tracks=[tracks[k] for k in p['track_ids']])
                     for p in source_rows[i]['b2_details']['candidates'] if tuple(p['track_ids']) in active_ids]
            flags_here = {key for p in pairs for key,on in p['signals'].items() if on}
            if any(t['track_age']<=4 for p in pairs for t in p['tracks']):
                flags_here.add('short_track_le_4')
            if any(set(p['track_ids']).intersection(r['b2_details']['missing_track_ids'])
                   for p in pairs for r in rows[max(0,i-4):i+1]):
                flags_here.add('observation_gap_near_trigger')
            item['flags'] = sorted(flags_here)
            item['pairs'] = pairs
            item['pair_states'] = source_trace[i]['states']


def select(overall, by_source, names, reference, extra_reference=None):
    """Khóa sàn recall, FAR tổng và từng nguồn trước khi xếp hạng precision."""
    guards = [reference] + ([extra_reference] if extra_reference else [])
    eligible = []
    for name in names:
        row = overall[name]
        if any(row['tp']<overall[ref]['tp'] or row['false_alerts']>overall[ref]['false_alerts']
               or any(source[name]['false_alerts']>source[ref]['false_alerts']
                      for source in by_source.values()) for ref in guards):
            continue
        if row['precision'] is not None:
            eligible.append(name)
    return max(eligible,key=lambda n:(overall[n]['precision'],-overall[n]['false_alerts'],
                                     overall[n]['recall'],-overall[n]['mean_delay_seconds']), default=None)


def summaries(videos):
    methods = videos[0]['methods']
    groups = {d:[v for v in videos if v['dataset']==d] for d in sorted({v['dataset'] for v in videos})}
    return ({n:aggregate(videos,n) for n in methods},
            {d:{n:aggregate(group,n) for n in methods} for d,group in groups.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    target = output_path(ROOT, 'shared_evaluation', args.version)
    config = read(CONFIG)
    source = output_path(ROOT, 'shared_evaluation', config['base'])
    report_path = source/'development_report.json'
    original = read(report_path)
    protocol = original['policy']
    evaluator = ROOT/'src/expanded_event_evaluator.py'
    if (original['failures'] or original['scored_videos']!=112 or original['labeled_events']!=78
            or protocol['version']!=config['protocol'] or sha256_file(evaluator)!=original['evaluator_sha256']):
        raise ValueError('Batch nguồn hoặc evaluator khác hồ sơ đã khóa.')
    videos = [v for v in original['videos'] if not v.get('scoring_note')]
    target.mkdir(parents=True, exist_ok=False)
    write_json(target/'artifact_identity.json', dict(name='Đối chứng Precision-first', kind='shared_evaluation'))
    write_json(target/'batch_manifest.json', dict(base=config['base'], base_report_sha256=sha256_file(report_path),
        config=config, config_sha256=sha256_file(CONFIG), evaluator_sha256=sha256_file(evaluator),
        code={p:sha256_file(ROOT/p) for p in ('src/precision_replay.py','src/motion_features.py',
                                             'scripts/evaluate_precision.py')},
        sources=[dict(id=v['id'],run=v['run'],signal_sha256=v['signal_sha256']) for v in videos]))
    for index, video in enumerate(videos,1):
        if index%20==0:
            print(f'B1/B2: {index}/{len(videos)}',flush=True)
        info, rows, pts = load_video(video)
        quiet = info['scene_rearm_quiet_frames']
        for name, settings in config['image'].items():
            flags, edges = image_trial(rows,settings,quiet,info['b1_policy'],info['b0_policy']['prediction_confidence'])
            score_variant(video,name,rows,pts,flags,edges,protocol)
        for name, (flags,trace,cached) in replay_motion(rows,info,config['motion']).items():
            score_variant(video,name,rows,pts,flags,scene_edges(rows,flags,quiet),protocol,trace,cached)
    overall, by_source = summaries(videos)
    if any(overall[n]!=m for n,m in original['methods'].items()):
        raise ValueError('Đối chứng mới không tái lập điểm gốc.')
    b1 = select(overall,by_source,['B1','B1 EMA',*(n for n in config['image'] if n.startswith('B1'))],'B1')
    motion_names = ['B2','B2 history','B2 coherent',*config['motion']['variants']]
    b2 = select(overall,by_source,motion_names,'B2')
    b2_qualified = (b2!='B2' and overall[b2]['precision']>overall['B2']['precision']
                    and overall[b2]['false_alerts']<=overall['B2']['false_alerts'])
    print(f'Independent choices: {b1}; {b2}; B2 qualifies on development: {b2_qualified}',flush=True)
    import cv2
    for index, video in enumerate(videos,1):
        if index%20==0:
            print(f'Fusion: {index}/{len(videos)}',flush=True)
        info, rows, pts = load_video(video)
        quiet = info['scene_rearm_quiet_frames']
        threshold = info['b0_policy']['prediction_confidence']
        if b1 in config['image']:
            primary, primary_edges = image_trial(rows,config['image'][b1],quiet,info['b1_policy'],threshold)
        else:
            key = 'ema_on' if b1=='B1 EMA' else 'kofn_on'
            primary = [r['B1'][key] for r in rows]
            primary_edges = scene_edges(rows,primary,quiet)
        if b2 in config['motion']['variants']:
            _,trace,motion_rows = replay_motion(rows,info,config['motion'])[b2]
        else:
            trace, motion_rows = [], rows
            history_branch(rows,info['b2_fsm'],config['motion']['history_s'] if b2!='B2' else 0,
                           ('overlap','approaching') if b2=='B2 coherent' else (),trace)
        cap = cv2.VideoCapture(str(artifact_path(ROOT,video['path'])))
        try:
            size = tuple(int(cap.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()
        if min(size)<=0:
            raise ValueError(f"Không đọc được kích thước nguồn: {video['id']}")
        recipes, evidence = spatial_trial(rows,primary,trace,motion_rows,size,threshold,
                                          config['spatial']['support_s'],quiet,primary_edges)
        for name,(flags,edges) in zip(SPATIAL,recipes,strict=True):
            score_variant(video,name,rows,pts,flags,edges,protocol,trace,motion_rows,evidence)
        video['spatial_frames'] = {str(i):evidence[i] for i in {event['frame'] for name in SPATIAL
            for field in ('alerts','missed') for event in video['methods'][name][field]}}
    overall, by_source = summaries(videos)
    fusion = select(overall,by_source,SPATIAL,b1,'Fusion AND history') if b2_qualified else None
    if fusion and overall[fusion]['precision']<=max(overall[b1]['precision'],overall['Fusion AND history']['precision']):
        fusion = None
    comparators = {**{n:'B0' if n.startswith('B0') else 'B1' for n in config['image']},
                   **{n:'B2' for n in config['motion']['variants']}, **dict.fromkeys(SPATIAL,b1)}
    case_rows, changes, false = [], [], []
    for video in videos:
        context = dict(video=video['id'],dataset=video['dataset'],run=video['run'])
        for method,result in video['methods'].items():
            for items, category in ((result['alerts'],None),(result['missed'],'fn')):
                for item in items:
                    classification = category or item['classification']
                    if classification not in ('tp','fp','fn','early','preexisting'):
                        continue
                    url = f'/analysis?run={video["run"]}&frame={item["frame"]}&evaluation={args.version}'
                    event = dict(**context,method=method,classification=classification,frame=item['frame'],
                                 timestamp_s=item.get('timestamp_s'),reason=item.get('reason'),analysis=url)
                    case_rows.append(event)
                    if classification=='fp' and method in comparators:
                        false.append(dict(**event,flags=item.get('flags',[]),detail=item))
            if method not in comparators:
                continue
            base = video['methods'][comparators[method]]
            hits = [bool(r['matches']) for r in (base,result)]
            fps = [sum(a['classification']=='fp' for a in r['alerts']) for r in (base,result)]
            if hits[0]!=hits[1] or fps[0]!=fps[1]:
                ref, event_type, value = (result,'tp',True) if hits[1] else (base,'tp',True) if hits[0] else (
                    (result if fps[1]>fps[0] else base),'fp',True)
                del value
                frame = next(x['frame'] for x in ref['alerts'] if x['classification']==event_type)
                changes.append(dict(**context,before=comparators[method],method=method,tp_before=hits[0],
                                    tp_after=hits[1],fp_before=fps[0],fp_after=fps[1],frame=frame,
                                    analysis=f'/analysis?run={video["run"]}&frame={frame}&evaluation={args.version}'))
    b0_lost = [v['id'] for v in videos if v['methods']['B0']['matches'] and not v['methods']['B1']['matches']]
    decision = dict(b1=b1,b2=b2,b2_qualifies_on_development=b2_qualified,spatial=fusion,
                    proposed=fusion or b1, b0_tp_filtered_by_baseline_b1=b0_lost)
    original_false = [case for case in read(source/'false_alert_details.json') if case['method'] in overall]
    false.extend(original_false)
    cases = [{k:r[k] for k in ('video','method','frame','flags')} for r in false]
    report = dict(original, total_videos=len(videos), positive_videos=78, negative_videos=34,
                  historical_reference_videos=0, duplicate_reference_videos=0,
                  total_duration_seconds=overall['B1']['duration_seconds'],
                  methods=overall, by_dataset=by_source, videos=videos, precision_first=decision,
                  false_alert_audit=dict(cases=cases, flags=Counter(f for r in cases for f in r['flags']),
                    without_scene_edge=[r for r in original['false_alert_audit']['without_scene_edge']
                                        if r['video'] in {v['id'] for v in videos}]))
    csv_rows(target/'comparison.csv',[dict(dataset=d,method=n,before=comparators.get(n),**{
        k:v for k,v in metrics.items() if k!='point_probes'})
        for d,group in [('ALL',overall),*by_source.items()] for n,metrics in group.items()])
    csv_rows(target/'event_cases.csv',case_rows)
    csv_rows(target/'video_changes.csv',changes)
    write_json(target/'false_alert_details.json',false)
    write_json(target/'development_report.json',report)
    print(json.dumps(decision,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
