"""Replay hai phép chống lặp từ cache v011; không gọi model hay cohort cách ly."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_development_batch import read
from scripts.evaluate_precision import load_video, summaries
from scripts.evaluate_region_events import inspect_geometry
from scripts.run_collision_mvp import write_json
from scripts.score_expanded_development import csv_rows, scene_edges
from src.data_preparation import sha256_file
from src.expanded_event_evaluator import score_episode_window
from src.region_dedup import suppress_region_edges
from src.region_events import RegionEvents, iou
from src.storage_paths import artifact_path, output_path

SCENE = 'B1'
REGION = 'B1 region-aware'


def without_diagnostics(alerts):
    return [{k:v for k,v in alert.items() if k!='region_diagnostic'} for alert in alerts]


def assert_baseline(actual, expected):
    expected = dict(expected, alerts=without_diagnostics(expected['alerts']))
    expected['missed'] = [{k:item[k] for k in ('frame','timestamp_s','event_id')} for item in expected['missed']]
    if actual!=expected:
        raise ValueError('Replay B1 khác baseline v011.')


def dimensions(video):
    cap = cv2.VideoCapture(str(artifact_path(ROOT,video['path'])))
    try:
        size = [cap.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
    finally:
        cap.release()
    if min(size)<=0:
        raise ValueError(f'Không đọc được kích thước {video["id"]}')
    return size


def region_matched(result):
    return any(alert['classification']=='tp' and
               alert.get('region_diagnostic',{}).get('anchor_outcome')=='same_region_at_impact'
               for alert in result['alerts'])


def replay_video(video, frozen_track, config, region_config, policy):
    if frozen_track['signal_sha256']!=video['signal_sha256']:
        raise ValueError('Track và signal khác fingerprint.')
    info, rows, pts = load_video(video)
    if (info['b0_checkpoint_sha256']!=config['checkpoint_sha256']
            or info['b0_policy']['prediction_confidence']!=config['confidence']):
        raise ValueError('B0 khác cấu hình khóa.')
    quiet = info['scene_rearm_quiet_frames']
    scene_active = [r['B1']['kofn_on'] for r in rows]
    scene_edges_old = scene_edges(rows,scene_active,quiet)
    assert_baseline(score_episode_window(video,pts,scene_active,scene_edges_old,policy),video['methods'][SCENE])
    tracker = RegionEvents(region_config,quiet)
    active = [tracker.step(r['frame_index'],r['timestamp_s'],
                           [b for b in r['B0']['boxes'] if b['confidence']>config['confidence']]) for r in rows]
    edges = tracker.finish()
    assert_baseline(score_episode_window(video,pts,active,edges,policy),video['methods'][REGION])
    if [asdict(region) for region in tracker.regions]!=frozen_track['regions']:
        raise ValueError('Hồ sơ region không khớp v011.')
    size = dimensions(video)
    regions = {r.id:r for r in tracker.regions}
    for edge in edges:
        observation = next(o for o in regions[edge['region_id']].observations if o['frame']==edge['frame_index'])
        edge.update(box_norm=[v/size[j%2] for j,v in enumerate(observation['bbox_xyxy'])],
                    trigger_bbox=observation)
    tracks = [{x['track_id']:x['bbox_norm'] for x in row['b2_details']['tracks'] if x.get('observed')} for row in rows]
    results = {n:video['methods'][n] for n in (SCENE,REGION)}
    edge_log = []
    for name, options in config['variants'].items():
        selected, decisions = suppress_region_edges(edges,tracks,config,**options)
        result = score_episode_window(video,pts,active,selected,policy)
        for alert,edge in zip(result['alerts'],selected,strict=True):
            inspect_geometry(video,[alert],{alert['frame']:edge},tracker.regions,size,region_config)
        results[name] = result
        for old,decision in zip(results[REGION]['alerts'],decisions,strict=True):
            region = regions[decision['region_id']]
            cause = 'distinct_or_unresolved'
            if decision['action']=='suppress':
                cause = decision['reason']
                if cause=='same_spatial_region':
                    prior = regions[decision['reference_region']]
                    cause = ('same_area_simultaneous' if decision['reference_gap_seconds']==0 else
                             'spatial_reentry_after_region_end' if prior.last_active_frame<region.onset_frame else
                             'overlapping_region_lifetimes')
            edge_log.append(dict(video=video['id'],dataset=video['dataset'],run=video['run'],variant=name,
                                 original_label=old['classification'],cause_group=cause,
                                 region_bbox_history=region.observations, **decision))
    return dict(video,methods=results),edge_log


def review_gates(videos, aggregate, variants, edge_log):
    output = {}
    leave_one_out = []
    negatives = [x for x in videos if x['label']=='negative']
    duration = aggregate[REGION]['labeled_negative_seconds']
    for name in variants:
        changes, lost, lost_region = [],[],[]
        wrongly_merged_labeled = []
        for v in videos:
            base, after = (v['methods'][n] for n in (REGION,name))
            if v['label']=='negative':
                counts = [len(r['alerts']) for r in (base,after)]
                changes.append((v,*counts))
            if base['matches'] and not after['matches']:
                lost.append(v['id'])
            if region_matched(base) and not region_matched(after):
                lost_region.append(v['id'])
        for v,before,after in changes:
            denominator = duration-v['duration_seconds']
            baseline_hour = (aggregate[REGION]['false_alerts']-before)*3600/denominator
            after_hour = (aggregate[name]['false_alerts']-after)*3600/denominator
            leave_one_out.append(dict(variant=name,omitted_video=v['id'],removed_region_fp=before,
                                      omitted_after_fp=after,baseline_fp_hour=baseline_hour,after_fp_hour=after_hour,
                                      improved=after_hour<baseline_hour))
        decisions = [d for d in edge_log if d['variant']==name and d['action']=='suppress']
        per_video = Counter(d['video'] for d in decisions if d['original_label']=='fp')
        # Current cohort has one annotated event per positive clip. Test multi-region preservation with fixtures.
        gate = dict(improves_at_least_two_negative_clips=sum(after<before for _,before,after in changes)>=2,
                    improves_every_leave_one_out=all(r['improved'] for r in leave_one_out if r['variant']==name),
                    reduces_fp_per_hour=aggregate[name]['false_alerts_per_hour']<aggregate[REGION]['false_alerts_per_hour'],
                    no_lost_region_tp=not lost_region,no_lost_temporal_tp=not lost,
                    suppresses_repeated_edges=bool(decisions))
        output[name] = dict(acceptance=gate,pass_numeric_gates=all(gate.values()),lost_temporal_tp=lost,
                            lost_matched_region_tp=lost_region,suppressed=len(decisions),
                            positive_window_duplicates_removed=sum(d['original_label']=='duplicate' for d in decisions),
                            by_original_label=Counter(d['original_label'] for d in decisions),
                            by_reason=Counter(d['reason'] for d in decisions),negative_clips_improved=dict(per_video),
                            multiple_gt_regions_within_clip='fixture_only')
    return output,leave_one_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True)
    args = parser.parse_args()
    config_path = ROOT/'configs/development_region_dedup_v1.json'
    config = read(config_path)
    source = output_path(ROOT,'shared_evaluation',config['source'])
    inputs = {'development_report':source/'development_report.json',
              'region_tracks': source/'region_tracks.jsonl','evaluator':ROOT/'src/expanded_event_evaluator.py'}
    for name,path in inputs.items():
        if sha256_file(path)!=config[name+'_sha256']:
            raise ValueError(f'Input khóa sai SHA: {name}')
    report = read(inputs['development_report'])
    if report['scored_videos']!=config['video_count'] or len(report['videos'])!=config['video_count']:
        raise ValueError('Số clip khác cohort đã khóa.')
    region_path = ROOT/'configs/development_regions_v1.json'
    if sha256_file(region_path)!=report['region_provenance']['config_sha256']:
        raise ValueError('Config region khác v011.')
    region_config = read(region_path)
    target = output_path(ROOT,'shared_evaluation',args.version)
    target.mkdir(parents=True)
    write_json(target/'artifact_identity.json',dict(name='Đối chứng chống lặp theo vùng',kind='shared_evaluation'))
    videos, decisions = [],[]
    with inputs['region_tracks'].open(encoding='utf-8') as fp:
        for video,line in zip(report['videos'],fp,strict=True):
            history = json.loads(line)
            if history['video']!=video['id']:
                raise ValueError('Sai thứ tự region snapshot.')
            evaluated,trace = replay_video(video,history,config,region_config,report['policy'])
            videos.append(evaluated)
            decisions.extend(trace)
    overall,by_dataset = summaries(videos)
    for name in (SCENE,REGION):
        if overall[name]!=report['methods'][name]:
            raise ValueError(f'Chỉ số baseline khác v011: {name}')
    gates,leave_one_out = review_gates(videos,overall,config['variants'],decisions)
    csv_rows(target/'negative_leave_one_out.csv',leave_one_out)
    csv_rows(target/'comparison.csv',[dict(dataset=dataset,method=method,
              region_matches=sum(region_matched(v['methods'][method]) for v in videos
                                 if dataset=='ALL' or dataset==v['dataset']),**metrics)
             for dataset,methods in [('ALL',overall),*by_dataset.items()] for method,metrics in methods.items()])
    csv_rows(target/'suppressed_edges.csv',[{k:v for k,v in row.items() if k!='region_bbox_history'}
                                          for row in decisions if row['action']=='suppress'])
    with (target/'edge_trace.jsonl').open('x',encoding='utf-8') as fp:
        for row in decisions:
            fp.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    write_json(target/'development_report.json',dict(scope='development replay only',policy=report['policy'],
               methods=overall,by_dataset=by_dataset,videos=videos,gates=gates,
               protocol= config,protocol_sha256=sha256_file(config_path),
               runner_sha256=sha256_file(Path(__file__)),dedup_sha256=sha256_file(ROOT/'src/region_dedup.py')))
    print(json.dumps(gates,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
