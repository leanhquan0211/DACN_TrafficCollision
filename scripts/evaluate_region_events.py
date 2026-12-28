"""Replay detector vùng theo từng region, giữ nguyên evaluator và cohort development."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_precision import load_video, summaries
from scripts.evaluate_development_batch import read
from scripts.run_collision_mvp import write_json
from scripts.score_expanded_development import csv_rows, scene_edges
from src.expanded_event_evaluator import score_episode_window
from src.data_preparation import sha256_file
from src.region_events import RegionEvents, iou
from src.storage_paths import artifact_path, output_path

METHOD = 'B1 region-aware'


def inspect_geometry(video, records, edges, regions, size, config):
    gt = video.get('author_bbox_norm')
    impact = video.get('onset')
    region_by_id = {r.id:r for r in regions}
    by_frame = {}
    for r in regions:
        for box in r.observations:
            by_frame.setdefault(box['frame'],[]).append((r.id,box))
    limit = config['diagnostic_iou']
    for item in records:
        frame = item['frame']
        ident = edges[frame].get('region_id')
        observations = by_frame.get(frame,[])
        if ident is None:
            ident, box = max(observations,key=lambda pair:pair[1]['confidence'],default=(None,None))
        else:
            box = next(box for key,box in observations if key==ident)
        anchor = next((r for r in region_by_id[ident].observations if r['frame']==impact),None) if ident else None
        overlap = iou([v/size[j%2] for j,v in enumerate(anchor['bbox_xyxy'])],gt) if anchor and gt else None
        outcome = ('ground_truth_region_unavailable' if not gt else 'region_unobserved_at_impact' if overlap is None
                   else 'same_region_at_impact' if overlap>=limit else 'different_region_at_impact')
        tag = ('early' if impact is not None and frame<impact else 'matched' if item['classification']=='tp'
               else 'other')
        item['region_diagnostic'] = dict(region_id=ident, trigger_bbox=box, anchor_iou=overlap,
                                         anchor_outcome=outcome, temporal_group=tag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True)
    target = output_path(ROOT,'shared_evaluation',parser.parse_args().version)
    path = ROOT/'configs/development_regions_v1.json'
    config = read(path)
    source = output_path(ROOT,'shared_evaluation',config['base'])/'development_report.json'
    base = read(source)
    policy = base['policy']
    evaluator = ROOT/'src/expanded_event_evaluator.py'
    if base['scored_videos']!=112 or base['failures'] or policy['version']!=config['protocol'] or (
            sha256_file(evaluator)!=base['evaluator_sha256']):
        raise ValueError('Cohort/evaluator khác snapshot khóa.')
    target.mkdir(parents=True,exist_ok=False)
    write_json(target/'artifact_identity.json',dict(name='Đối chứng B1 theo vùng',kind='shared_evaluation'))
    import cv2
    cases, changes = [], []
    notes = Counter()
    fields = ['B0','B1','B1 4-of-5','B2','Fusion OR','Fusion AND','Fusion AND history',METHOD]
    videos = base['videos']
    with (target/'region_tracks.jsonl').open('x',encoding='utf-8') as track_log:
        for video in videos:
            info, rows, pts = load_video(video)
            if info['b0_policy']['prediction_confidence']!=config['confidence']:
                raise ValueError('Confidence khác B1 đối chứng.')
            quiet = info['scene_rearm_quiet_frames']
            tracker = RegionEvents(config,quiet)
            flags = [tracker.step(r['frame_index'],r['timestamp_s'],
                                  [b for b in r['B0']['boxes'] if b['confidence']>config['confidence']])
                     for r in rows]
            edges = tracker.finish()
            result = score_episode_window(video,pts,flags,edges,policy)
            reference = video['methods']['B1']
            original_flags = [r['B1']['kofn_on'] for r in rows]
            original_edges = scene_edges(rows,original_flags,quiet)
            replay = score_episode_window(video,pts,original_flags,original_edges,policy)
            if replay['alerts']!=reference['alerts'] or replay['matches']!=reference['matches']:
                raise ValueError('Kết quả SceneAlerts lệch snapshot.')
            cap = cv2.VideoCapture(str(artifact_path(ROOT,video['path'])))
            try:
                size = [int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]
            finally:
                cap.release()
            if min(size)<=0:
                raise ValueError('Thiếu kích thước nguồn.')
            duplicate_edges = set()
            observations = {r.id:r.observations for r in tracker.regions}
            boxes = [(e,next(o for o in observations[e['region_id']] if o['frame']==e['frame_index'])) for e in edges]
            for index,(edge,box) in enumerate(boxes):
                if any(edge['timestamp_s']-previous['timestamp_s']<=1+1e-8 and
                       iou(box['bbox_xyxy'],other['bbox_xyxy'])>=config['diagnostic_iou']
                       for previous,other in boxes[:index]):
                    duplicate_edges.add(edge['region_id'])
            # Evaluator chỉ nhận timestamp. Với hai vùng mở cùng frame, zip duy trì thứ tự cạnh.
            for entry,edge in zip(result['alerts'],edges,strict=True):
                inspect_geometry(video,[entry],{entry['frame']:edge},tracker.regions,size,config)
                entry['region_diagnostic']['near_prior_region'] = edge['region_id'] in duplicate_edges
            inspect_geometry(video,reference['alerts'],{e['frame_index']:e for e in original_edges},
                             tracker.regions,size,config)
            if result['missed']:
                reason = ('region_opened_early_or_no_new_edge' if any(flags[i] for i in range(
                    video['onset'],video.get('end')+1 if video.get('end') is not None else next(
                        (i for i,t in enumerate(pts) if t>pts[video['onset']]+policy['impact_detection_post_s']+1e-8),
                        len(pts)))) else 'local_confirmation_missing')
                result['missed'][0]['reason'] = reason
            video['methods'] = {k:video['methods'][k] for k in fields if k!=METHOD} | {METHOD:result}
            video['region_frames'] = {}
            for name,value in [('B1',reference),(METHOD,result)]:
                for alert in value['alerts']:
                    diagnostic = alert['region_diagnostic']
                    if diagnostic['temporal_group']!='other':
                        notes[(name,diagnostic['temporal_group'],diagnostic['anchor_outcome'])]+=1
                    if name==METHOD:
                        frame = str(alert['frame'])
                        at = video['region_frames'].setdefault(frame,[])
                        at.append(dict(region_id=diagnostic['region_id'], bbox=diagnostic['trigger_bbox'],
                                       label=alert['classification'], anchor=diagnostic['anchor_outcome']))
                    cases.append(dict(video=video['id'],dataset=video['dataset'],run=video['run'],method=name,
                         frame=alert['frame'],classification=alert['classification'],**{
                             k:v for k,v in diagnostic.items() if k!='trigger_bbox'},
                         analysis=f'/analysis?run={video["run"]}&frame={alert["frame"]}&evaluation={target.name}'))
            old_tp = bool(reference['matches'])
            new_tp = bool(result['matches'])
            old_fp,new_fp = (sum(a['classification']=='fp' for a in x['alerts']) for x in (reference,result))
            if old_tp!=new_tp or old_fp!=new_fp:
                new_match = next((a for a in result['alerts'] if a['classification']=='tp'),None)
                recovered = (not old_tp and bool(new_match) and
                             any(e['frame_index']<video['onset']<=e['last_signal_frame'] for e in original_edges))
                if recovered:
                    notes[('scene','recovered',new_match['region_diagnostic']['anchor_outcome'])]+=1
                    region = next(r for r in tracker.regions if r.id==new_match['region_diagnostic']['region_id'])
                    prior_edge = next(e for e in original_edges if e['frame_index']<video['onset']<=e['last_signal_frame'])
                    prior = next(a for a in reference['alerts'] if a['frame']==prior_edge['frame_index'])
                    if prior['region_diagnostic']['region_id'] is not None and (
                            prior['region_diagnostic']['region_id']!=region.id):
                        notes[('scene','recovered_distinct_region',new_match['region_diagnostic']['anchor_outcome'])]+=1
                selected = result if new_tp or new_fp>old_fp else reference
                frame = next((a['frame'] for a in selected['alerts']
                              if a['classification']==('tp' if video['label']!='negative' else 'fp')),video.get('onset'))
                changes.append(dict(video=video['id'],dataset=video['dataset'],old_tp=old_tp,new_tp=new_tp,
                                    old_fp=old_fp,new_fp=new_fp,recovered_from_open_episode=recovered,frame=frame,
                                    analysis=f'/analysis?run={video["run"]}&frame={frame}&evaluation={target.name}'))
            notes[(METHOD,'duplicate_proximity','all')]+=len(duplicate_edges)
            notes[(METHOD,'suppressed_boxes','all')]+=len(tracker.suppressed)
            record = dict(video=video['id'],run=video['run'],signal_sha256=video['signal_sha256'],
                          regions=[asdict(r) for r in tracker.regions],suppressed=tracker.suppressed)
            track_log.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
    overall,by_source = summaries(videos)
    for name in fields[:-1]:
        if overall[name]!=base['methods'][name]:
            raise ValueError(f'Chỉ số đối chứng thay đổi: {name}')
    audit = [dict(method=k[0],category=k[1],result=k[2],count=n) for k,n in notes.items()]
    csv_rows(target/'comparison.csv',[dict(dataset=d,method=n,**{k:v for k,v in m.items() if k!='point_probes'})
             for d,group in [('ALL',overall),*by_source.items()] for n,m in group.items()])
    csv_rows(target/'region_cases.csv',cases)
    csv_rows(target/'video_changes.csv',changes)
    report = dict(base, methods=overall,by_dataset=by_source,videos=videos,precision_first=None,
                  region_audit=audit,false_alert_audit=None,
                  region_provenance=dict(base_sha256=sha256_file(source),config_sha256=sha256_file(path),
                                         tracker_sha256=sha256_file(ROOT/'src/region_events.py'),
                                         runner_sha256=sha256_file(Path(__file__))))
    write_json(target/'development_report.json',report)
    print(json.dumps({'metrics':overall[METHOD],'diagnostics':audit},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
