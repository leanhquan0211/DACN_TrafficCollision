"""Replay B2 against the frozen 112-video development evaluator."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.complete_cohort_qualification import save_grid, tile
from scripts.evaluate_development_batch import read
from scripts.evaluate_precision import load_video, summaries
from scripts.evaluate_region_dedup import dimensions
from scripts.qualify_independent_cohort import read_frame
from scripts.run_collision_mvp import write_json
from scripts.score_expanded_development import csv_rows, scene_edges
from src.b2_collision import CollisionVerifier
from src.data_preparation import sha256_file
from src.expanded_event_evaluator import score_episode_window
from src.storage_paths import artifact_path, output_path

CONFIG = ROOT/'configs/b2_collision_pts_v1.json'
METHOD = 'B2 PTS collision'


def load_config(path):
    doc = read(path)
    return read(artifact_path(ROOT,doc['base_config'])) | doc if doc.get('base_config') else doc


def phase(frame,pts,start,end):
    if pts[start]-.5<=pts[frame]<pts[start]:
        return 'before'
    if start<=frame<=end:
        return 'impact'
    if pts[end]<pts[frame]<=pts[end]+.5:
        return 'after'
    return None


def pair_diagnostic(truth,video,rows,pts,frames,events):
    ident = sorted(truth['track_ids'])
    first,last = truth['reviewed_frames']
    stats = Counter()
    trace = []
    for frame,row in enumerate(rows):
        label = phase(frame,pts,first,last)
        if not label:
            continue
        cached = row['b2_details']
        observed = {t['track_id']:t for t in cached['tracks'] if t.get('observed')}
        old = any(p['track_ids']==ident for p in cached['candidates'])
        new = next((p for p in frames[frame] if p['track_ids']==ident),None)
        missing = sorted(set(ident)-observed.keys())
        reason = ('verified_track_id_absent_upstream' if missing else 'candidate_geometry_reject' if new is None
                  else new['reason'])
        if not missing and not old and new:
            legacy_gap = ('legacy_min_age' if min(observed[t]['track_age'] for t in ident)<2 else
                          'legacy_cap_reached_not_attributed' if cached.get('candidate_cap_reached') or cached.get('track_cap_reached')
                          else 'legacy_geometry_or_approach_gate')
        else:
            legacy_gap = None
        stats[label,'frames'] += 1
        stats[label,'old'] += old
        stats[label,'new'] += bool(new)
        stats[label,'both_ids'] += not missing
        trace.append(dict(video=video['id'],frame=frame,timestamp_s=pts[frame],phase=label,
                          pair=ident,verified_identity_here=label=='impact',old_candidate=old,
                          new_candidate=new is not None,new_reason=reason,missing_ids=missing,
                          detections_without_id=cached.get('detections_without_id'),legacy_gap=legacy_gap,
                          observations=([observed[t]['bbox_norm'] for t in ident] if not missing else [])))
    confirmed = [e['frame_index'] for e in events if e['track_ids']==ident]
    return [dict(video=video['id'],camera=truth['camera_group'],phase=label,track_ids=ident,
                 identity_scope='verified' if label=='impact' else 'cached_ID_continuity_proxy',
                 frames=stats[label,'frames'],both_tracks=stats[label,'both_ids'],
                 old_candidate_frames=stats[label,'old'],new_candidate_frames=stats[label,'new'],
                 verified_pair_emission_frames=confirmed)
            for label in ('before','impact','after')],trace


def review_sheet(target, videos, truth, summaries_by_id):
    """Put up to six unverified source-event groups into explicit review queue."""
    panels,items,sources = [],[],set()
    for video in videos:
        if video['label']=='negative' or video['id'] in truth or len(items)==6:
            continue
        source = video.get('source_group') or video['id'][:11]
        if source in sources:
            continue
        data = summaries_by_id.get(video['id'])
        if not data:
            continue
        index = video['onset']
        tracks, candidates = data
        zone = video.get('author_bbox_norm')
        box_center = lambda box: ((box[0]+box[2])/2,(box[1]+box[3])/2)
        if zone is None:
            continue
        center = box_center(zone)
        def proximity(pair):
            centers = [box_center(tracks[i]) for i in pair['track_ids']]
            return sum((x-center[0])**2+(y-center[1])**2 for x,y in centers)
        available = [p for p in candidates if all(i in tracks for i in p['track_ids'])]
        if not available:
            continue
        proposal = min(available,key=proximity)
        pair = proposal['track_ids']
        path = artifact_path(ROOT,video['path'])
        indexes = [max(0,index-3),index,min(video['count']-1,index+3)]
        frames = [read_frame(path,i) for i in indexes]
        h,w = frames[1].shape[:2]
        for ident in pair:
            x1,y1,x2,y2 = [round(v*(w if j%2==0 else h)) for j,v in enumerate(tracks[ident])]
            cv2.rectangle(frames[1],(x1,y1),(x2,y2),(0,245,240),2)
            cv2.putText(frames[1],str(ident),(x1,max(16,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,245,240),2)
        panels.append(np.hstack([tile(img,f'{video["id"]} f{i}',360,203) for i,img in zip(indexes,frames,strict=True)]))
        sources.add(source)
        items.append(dict(video=video['id'],source_group=source,frame=index,suggested_pair=pair,
                          status='unverified_review_only',media_sha256=video['sha256'],cache_sha256=video['signal_sha256'],
                          note='Camera independence and participants require visual review.'))
    for index in range(0,len(panels),3):
        save_grid(target/f'pair_review_{index//3+1:02}.jpg',panels[index:index+3])
    csv_rows(target/'pair_review_queue.csv',items)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True)
    parser.add_argument('--config',type=Path,default=CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)
    source = output_path(ROOT,'shared_evaluation','v011_development_batch')/'development_report.json'
    src_eval = ROOT/'src/expanded_event_evaluator.py'
    if sha256_file(source)!=cfg['development_report_sha256'] or sha256_file(src_eval)!=cfg['evaluator_sha256']:
        raise ValueError('Snapshot hoặc evaluator sai SHA.')
    base = read(source)
    if len(base['videos'])!=112:
        raise ValueError('Cần đúng 112 video development.')
    review_path = ROOT/'data/reviews/b2_pair_visual_review_v2.json'
    truth = {x['video']:x for x in read(review_path)['decisions'] if x['status']=='verified'}
    target = output_path(ROOT,'shared_evaluation',args.version)
    target.mkdir(parents=True)
    write_json(target/'artifact_identity.json',dict(name='B2 collision verifier theo PTS',kind='shared_evaluation'))
    results, pair_results, diagnostics, edges = [],[],[],[]
    proposed = {}
    reasons = Counter()
    for v in base['videos']:
        info,rows,pts = load_video(v)
        if info['b2_checkpoint_sha256']!=cfg['vehicle_checkpoint_sha256']:
            raise ValueError('Checkpoint xe trong cache khác.')
        width,height = dimensions(v)
        verifier = CollisionVerifier(cfg,width/height)
        frame_pairs = []
        for row,t in zip(rows,pts,strict=True):
            candidates,_ = verifier.step(row['frame_index'],t,row['b2_details']['tracks'])
            reasons.update(c['reason'] for c in candidates)
            frame_pairs.append(candidates)
        flags = [any(c['reason']=='accepted_motion_conflict' for c in f) for f in frame_pairs]
        result = score_episode_window(v,pts,flags,verifier.events,base['policy'])
        for alert,event in zip(result['alerts'],verifier.events,strict=True):
            alert.update(track_ids=event['track_ids'],region=event['event_region_norm'],score=event['score'])
            edges.append(dict(video=v['id'],dataset=v['dataset'],run=v['run'],classification=alert['classification'],**event))
        if v['id'] in truth:
            t = truth[v['id']]
            if (t['video_sha256']!=v['sha256'] or t['cache_sha256']!=v['signal_sha256'] or
                    sha256_file(artifact_path(ROOT,t['evidence']))!=t['evidence_sha256']):
                raise ValueError('Nhãn pair verified khác SHA.')
            cases,trace = pair_diagnostic(t,v,rows,pts,frame_pairs,verifier.events)
            pair_results.extend(cases)
            diagnostics.extend(trace)
        if v['label']!='negative':
            i = v['onset']
            proposed[v['id']] = ({r['track_id']:r['bbox_norm'] for r in rows[i]['b2_details']['tracks']},frame_pairs[i])
        tracks_on = [r['B2']['active'] for r in rows]
        baseline = score_episode_window(v,pts,tracks_on,scene_edges(rows,tracks_on,info['scene_rearm_quiet_frames']),base['policy'])
        if baseline['matches']!=v['methods']['B2']['matches'] or baseline['alerts']!=v['methods']['B2']['alerts']:
            raise ValueError(f'B2 baseline replay khác snapshot: {v["id"]}')
        results.append(dict(v,camera_group=truth.get(v['id'],{}).get('camera_group'),
                            methods={'B2':baseline,METHOD:result}))
    overall,by_source = summaries(results)
    if overall['B2']!=base['methods']['B2']:
        raise ValueError('Tổng B2 baseline khác snapshot.')
    csv_rows(target/'comparison.csv',[dict(group=source,method=name,**metrics)
                                    for source,methods in [('ALL',overall),*by_source.items()] for name,metrics in methods.items()])
    csv_rows(target/'video_comparison.csv',[dict(video=v['id'],dataset=v['dataset'],camera=v['camera_group'],
               method=name,tp=len(result['matches']),fn=len(result['missed']),
               fp=sum(a['classification'] in ('fp','duplicate') for a in result['alerts']),
               first_tp_frame=next((a['frame'] for a in result['alerts'] if a['classification']=='tp'),None))
               for v in results for name,result in v['methods'].items()])
    csv_rows(target/'pair_coverage.csv',pair_results)
    csv_rows(target/'pair_trace.csv',diagnostics)
    csv_rows(target/'events.csv',edges)
    write_json(target/'events.json',{'events':edges})
    review_sheet(target,base['videos'],truth,proposed)
    write_json(target/'development_report.json',dict(scope='development only; temporal TP does not establish correct pair',
          methods=overall,by_dataset=by_source,videos=results,verified_pairs=len(truth),reason_counts=reasons,
          resolved_config=cfg,provenance=dict(config_sha256=sha256_file(args.config),evaluator_sha256=sha256_file(src_eval),
                          verifier_sha256=sha256_file(ROOT/'src/b2_collision.py'),
                          cache_report_sha256=sha256_file(source),pair_review_sha256=sha256_file(review_path))))
    print(json.dumps(overall,ensure_ascii=False))


if __name__=='__main__':
    main()
