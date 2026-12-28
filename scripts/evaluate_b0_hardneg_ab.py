"""Paired validation of frozen B0 plus A/B using the unchanged SceneAlerts."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.analyze_b0 import media_timestamps
from scripts.run_collision_mvp import ROOT, SceneAlerts, accident_boxes, write_json
from scripts.score_expanded_development import csv_rows
from scripts.train_b0 import match_boxes
from src.b0_diagnostics import CausalScoreFilter
from src.expanded_event_evaluator import aggregate, score_episode_window
from src.storage_paths import inside


def draw_panel(image,boxes,truth,name):
    canvas = image.copy()
    for box in truth:
        x1,y1,x2,y2 = map(round,box)
        cv2.rectangle(canvas,(x1,y1),(x2,y2),(42,255,145),2)
    for pred in boxes:
        x1,y1,x2,y2 = pred['bbox_xyxy']
        cv2.rectangle(canvas,(x1,y1),(x2,y2),(40,60,255),2)
        cv2.putText(canvas,f'{pred["confidence"]:.2f}',(x1,max(19,y1-4)),
                    cv2.FONT_HERSHEY_SIMPLEX,.56,(40,60,255),2)
    canvas = cv2.resize(canvas,(560,315),interpolation=cv2.INTER_AREA)
    cv2.putText(canvas,name,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.82,(0,235,255),2)
    return canvas


def run_video(model, spec, op, policy, stream, evidence, arm):
    cap = cv2.VideoCapture(str(inside(ROOT,spec['path'])))
    threshold = op['prediction_confidence']
    scene = SceneAlerts('b1-only',quiet_frames=max(1,round(spec['fps'])))
    causal = CausalScoreFilter(threshold,3,5,.3)
    last = spec['frames']
    pts = media_timestamps(inside(ROOT,spec['path']),last)
    pts = [p-pts[0] for p in pts]
    negative = spec['label']=='negative'
    evidence_index = last//2 if negative else spec['onset']
    boxes,frames_with_boxes = 0,0
    active = []
    bbox_result = None
    try:
        for frame,timestamp in enumerate(pts):
            ok,image = cap.read()
            if not ok:
                raise ValueError(f'Validation decode không đủ: {spec["id"]}')
            h,w = image.shape[:2]
            result = model.predict(source=image,imgsz=op['imgsz'],conf=.01,
                                   iou=op['nms_iou'],max_det=op['max_det'],
                                   device=op['device'],verbose=False)[0]
            predictions = accident_boxes(result,w,h)
            accepted = [p for p in predictions if p['confidence']>threshold]
            truth = []
            if frame==evidence_index and not negative:
                truth = [[value*(h if i%2 else w) for i,value in enumerate(spec['author_bbox_norm'])]]
                bbox_result = match_boxes(truth,[dict(xyxy=p['bbox_xyxy'],confidence=p['confidence'])
                                                for p in accepted],op['matching_iou'])
            if frame==evidence_index:
                evidence[spec['id']].append(draw_panel(image,accepted,truth,arm))
            if negative:
                boxes += len(accepted)
                frames_with_boxes += bool(accepted)
            score = max((p['confidence'] for p in predictions),default=0.)
            on = causal.step(frame,score)['kofn_on']
            active.append(on)
            scene.step(dict(frame_index=frame,timestamp_s=timestamp,B1={'active':on},B2={'active':False}))
            stream.write(json.dumps(dict(video=spec['id'],frame=frame,pts=timestamp,b1=on,boxes=predictions),
                                    ensure_ascii=False,allow_nan=False)+'\n')
    finally:
        cap.release()
    events = score_episode_window(spec,pts,active,scene.events,policy)
    return dict(fp_boxes=boxes, fp_frames=frames_with_boxes, impact_match=bbox_result,
                methods={'B1':events})


def summaries(rows):
    negatives = [r for r in rows if r['label']=='negative']
    fp_frames = sum(r['fp_frames'] for r in negatives)
    fp_boxes = sum(r['fp_boxes'] for r in negatives)
    seconds = sum(r['duration_seconds'] for r in negatives)
    count = sum(r['frames'] for r in negatives)
    impacts = [r['impact_match'] for r in rows if r['label']!='negative']
    correct = sum(bool(r['tp']) for r in impacts)
    return dict(negative_frames=count,negative_seconds=seconds,fp_boxes=fp_boxes,fp_frames=fp_frames,
                fp_boxes_per_frame=fp_boxes/count if count else None,
                fp_frames_per_minute=fp_frames*60/seconds if seconds else None,
                impact_matches=correct,impact_total=len(impacts),
                impact_recall=correct/len(impacts) if impacts else None,event=aggregate(rows,'B1'))


def acceptance(stats, groups, leave_one, config):
    """Compare paired B to both ordinary-negative control and the frozen baseline."""
    base,control,hard = (stats[n] for n in ('baseline','A','B'))
    a = config['acceptance']
    reduced_cameras = sum(s['B']['fp_boxes']<min(s['A']['fp_boxes'],s['baseline']['fp_boxes'])
                          for s in groups.values() if s['B']['negative_frames'])
    gates = dict(fewer_boxes=hard['fp_boxes']<min(control['fp_boxes'],base['fp_boxes']),
                 cameras=reduced_cameras>=a['min_negative_camera_groups_improved'],
                 impact_recall=hard['impact_recall']>=max(base['impact_recall'],control['impact_recall'])-a['max_impact_recall_drop_pp']/100,
                 event_recall=hard['event']['recall']>=max(base['event']['recall'],control['event']['recall'])-a['max_event_recall_drop_pp']/100,
                 event_fp_hour=hard['event']['false_alerts_per_hour']<min(base['event']['false_alerts_per_hour'],
                                                                        control['event']['false_alerts_per_hour']),
                 without_one_camera=all(s['B']['fp_boxes']<min(s['A']['fp_boxes'],s['baseline']['fp_boxes'])
                                       and s['B']['event']['false_alerts_per_hour']<min(
                                           s['A']['event']['false_alerts_per_hour'],s['baseline']['event']['false_alerts_per_hour'])
                                       for s in leave_one.values()))
    return dict(gates=gates,accept_hard_negative_arm=all(gates.values()),improved_negative_cameras=reduced_cameras)


def compare_video_validation(out, paths, videos, op, config, policy):
    from ultralytics import YOLO
    evidence = defaultdict(list)
    evaluated = {}
    for name,path in paths.items():
        model = YOLO(str(path))
        if model.names!={0:'accident'}:
            raise ValueError(f'Không đúng lớp B0: {name}')
        rows = []
        with (out/f'predictions_{name}.jsonl').open('x',encoding='utf-8') as stream:
            for v in videos:
                rows.append(dict(v,**run_video(model,v,op,policy,stream,evidence,name)))
        evaluated[name] = rows
    overall = {name:summaries(rows) for name,rows in evaluated.items()}
    cameras = sorted({r['camera_group'] for r in videos})
    sources = sorted({r['dataset'] for r in videos})
    groups = {camera:{n:summaries([r for r in rows if r['camera_group']==camera])
                      for n,rows in evaluated.items()} for camera in cameras}
    by_dataset = {dataset:{n:summaries([r for r in rows if r['dataset']==dataset])
                           for n,rows in evaluated.items()} for dataset in sources}
    leave_one = {camera:{n:summaries([r for r in rows if r['camera_group']!=camera])
                         for n,rows in evaluated.items()}
                 for camera in cameras if any(v['camera_group']==camera and v['label']=='negative' for v in videos)}
    clip_leave_one_out = {v['id']:{n:summaries([r for r in rows if r['id']!=v['id']])
                                  for n,rows in evaluated.items()} for v in videos if v['label']=='negative'}
    comparison = []
    for baseline,a,b in zip(evaluated['baseline'],evaluated['A'],evaluated['B'],strict=True):
        row = dict(video=baseline['id'],camera=baseline['camera_group'],dataset=baseline['dataset'])
        for name,case in zip(('baseline','A','B'),(baseline,a,b),strict=True):
            m = summaries([case])
            row.update({name+'_'+k:m[k] for k in ('fp_boxes','fp_frames','impact_matches')})
            row.update({name+'_event_'+k:m['event'][k] for k in ('tp','fp','fn','mean_delay_seconds')})
        if baseline['label']!='negative':
            row['B_recovers_baseline_impact'] = not bool(baseline['impact_match']['tp']) and bool(b['impact_match']['tp'])
            row['B_loses_baseline_impact'] = bool(baseline['impact_match']['tp']) and not bool(b['impact_match']['tp'])
        comparison.append(row)
    csv_rows(out/'video_comparison.csv',comparison)
    negative_ids = {v['id'] for v in videos if v['label']=='negative'}
    differences = []
    with (out/'predictions_baseline.jsonl').open(encoding='utf-8') as baseline, (
          out/'predictions_A.jsonl').open(encoding='utf-8') as control, (
          out/'predictions_B.jsonl').open(encoding='utf-8') as hard:
        for lines in zip(baseline,control,hard,strict=True):
            records = [json.loads(line) for line in lines]
            video,frame = records[0]['video'],records[0]['frame']
            if any((r['video'],r['frame'])!=(video,frame) for r in records):
                raise ValueError('Prediction caches are not aligned.')
            if video not in negative_ids:
                continue
            before,a,b = [sum(x['confidence']>op['prediction_confidence'] for x in r['boxes']) for r in records]
            if b!=before or b!=a:
                differences.append(dict(video=video,frame=frame,pts=records[0]['pts'],baseline_boxes=before,
                                        A_boxes=a,B_boxes=b,B_removes_baseline_fp=before>0 and b==0,
                                        B_new_fp=before==0 and b>0))
    csv_rows(out/'negative_frame_changes.csv',differences)
    folder = out/'paired_examples'
    folder.mkdir()
    for video,panels in evidence.items():
        identifier = Path(video).name
        if identifier!=video:
            raise ValueError('Video ID không dùng được cho evidence.')
        ok,body = cv2.imencode('.jpg',np.hstack(panels))
        if not ok:
            raise RuntimeError('Không encode được ảnh so sánh.')
        (folder/f'{identifier}.jpg').write_bytes(body.tobytes())
    result = dict(overall=overall,by_camera=groups,by_dataset=by_dataset,leave_one_negative_camera_out=leave_one,
                  leave_one_negative_clip_out=clip_leave_one_out,acceptance=acceptance(overall,groups,leave_one,config))
    write_json(out/'video_evaluation.json',dict(result,by_arm=evaluated))
    return result
