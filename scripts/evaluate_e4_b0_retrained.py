"""Locked full-video B0 retrain evaluation; batch inference selected by dev-only parity."""
from __future__ import annotations
import gzip
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import reserve,write_new,sha,log
from src.e4_replay import replay,score_video,metrics
from scripts.evaluate_e4_factors import PLAN,FINAL,VALIDATION,baseline_predictions,eval_video_level
from scripts.build_e4_temporal_release import read_cache
from src.e4_active_scope import B0_VERSIONS


def predict_conf(model,frames,device):
    results=model.predict(frames,imgsz=960,conf=.27,iou=.7,max_det=100,rect=True,half=False,device=device,verbose=False)
    values=[]
    for r in results:
        boxes=[];maximum=0.
        if r.boxes is not None:
            for bbox,c in zip(r.boxes.xyxyn.cpu().tolist(),r.boxes.conf.cpu().tolist()):
                maximum=max(maximum,float(c));boxes.append(dict(bbox_norm=bbox,confidence=float(c)))
        values.append(dict(active=maximum>=.27,max_confidence=round(maximum,6),boxes=boxes,_raw_confidence=maximum))
    return values


def development_batch_parity(models,device):
    import cv2
    manifest=json.loads((ROOT/'outputs/system_evidence/v038_e4a_extraction_pilot/pilot_manifest.json').read_text(encoding='utf-8'))
    evidence=[]
    for batch in [8,4,2,1]:
        maximum=0.;same=True
        try:
            for item in manifest['videos']:
                cap=cv2.VideoCapture(str(ROOT/item['rel_path']));frames=[]
                for _ in range(24):
                    ok,frame=cap.read()
                    if not ok:break
                    frames.append(frame)
                cap.release()
                for arm,model in models.items():
                    expected=[predict_conf(model,[f],device)[0] for f in frames]
                    actual=[x for start in range(0,len(frames),batch) for x in predict_conf(model,frames[start:start+batch],device)]
                    for a,b in zip(expected,actual):
                        maximum=max(maximum,abs(a['max_confidence']-b['max_confidence']))
                        same=same and a['active']==b['active'] and len(a['boxes'])==len(b['boxes'])
            evidence.append(dict(batch=batch,max_abs_conf_diff=maximum,active_and_box_counts_equal=same))
            if same and maximum<=1e-5:return batch,evidence
        except RuntimeError as exc:
            if 'out of memory' not in str(exc).lower():raise
            import torch
            torch.cuda.empty_cache();evidence.append(dict(batch=batch,error='CUDA_OOM_IN_DEVELOPMENT_RESOURCE_PROBE'))
    raise RuntimeError('No parity-safe appearance inference batch')


def appearance_rows(item,models,batch,device):
    import cv2
    cap=cv2.VideoCapture(str(ROOT/item['rel_path']));fps=float(cap.get(cv2.CAP_PROP_FPS));rows=[];frames=[];times=[];index=0;previous=-1.
    state={arm:dict(history=[],ema=0.) for arm in models}
    def flush():
        if not frames:return
        predictions={arm:predict_conf(model,frames,device) for arm,model in models.items()}
        for j,t in enumerate(times):
            row=dict(frame_index=len(rows),timestamp_s=t)
            for arm in models:
                b0=predictions[arm][j];raw=b0.pop('_raw_confidence');s=state[arm];s['history'].append(b0['active'])
                if len(s['history'])>5:s['history'].pop(0)
                s['ema']=.4*raw+.6*s['ema'];on=sum(s['history'])>=3
                row[arm]=dict(B0=b0,B1=dict(active=on,kofn_on=on,ema_score=round(s['ema'],6),boxes_at_frame=b0['boxes']))
            rows.append(row)
        frames.clear();times.clear()
    try:
        while True:
            ok,image=cap.read()
            if not ok:break
            pos=float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.)
            t=(pos/1000) if pos>0 or index==0 else index/max(fps,1)
            if t<=previous:t=previous+1/max(fps,25.)
            if item['role']=='cohort_c':t=index/fps
            previous=t;frames.append(image);times.append(round(t,6));index+=1
            if len(frames)>=batch:flush()
        flush()
    finally:cap.release()
    return rows


def main():
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(1);device='0' if torch.cuda.is_available() else 'cpu'
    if not(FINAL/'temporal_final_metrics.json').exists():raise RuntimeError('Temporal locked final must be completed first')
    if (FINAL/'b0_retrained_final_metrics.json').exists():print('B0_FINAL_ALREADY_EVALUATED');return
    lock=json.loads((VALIDATION/'selection_lock.json').read_text(encoding='utf-8'))
    paths={arm:ROOT/'outputs/baselines/01_b0_image_detection'/version/'weights/best.pt' for arm,version in B0_VERSIONS.items()}
    if not all(p.is_file() for p in paths.values()):raise RuntimeError('Both matched B0 checkpoints are required')
    for arm,path in paths.items():
        summary=json.loads((path.parent.parent/'training_summary.json').read_text(encoding='utf-8'))
        if summary['status']!='TRAINING_COMPLETE' or summary['test_consumed'] or sha(path)!=summary['best_checkpoint_sha256']:raise ValueError('B0 checkpoint differs from completed source-clean training')
    models={arm:YOLO(str(path)) for arm,path in paths.items()}
    batch,evidence=development_batch_parity(models,device)
    manifest=dict(checkpoints={arm:sha(p) for arm,p in paths.items()},batch=batch,development_parity=evidence,
        confidence=.27,iou=.7,max_det=100,half=False,all_video_frames=True,validation_lock_sha256=sha(VALIDATION/'selection_lock.json'),
        evaluation_source_sha256=sha(Path(__file__)),temporal_metrics_sha256=sha(FINAL/'temporal_final_metrics.json'),
        new_test_manifest_sha256=sha(PLAN/'new_test.json'),
        cohort_c_manifest_sha256=sha(ROOT/'outputs/final_evaluation/v033_locked_final_results/locked_manifests/unique_eval_videos_manifest.json'),
        replay_source_sha256=sha(ROOT/'src/e4_replay.py'))
    preflight=FINAL/'b0_retrained_inference_lock.json'
    if preflight.exists():
        old=json.loads(preflight.read_text(encoding='utf-8'))
        if any(old.get(k)!=manifest[k] for k in manifest if k not in ['batch','development_parity']):raise ValueError('B0 inference inputs changed')
        batch=old['batch']
    else:write_new(preflight,manifest)
    test=json.loads((PLAN/'new_test.json').read_text(encoding='utf-8'))['videos']
    batches=json.loads((PLAN/'extraction_batches.json').read_text(encoding='utf-8'))['batches']
    cc={x['video_id']:x for b in batches if b['batch_id'].startswith('e4_cohort_c') for x in b['videos']}
    locked=json.loads((ROOT/'outputs/final_evaluation/v033_locked_final_results/locked_manifests/unique_eval_videos_manifest.json').read_text(encoding='utf-8'))['videos']
    for x in locked:
        if x['video_id'] in cc:cc[x['video_id']].update(x)
    strict_c=[x for x in cc.values() if x['scope_class']!='car_to_car_collision' or x.get('strict_event_eligible')]
    cohorts=dict(v033_cohort_c_strict=strict_c,e4_new_test_full=test,
        e4_new_test_temporal_clean=[x for x in test if x['strict_temporal_independent_eligible']])
    items={x['video_id']:x for values in [*cohorts.values(),list(cc.values())] for x in values}
    video_predictions={}
    result={name:{arm+'/'+method:[] for arm in models for method in ['B0','B1','Final_Primary','Final_Secondary']} for name in cohorts}
    cache=FINAL/'b0_retrained_scores';cache.mkdir(exist_ok=True);started=time.monotonic()
    for n,item in enumerate(items.values(),1):
        if sha(ROOT/item['rel_path'])!=item['media_sha256']:raise ValueError('Evaluation media changed since source lock')
        path=cache/(item['video_id']+'.jsonl.gz')
        if path.exists():appearance=read_cache(path)
        else:
            appearance=appearance_rows(item,models,batch,device)
            with gzip.open(path,'xt',encoding='utf-8') as f:
                for row in appearance:f.write(json.dumps(row,separators=(',',':'))+'\n')
        temporal=read_cache(FINAL/'final_scores'/(item['video_id']+'.jsonl.gz'))
        if len(appearance)!=len(temporal) or any(a['frame_index']!=b['frame_index'] or abs(a['timestamp_s']-b['timestamp_s'])>1e-4 for a,b in zip(appearance,temporal)):raise ValueError('Appearance/motion frame parity failure')
        membership=[name for name,values in cohorts.items() if any(x['video_id']==item['video_id'] for x in values)]
        video_predictions[item['video_id']]=dict(configs={})
        for arm in models:
            rows=[{**t,**a[arm]} for a,t in zip(appearance,temporal)]
            for method in ['B0','B1','Final_Primary','Final_Secondary']:
                pred=baseline_predictions(rows,method) if method in ['B0','B1'] else replay(rows,**lock['primary' if method=='Final_Primary' else 'secondary'])
                video_predictions[item['video_id']]['configs'][arm+'/'+method]=dict(events=pred['events'])
                if membership:
                    score=score_video(item,rows,pred)
                    for name in membership:result[name][arm+'/'+method].append(score)
        if n%10==0:print(f'B0_LOCKED_FINAL {n}/{len(items)}',flush=True)
    report=dict(status='B0_MATCHED_ARMS_FINAL_EVALUATED',cohorts={name:{key:metrics(values) for key,values in systems.items()} for name,systems in result.items()},
        checkpoints=manifest['checkpoints'],inference_batch=batch,elapsed_s=time.monotonic()-started,
        cohort_c_video_level_107={arm+'/'+method:eval_video_level(list(cc.values()),video_predictions,arm+'/'+method) for arm in models for method in ['B0','B1','Final_Primary','Final_Secondary']},
        note='Full videos, no artificial 1-event cap, no test threshold selection. Control and hard-negative arms match source volumes, validation, initialization ancestry and recipe. HN checkpoint resume does not preserve full RNG continuity, so differences cannot be attributed exclusively to negative hardness. Frozen B0 remains a separate exposed historical reference.')
    write_new(FINAL/'b0_retrained_final_metrics.json',report)
    log(ROOT,'B0 control/hard-negative và Fusion tương ứng đã đánh giá khóa trên toàn video C/new test; kết quả thật tại '+FINAL.relative_to(ROOT).as_posix()+'/b0_retrained_final_metrics.json. Không đổi ngưỡng từ test.')


if __name__=='__main__':main()
