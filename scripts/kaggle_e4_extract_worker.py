"""E4 extraction worker: compact gzip caches and summary only; no repo/media export."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.kaggle_extract_b2_batch import process_single_video, FROZEN_YOLOV8N_SHA256
from src.e4_observability import ObservableMotionFeatures


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def validate_manifest(manifest):
    seen=set()
    for x in manifest['videos']:
        vid=x['video_id']
        if vid in seen or Path(vid).name!=vid or '/' in vid or '\\' in vid:raise ValueError('Unsafe/duplicate video id')
        seen.add(vid)
        if x['mode']=='positive':
            if not isinstance(x.get('accident_frame'),int) or x['accident_frame']<0:raise ValueError('Missing impact frame')
            b=x.get('author_bbox_norm',[])
            if len(b)!=4 or not(0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1):raise ValueError('Invalid author bbox')
        elif x['mode'] not in ['negative','unlabeled']:raise ValueError('Unknown extraction mode')


def add_appearance(rows,media,model,cfg,device):
    import cv2
    cap=cv2.VideoCapture(str(media));history=[];ema=0.;count=0
    try:
        for row in rows:
            ok,frame=cap.read()
            if not ok:raise ValueError('Appearance decode shorter than motion cache')
            results=model.predict(frame,imgsz=int(cfg['b0_imgsz']),conf=float(cfg['b0_conf']),
                iou=float(cfg['b0_nms_iou']),max_det=int(cfg['b0_max_det']),device=device,verbose=False)
            boxes=[];confidence=0.
            if results and results[0].boxes is not None:
                for bbox,score in zip(results[0].boxes.xyxyn.cpu().tolist(),results[0].boxes.conf.cpu().tolist()):
                    boxes.append(dict(bbox_norm=bbox,confidence=float(score)));confidence=max(confidence,float(score))
            active=confidence>=cfg['b0_conf'];history.append(active)
            if len(history)>cfg['b1_window_n']:history.pop(0)
            ema=cfg['b1_ema_alpha']*confidence+(1-cfg['b1_ema_alpha'])*ema
            on=sum(history)>=cfg['b1_k']
            row['B0']=dict(active=active,max_confidence=round(confidence,6),boxes=boxes)
            row['B1']=dict(active=on,kofn_on=on,ema_score=round(ema,6),boxes_at_frame=boxes)
            count+=1
        if cap.read()[0]:raise ValueError('Appearance decode longer than motion cache')
    finally:cap.release()
    return count


def run(manifest_path, media_roots, out, device='0'):
    import torch,ultralytics
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'));validate_manifest(manifest)
    if out.exists() and any(out.iterdir()):raise FileExistsError('Refusing output overwrite')
    out.mkdir(parents=True,exist_ok=True)
    weights=ROOT/'yolov8n.pt'
    if digest(weights)!=FROZEN_YOLOV8N_SHA256:raise ValueError('Frozen vehicle weight mismatch')
    cfg_path=ROOT/'configs/b2_motion_v2.json';cfg=json.loads(cfg_path.read_text())
    if manifest.get('rejection_detail_limit') is not None:cfg['rejection_detail_limit']=int(manifest['rejection_detail_limit'])
    app_model=None;app_cfg=None
    if manifest.get('include_b0'):
        from ultralytics import YOLO
        app_cfg=json.loads((ROOT/'configs/final_fusion_system_v1.json').read_text())
        app_weight=ROOT/'app_best.pt'
        if digest(app_weight)!=manifest['b0_weights_sha256']:raise ValueError('Frozen appearance weight mismatch')
        app_model=YOLO(str(app_weight))
    summary=dict(batch_id=manifest['batch_id'],manifest_sha256=digest(manifest_path),
        config_sha256=digest(cfg_path),weights_sha256=digest(weights),torch=torch.__version__,
        ultralytics=ultralytics.__version__,device=device,gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        b0_weights_sha256=manifest.get('b0_weights_sha256'),videos=[],errors=[])
    t0=time.perf_counter()
    for item in manifest['videos']:
        vid=item['video_id'];start=time.perf_counter()
        try:
            paths={p.resolve() for base in media_roots for p in base.rglob(vid+'.mp4')}
            if len(paths)!=1:raise ValueError(f'Expected exactly one media path, found {len(paths)}')
            media=next(iter(paths))
            if item.get('media_sha256') and digest(media)!=item['media_sha256']:raise ValueError('Media SHA mismatch')
            if item.get('prior_cache_file'):
                cached=ROOT.parent/item['prior_cache_file']
                with gzip.open(cached,'rt',encoding='utf-8') as f:rows=[json.loads(line) for line in f]
                pseudo=dict(status='legacy_cache_reused',reason='verified_immutable_motion_cache')
                for row in rows:
                    row['b2_details'].setdefault('pair_rejections',[])
                    row['b2_details'].setdefault('pair_rejection_schema','legacy_cache_no_rejections')
            else:
                rows,pseudo=process_single_video(item,media,cfg,weights=str(weights),device=device,
                    mode='negative' if item['mode']=='unlabeled' else item['mode'],motion_factory=ObservableMotionFeatures)
            if item.get('role')=='cohort_c':
                for row in rows:row['timestamp_s']=round(row['frame_index']/item['fps'],6)
            if item['mode']=='unlabeled':pseudo=dict(status='heldout_cache_only',reason='no_label_generation_or_fit')
            if app_model is not None:add_appearance(rows,media,app_model,app_cfg,device)
            if not rows or any(b['timestamp_s']<=a['timestamp_s'] for a,b in zip(rows,rows[1:])):raise ValueError('Empty/non-monotonic cache')
            path=out/(vid+'.jsonl.gz')
            with gzip.open(path,'xt',encoding='utf-8') as f:
                for row in rows:f.write(json.dumps(row,separators=(',',':'))+'\n')
            reasons=Counter(p['reason'] for row in rows for p in row['b2_details']['pair_rejections'])
            summary['videos'].append(dict(video_id=vid,frames=len(rows),pseudo=pseudo,
                media_sha256=digest(media),cache_sha256=digest(path),rejections=dict(reasons),
                elapsed_s=round(time.perf_counter()-start,3)))
            print(f'{vid}: frames={len(rows)} pseudo={pseudo["status"]}',flush=True)
        except Exception as exc:
            summary['errors'].append(dict(video_id=vid,error=str(exc)));print(f'{vid}: ERROR {exc}',flush=True)
    summary['elapsed_s']=round(time.perf_counter()-t0,3)
    with (out/'extraction_summary.json').open('x',encoding='utf-8') as f:json.dump(summary,f,indent=2)
    if summary['errors']:raise RuntimeError(f'Extraction failed for {len(summary["errors"])} videos')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--media-roots',type=Path,nargs='+',required=True)
    p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--device',default='0')
    a=p.parse_args();run(a.manifest,a.media_roots,a.out_dir,a.device)
