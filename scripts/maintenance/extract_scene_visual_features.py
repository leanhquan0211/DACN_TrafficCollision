"""Frozen visual feature extraction on local CPU, never model fitting.

Final-cohort media cannot be opened before the new validation lock exists.
Runtime state goes to LOCALAPPDATA, outputs to the pre-reserved storage path.
"""
from __future__ import annotations
import argparse
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import sha,write_new
from src.scene_visual_features import FrozenSceneEncoder,selected_frames,pack_features,WEIGHT_SHA256


def extract(item,encoder,destination,size=640):
    import numpy as np
    path=ROOT/item['media_path']
    if sha(path)!=item['declared_media_sha256']:raise ValueError('Media SHA differs '+item['video_id'])
    timestamps=[];indices=[];feature_batches=[];pending=[];pixels=hashlib.sha256();source=None
    for index,timestamp,raw,metadata in selected_frames(path,size=size):
        indices.append(index);timestamps.append(timestamp);pixels.update(raw);pending.append(raw);source=metadata
        if len(pending)==4:feature_batches.append(encoder.encode(pending,size));pending=[]
    if pending:feature_batches.append(encoder.encode(pending,size))
    if not timestamps:raise ValueError('Empty sampled video')
    values=np.concatenate(feature_batches);record={k:item[k] for k in ['video_id','role','source','media_path','declared_media_sha256','status','provenance']}
    record.update(schema='scene_visual_f16_v1',timestamps_s=[round(t,6) for t in timestamps],source_timestamps_s=timestamps,frame_indices=indices,features_f16_b64=pack_features(values),
        feature_shape=list(values.shape),feature_dtype='<f2',resized_bgr_concat_sha256=pixels.hexdigest(),weight_sha256=WEIGHT_SHA256,
        source_color=source['color'],source_time_base=source['stream']['time_base'],source_pts_origin_s=source['source_pts_origin_s'],
        point_timestamp_s=item.get('point_timestamp_s'),declared_duration_s=item.get('declared_duration_s'),platform='Windows CPU FP32 frozen encoder, f16 storage only',imgsz=size,
        selected_native_last_frame=indices[-1],native_declared_frames=item.get('declared_frames'),sampling='causal min spacing0.125s; no EOF/point-driven insertion')
    with gzip.open(destination,'xt',encoding='utf-8') as handle:handle.write(json.dumps(record,separators=(',',':'))+'\n')
    return dict(video_id=item['video_id'],frames=len(timestamps),sha256=sha(destination),point_timestamp_s=item.get('point_timestamp_s'),last_pts_s=timestamps[-1])


def main(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import torch
    if args.scope=='final' and not (ROOT/'outputs/shared_evaluations/v067_scene_visual_validation_lock/locked_configuration.json').is_file():raise RuntimeError('Final media blocked until validation lock')
    output=ROOT/('outputs/system_evidence/v065_scene_visual_development_features' if args.scope=='development' else 'outputs/system_evidence/v068_scene_visual_final_features')
    if not (output/'artifact_identity.json').is_file():raise RuntimeError('Unreserved output')
    items=json.loads(args.manifest.read_text(encoding='utf-8'))['records']
    if args.scope=='development' and any(i['role'] not in ['training','validation'] for i in items):raise ValueError('Unexpected test role')
    if args.pilot:items=[i for i in items if i['video_id'] in ['-RE3XseZINA_00','-i9bRJWMtTo_00','20220518_acci-bg56','20220518_acci-bg6']]
    destination=output/('pilot_features' if args.pilot else 'features');destination.mkdir(exist_ok=True)
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/scene_visual_v065';stage.mkdir(exist_ok=True)
    state_path=stage/f'{args.scope}_shard{args.shard}_state.json'
    weight=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/kaggle_pilot_recovery_v056/isolated_runtime/code/yolov8n.pt'
    encoder=FrozenSceneEncoder(weight,threads=args.threads);started=time.monotonic();done=[]
    for i,item in enumerate(items):
        if i%args.shards!=args.shard:continue
        target=destination/(item['video_id']+'.jsonl.gz')
        if target.exists():
            with gzip.open(target,'rt',encoding='utf-8') as handle:existing=json.loads(handle.read())
            if existing['declared_media_sha256']!=item['declared_media_sha256'] or existing['weight_sha256']!=WEIGHT_SHA256 or existing['imgsz']!=args.imgsz:raise ValueError('Existing cache contract mismatch')
            continue
        before=time.monotonic();result=extract(item,encoder,target,size=args.imgsz);done.append(result)
        state=dict(at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).isoformat(timespec='seconds'),pid=os.getpid(),scope=args.scope,shard=args.shard,
            new_completed=len(done),last=result,elapsed_s=time.monotonic()-started,training=False,device='cpu')
        temp=state_path.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2),encoding='utf-8');os.replace(temp,state_path)
        print('EXTRACTED',item['video_id'],result['frames'],'frames',round(time.monotonic()-before,2),'s',flush=True)
    report=output/f'{"pilot" if args.pilot else "full"}_shard{args.shard}_summary.json'
    write_new(report,dict(status='FROZEN_CPU_FEATURE_EXTRACTION_COMPLETE',scope=args.scope,shard=args.shard,training=False,new_videos=len(done),new_frames=sum(r['frames'] for r in done),
        elapsed_s=time.monotonic()-started,manifest_sha256=sha(args.manifest),worker_sha256=sha(Path(__file__)),records=done))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--scope',choices=['development','final'],required=True)
    parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1);parser.add_argument('--threads',type=int,default=4);parser.add_argument('--imgsz',type=int,default=640);parser.add_argument('--pilot',action='store_true')
    main(parser.parse_args())
