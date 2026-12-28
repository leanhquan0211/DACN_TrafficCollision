"""Matched-pixel TRAIN point diagnostics, frozen generic COCO only, no model fitting."""
from __future__ import annotations
import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

WEIGHT_SHA='f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'
VEHICLES={1,2,3,5,7}


def diagnostic_slots(record,item):
    """GT-selected diagnostic images only, never a new inference sampler."""
    times=record['timestamps_s'];positive=item['status']=='accepted_point';impact=record['native_pts_s'][int(item['point_frame'])] if positive else None;targets=[max(0.,impact-.25),impact,impact+.25] if positive else [0.,.5,1.];selected=[]
    for target in targets:
        eligible=[i for i,t in enumerate(times) if t+1e-9>=target]
        if eligible and eligible[0] not in selected:selected.append(eligible[0])
    return selected,impact


def validate(items,development,protected):
    lookup={i['video_id']:i for i in development};held={tuple(i['source']) for i in protected}
    if len(items)!=4 or len({i['video_id'] for i in items})!=4:raise ValueError('Exactly4 unique TRAIN diagnostic sources required')
    for i in items:
        original=lookup[i['video_id']]
        if i['role']!='training' or original['role']!='training' or i['declared_media_sha256']!=original['declared_media_sha256'] or i['source']!=original['source'] or tuple(i['source']) in held or i['video_id']=='20220620_acci-bg41':raise ValueError('Diagnostic source/role boundary crossed')


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    import torch
    import cv2
    import ultralytics
    from ultralytics import YOLO
    from PIL import Image,ImageDraw
    from src.cloud_media_sources import MediaResolver,sha,get_asset
    from src.scene_visual_features import selected_frames,tools
    if torch.__version__!='2.11.0+cpu' or ultralytics.__version__!='8.4.178':raise ValueError('Registered diagnostic CPU/Ultralytics runtime changed')
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True);items=json.loads(args.manifest.read_text())['records'];development=json.loads(args.development.read_text())['records'];protected=json.loads(args.protected.read_text())['records'];validate(items,development,protected)
    units=subprocess.run([sys.executable,'-m','unittest','tests.test_point_detection_audit','tests.test_scene_visual_features','-v'],capture_output=True,text=True);(args.out/'unit_tests.log').write_text(units.stdout+units.stderr)
    if units.returncode:raise ValueError('Diagnostic source/parser unit gates failed')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_point_detection_audit;assert 'torch' not in sys.modules;print('ISOLATED_DETECTION_AUDIT_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True);(args.out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise ValueError('Isolated diagnostic import failed')
    scratch=Path('/tmp/point_detection_v107');scratch.mkdir();weight=get_asset('yolov8n.pt',WEIGHT_SHA,args.input,scratch);model=YOLO(str(weight));resolver=MediaResolver(args.input,scratch/'media');index=json.loads((args.source/'development/feature_index.json').read_text());summaries=[];bytes_read=0;native_read=0
    with (args.out/'evidence.jsonl').open('x') as evidence,(args.out/'detections.jsonl').open('x') as detections:
        for item in items:
            vid=item['video_id'];cache=args.source/'development/features'/(vid+'.jsonl.gz')
            if sha(cache)!=index[vid]:raise ValueError('Original feature archive differs')
            with gzip.open(cache,'rt') as f:r=json.loads(f.read())
            if r['role']!='training' or r['source']!=item['source'] or r['media_sha256']!=item['declared_media_sha256']:raise ValueError('Canonical diagnostic source differs')
            slots,impact=diagnostic_slots(r,item);wanted={r['frame_indices'][i]:i for i in slots};media=resolver.get(item);bytes_read+=media.stat().st_size;native_read+=r['native_frames']
            if bytes_read>300_000_000 or native_read>35000:raise ValueError('Diagnostic source cap exceeded')
            pixel=hashlib.sha256();observed=[];images={};metadata=None
            for frame,t,raw,metadata in selected_frames(media,size=960):
                slot=len(observed)
                if slot>=len(r['frame_indices']) or frame!=r['frame_indices'][slot] or abs(t-r['timestamps_s'][slot])>1e-6:raise ValueError('Canonical diagnostic index/clock differs')
                observed.append(frame);pixel.update(raw)
                if frame in wanted:images[frame]=raw
            if metadata is None or observed!=r['frame_indices'] or len(metadata['native_pts_ticks'])!=r['native_frames']:raise ValueError('Full native/source sample count differs')
            sheet=Image.new('RGB',(1920,len(slots)*986),'#181818');draw=ImageDraw.Draw(sheet);rows=[]
            for row,slot in enumerate(slots):
                frame=r['frame_indices'][slot];t=r['timestamps_s'][slot];raw=images[frame];array=np.frombuffer(raw,dtype=np.uint8).reshape(960,960,3).copy()
                for column,size in enumerate([640,960]):
                    result=model.predict(array,imgsz=size,conf=.05,iou=.7,max_det=300,device='cpu',half=False,rect=False,verbose=False,save=False)[0];all_boxes=[]
                    for box,confidence,cls in zip(result.boxes.xyxy.tolist(),result.boxes.conf.tolist(),result.boxes.cls.tolist()):all_boxes.append(dict(xyxy_on_960_input=box,confidence=confidence,class_id=int(cls),class_name=model.names[int(cls)]))
                    counts={str(h):sum(d['class_id'] in VEHICLES and d['confidence']>=h for d in all_boxes) for h in [.05,.1,.25]};record=dict(video_id=vid,role='training',native_frame_index=frame,cache_observation_index=slot,timestamp_s=t,author_impact_s=impact,diagnostic_only_GT_selected=True,imgsz=size,input_bgr_sha256=hashlib.sha256(raw).hexdigest(),vehicle_counts=counts,detections=all_boxes);rows.append(record);detections.write(json.dumps(record)+'\n');detections.flush()
                    image=Image.frombytes('RGB',(960,960),raw,'raw','BGR');overlay=ImageDraw.Draw(image)
                    for d in all_boxes:
                        if d['class_id'] not in VEHICLES or d['confidence']<.1:continue
                        color='#00ff44' if d['confidence']>=.25 else '#ffbb00';overlay.rectangle(d['xyxy_on_960_input'],outline=color,width=2);x1,y1,_,_=d['xyxy_on_960_input'];overlay.text((x1,max(0.,y1-12)),d['class_name']+' '+format(d['confidence'],'.2f'),fill=color)
                    x=column*960;y=row*986;sheet.paste(image,(x,y+26));draw.text((x+5,y+3),vid+' frame='+str(frame)+' t='+format(t,'.4f')+' imgsz='+str(size)+' veh.10='+str(counts['0.1'])+'/.25='+str(counts['0.25']),fill='white')
            stream=io.BytesIO();sheet.save(stream,format='JPEG',quality=94);record=dict(video_id=vid,role='training',source=item['source'],media_sha256=item['declared_media_sha256'],model_cache_sha256=index[vid],native_frames=r['native_frames'],selected_frames=len(observed),diagnostic_frames=[r['frame_indices'][i] for i in slots],author_impact_s=impact,original_bgr_concat_sha256=r['resized_bgr_concat_sha256'],current_bgr_concat_sha256=pixel.hexdigest(),pixels_equal_original_cache=pixel.hexdigest()==r['resized_bgr_concat_sha256'],matching_scope='Full selected input pixel binding only; NOT old/new detector probability/EMA/event parity. Legacytracks onother historicalbackend remaincontext. Rawboxes/counts not truecarpair GT or collisionquality.',image_jpeg_base64=base64.b64encode(stream.getvalue()).decode('ascii'));evidence.write(json.dumps(record)+'\n');evidence.flush();summaries.append({k:v for k,v in record.items() if k!='image_jpeg_base64'})
            if len(summaries)==1:print('REAL_MP4_NATIVE_CLOCK_PIXEL_COCO_2_SIZE_RENDER_SMOKE_PASS',vid,flush=True)
            print('POINT_DETECTION_PROGRESS',len(summaries),vid,flush=True)
    ffmpeg,_=tools();build=subprocess.run([ffmpeg,'-version'],capture_output=True,text=True)
    summary=dict(status='TRAIN_POINT_DETECTION_EVIDENCE_COMPLETE_VISUAL_REVIEW_PENDING',records=summaries,training_platform='No training',compute_platform='Kaggle CPU',new_fits=0,new_labels=0,protected_media_or_features_read=0,weight_sha256=sha(weight),runtime=dict(torch=torch.__version__,ultralytics=ultralytics.__version__,numpy=np.__version__,opencv=cv2.__version__,opencv_build=cv2.getBuildInformation(),ffmpeg=build.stdout),source_bytes=bytes_read,native_frames=native_read,scope='GT-selected TRAIN diagnostic observations only. No change to original sampling/GT/cache/split/protocol; no new negative/goldpair labels. Samepixel/backend/weights resolution comparison; no old↔new/fullpipelineparity claim.')
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2));print('POINT_DETECTION_EVIDENCE_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=Path('/kaggle/input'))
    for name in ['source','manifest','development','protected','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
