"""TRAIN native author-region temporal evidence, no inference/fitting or new labels."""
from __future__ import annotations
import argparse
import base64
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys


def map_author_box(box,width,height,size=960):
    if len(box)!=4 or any(not math.isfinite(v) or not 0<=v<=1 for v in box) or box[0]>=box[2] or box[1]>=box[3]:raise ValueError('Invalid author normalized box')
    factor=min(size/width,size/height);w=width*factor;h=height*factor
    if abs(w-round(w))>1e-6 or abs(h-round(h))>1e-6:raise ValueError('Nonintegral aspect fit needs explicit decoder geometry verification')
    x=(size-w)/2;y=(size-h)/2
    return [x+box[0]*w,y+box[1]*h,x+box[2]*w,y+box[3]*h]


def crop_bounds(box,size=960):
    cx=(box[0]+box[2])/2;cy=(box[1]+box[3])/2;w=min(size,max(128.,4*(box[2]-box[0])));h=min(size,max(128.,4*(box[3]-box[1])));x=max(0.,min(size-w,cx-w/2));y=max(0.,min(size-h,cy-h/2));return [math.floor(x),math.floor(y),math.ceil(x+w),math.ceil(y+h)]


def frame_targets(native,point):
    if not 0<=point<len(native):raise ValueError('Author point outside native frames')
    times=[native[point]+d for d in [-1.,-.75,-.5,-.25,0.,.25,.5,.75,1.]];return [min(range(len(native)),key=lambda i:(abs(native[i]-t),i)) if native[0]<=t<=native[-1] else None for t in times]


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    from PIL import Image,ImageDraw
    from src.cloud_media_sources import MediaResolver,sha
    from src.scene_visual_features import selected_frames,tools
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True);manifest=json.loads(args.manifest.read_text());items=manifest['records'];protected=json.loads(args.protected.read_text())['records'];held={tuple(i['source']) for i in protected};index=json.loads((args.source/'development/feature_index.json').read_text())
    if len(items)!=2 or any(i['role']!='training' or tuple(i['source']) in held for i in items):raise ValueError('Only2 nominated TRAIN cases allowed')
    unit=subprocess.run([sys.executable,'-m','unittest','tests.test_native_region_review','tests.test_scene_visual_features','-v'],capture_output=True,text=True);(args.out/'unit_tests.log').write_text(unit.stdout+unit.stderr)
    if unit.returncode:raise RuntimeError('Native region geometry/parser units failed')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_native_region_review;assert 'torch' not in sys.modules;print('ISOLATED_NATIVE_REGION_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True);(args.out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise RuntimeError('Isolated region import failed')
    resolver=MediaResolver(args.input,Path('/tmp/native_region_review_media_v108'));records=[]
    with (args.out/'evidence.jsonl').open('x') as evidence:
        for item in items:
            vid=item['video_id'];path=args.source/'development/features'/(vid+'.jsonl.gz')
            if sha(path)!=index[vid]:raise ValueError('Canonical cache SHA changed')
            with gzip.open(path,'rt') as f:r=json.loads(f.read())
            if r['role']!='training' or r['source']!=item['source'] or r['media_sha256']!=item['declared_media_sha256']:raise ValueError('Native region source differs')
            native=r['native_pts_s'];point=int(item['point_frame']);targets=frame_targets(native,point);wanted={i for i in targets if i is not None};images={};frozen=set(r['frame_indices']);intersection=[];pixel=hashlib.sha256();observed=[];metadata=None;media=resolver.get(item)
            for frame,t,raw,metadata in selected_frames(media,size=960,interval_s=.02):
                if frame!=len(observed) or frame>=len(native) or abs(t-native[frame])>1e-6:raise ValueError('Diagnostic .02 cadence did not expose every native frame/clock for this source')
                observed.append(frame)
                if frame in frozen:intersection.append(frame);pixel.update(raw)
                if frame in wanted:images[frame]=Image.frombytes('RGB',(960,960),raw,'raw','BGR')
            if metadata is None or len(observed)!=r['native_frames'] or intersection!=r['frame_indices']:raise ValueError('Native/intersection observation scope differs')
            if pixel.hexdigest()!=r['resized_bgr_concat_sha256']:
                (args.out/'pixel_binding_difference.json').write_text(json.dumps(dict(video_id=vid,expected=r['resized_bgr_concat_sha256'],observed=pixel.hexdigest())));raise ValueError('All-native vsfrozen selection pixels differ; investigate before claiming binding')
            stream=metadata['stream'];author=item['author_metadata_row'];width=int(author['width']);height=int(author['height'])
            if int(stream['width'])!=width or int(stream['height'])!=height:raise ValueError('Actual source dimensions differ from author ROI coordinate basis')
            box=map_author_box(item['author_bbox_norm'],width,height);bounds=crop_bounds(box);sheet=Image.new('RGB',(1920,1986),'#181818');draw=ImageDraw.Draw(sheet);timeline=[]
            for j,frame in enumerate(targets):
                x=j%3*640;y=j//3*662
                if frame is None:draw.text((x+4,y+3),'Requested time outside source; no image inserted',fill='white');continue
                image=images[frame].copy();overlay=ImageDraw.Draw(image);overlay.rectangle(box,outline='#00bfff',width=1);crop=image.crop(bounds);crop=crop.resize((640,640),Image.Resampling.BICUBIC);sheet.paste(crop,(x,y+22));delta=native[frame]-native[point];draw.text((x+4,y+3),'frame '+str(frame)+' t='+format(native[frame],'.4f')+' dt='+format(delta,'+.4f')+' view upsample only',fill='white');timeline.append(dict(native_frame_index=frame,timestamp_s=native[frame],offset_from_author_point_s=delta))
            overview=images[point].copy();ImageDraw.Draw(overview).rectangle(box,outline='#00bfff',width=2);a=io.BytesIO();b=io.BytesIO();overview.save(a,format='JPEG',quality=96);sheet.save(b,format='JPEG',quality=96)
            record=dict(video_id=vid,role='training',source=item['source'],media_sha256=item['declared_media_sha256'],source_metadata_csv_sha256=manifest['source_metadata_csv_sha256'],author_metadata_row=author,author_point_native_frame=point,author_point_native_pts_s=native[point],author_box_on_960=box,context_crop_xyxy=bounds,context_native_crop_pixels=[bounds[2]-bounds[0],bounds[3]-bounds[1]],box_pixel_footprints={str(size):[(box[2]-box[0])*size/960,(box[3]-box[1])*size/960] for size in [960,640,112]},timeline=timeline,decoded_native_frames=len(observed),frozen_selected_pixel_binding=True,overview_jpeg_base64=base64.b64encode(a.getvalue()).decode('ascii'),timeline_jpeg_base64=base64.b64encode(b.getvalue()).decode('ascii'),scope='Author region at point is a static viewing marker at other times, NOT newbox annotation. Bicubic crop magnification adds no source detail. DiagnosticGT-selectedTRAINframes only; originalsampler/GT/labels/splits unchanged, nofirstcontactgold claim.')
            evidence.write(json.dumps(record)+'\n');evidence.flush();records.append({k:v for k,v in record.items() if not k.endswith('_base64')});print('NATIVE_REGION_REVIEW_PROGRESS',len(records),vid,flush=True)
    ffmpeg,_=tools();build=subprocess.run([ffmpeg,'-version'],capture_output=True,text=True);summary=dict(status='NATIVE_REGION_EVIDENCE_COMPLETE_REVIEW_PENDING',records=records,compute_platform='Kaggle CPU',new_model_fits=0,new_labels=0,protected_reads=0,ffmpeg_build=build.stdout)
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2));print('NATIVE_REGION_EVIDENCE_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('/kaggle/input'))
    for name in ['source','manifest','protected','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
