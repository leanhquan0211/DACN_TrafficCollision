"""Render exact cached development observations for review, never auto-label a prefix."""
from __future__ import annotations
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys


def validate_candidates(plan,development,protected):
    lookup={r['video_id']:r for r in development};held={tuple(r['source']) for r in protected};seen=set()
    for c in plan['candidates']:
        if c['video_id'] in seen:raise ValueError('Duplicate candidate video')
        seen.add(c['video_id']);r=lookup[c['video_id']]
        if c['role'] not in ['training','validation'] or c['role']!=r['role'] or c['source']!=r['source'] or c['declared_media_sha256']!=r['declared_media_sha256'] or tuple(c['source']) in held:raise ValueError('Candidate role/source/SHA crosses protected boundary')
        if c['proposed_start_s']<0 or c['proposed_end_s']>c['point_timestamp_s']-2+1e-6 or c['proposed_end_s']<=c['proposed_start_s']:raise ValueError('Invalid proposed review-only prefix')
    if plan['status']!='CANDIDATE_OBSERVATIONS_NOT_LABELS_NOT_ADMITTED':raise ValueError('Review plan must not imply labels')
    return lookup


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    from PIL import Image,ImageDraw
    from src.cloud_media_sources import MediaResolver,sha
    from src.scene_visual_features import selected_frames,tools
    import scripts.maintenance.kaggle_multimodal_pipeline as p
    plan=json.loads(args.plan.read_text());development=json.loads(args.development.read_text())['records'];protected=json.loads(args.protected.read_text())['records'];lookup=validate_candidates(plan,development,protected)
    out=args.out
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);resolver=MediaResolver(args.input,Path('/tmp/sparse_background_media_v100'));source=args.input/'notebooks/laqun0211/dacn-e4-output-republish-v087/results/full'
    if not source.exists():source=args.input/'dacn-e4-output-republish-v087/results/full'
    feature_index=json.loads((source/'development/feature_index.json').read_text());records=[];total_bytes=0;total_native=0
    units=subprocess.run([sys.executable,'-m','unittest','tests.test_sparse_background_review','tests.test_scene_visual_features','-v'],capture_output=True,text=True);(out/'unit_tests.log').write_text(units.stdout+units.stderr)
    if units.returncode:raise ValueError('Review-only source boundary/parser unit failed')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_sparse_background_review;assert 'torch' not in sys.modules;print('ISOLATED_SPARSE_REVIEW_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True);(out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise ValueError('Isolated review import failed')
    with (out/'review_evidence.jsonl').open('x') as handle:
        for c in plan['candidates']:
            item=lookup[c['video_id']];cache=source/'development/features'/(c['video_id']+'.jsonl.gz')
            if sha(cache)!=feature_index[c['video_id']]:raise ValueError('Model cache byte SHA changed')
            r=p.lines(cache)[0]
            if r['role']!=c['role'] or r['source']!=c['source'] or r['media_sha256']!=c['declared_media_sha256']:raise ValueError('Model cache candidate lineage changed')
            eligible=[i for i,t in enumerate(r['timestamps_s']) if c['proposed_start_s']-1e-9<=t<=c['proposed_end_s']+1e-9]
            if len(eligible)<plan['observations_per_video']:raise ValueError('Insufficient cached observations for preregistered review')
            selected=[eligible[int(j)] for j in np.linspace(0,len(eligible)-1,plan['observations_per_video'])];wanted={r['frame_indices'][i]:i for i in selected};media=resolver.get(item);total_bytes+=media.stat().st_size;total_native+=r['native_frames']
            if total_bytes>plan['max_batch_bytes'] or total_native>plan['max_batch_native_frames']:raise ValueError('Review batch exceeds byte/native-frame cap')
            pixel=hashlib.sha256();images={};observed=[];metadata=None
            for index,t,raw,metadata in selected_frames(media,size=960):
                slot=len(observed)
                if slot>=len(r['frame_indices']) or index!=r['frame_indices'][slot] or abs(t-r['timestamps_s'][slot])>1e-6:raise ValueError('Review/model-cache native index or clock differs')
                observed.append(index);pixel.update(raw)
                if index in wanted:
                    image=Image.frombytes('RGB',(960,960),raw,'raw','BGR');image.thumbnail((640,640));images[index]=image
            if metadata is None or observed!=r['frame_indices'] or len(metadata['native_pts_ticks'])!=r['native_frames']:raise ValueError('Native decode/sample count differs from frozen cache')
            sheet=Image.new('RGB',(1920,1324),'#161616');draw=ImageDraw.Draw(sheet);observations=[]
            for j,slot in enumerate(selected):
                frame=r['frame_indices'][slot];time=r['timestamps_s'][slot];x=j%3*640;y=j//3*662;sheet.paste(images[frame],(x,y+22));draw.text((x+4,y+3),c['video_id']+' frame '+str(frame)+' t='+str(time),fill='white');observations.append(dict(cache_observation_index=slot,native_frame_index=frame,timestamp_s=time,label=None,review_status='UNREVIEWED_NOT_A_NEGATIVE_LABEL'))
            stream=io.BytesIO();sheet.save(stream,format='JPEG',quality=94)
            record=dict(video_id=c['video_id'],role=c['role'],source=c['source'],media_sha256=c['declared_media_sha256'],model_cache_gzip_sha256=sha(cache),source_point_timestamp_s=c['point_timestamp_s'],proposed_review_interval_s=[c['proposed_start_s'],c['proposed_end_s']],observations=observations,native_frames=r['native_frames'],selected_frames=len(observed),original_model_bgr_concat_sha256=r['resized_bgr_concat_sha256'],current_review_bgr_concat_sha256=pixel.hexdigest(),review_pixels_equal_model_cache=pixel.hexdigest()==r['resized_bgr_concat_sha256'],pixel_scope='Review only, not a decoder/model probability/event parity claim. Original model cache is untouched. Labels if later accepted attach exact MP4 SHA/native index, never unseen intervals.',image_jpeg_base64=base64.b64encode(stream.getvalue()).decode('ascii'))
            handle.write(json.dumps(record)+'\n');handle.flush();records.append({k:v for k,v in record.items() if k!='image_jpeg_base64'})
            if len(records)==1:print('REAL_SOURCE_SHA_NATIVE_CLOCK_RENDER_SMOKE_PASS',c['video_id'],flush=True)
            print('SPARSE_REVIEW_RENDER_PROGRESS',len(records),c['role'],c['video_id'],flush=True)
    ffmpeg,_=tools();build=subprocess.run([ffmpeg,'-version'],capture_output=True,text=True)
    p.new_json(out/'summary.json',dict(status='REVIEW_EVIDENCE_ONLY_LABELS_PENDING_NOT_ADMITTED',records=records,video_count=len(records),candidate_observations=sum(len(r['observations']) for r in records),train_admitted=0,validation_admitted=0,new_model_fits=0,protected_media_reads=0,total_source_bytes=total_bytes,total_native_frames=total_native,platform='Kaggle CPU',ffmpeg_build=build.stdout,source_scope='Same18development candidates proposed beforev079results; source/frame identities verified. No interval/clip normal label or human-gold claim. No pretrained forward call or raw media/repo working output.'))
    print('SPARSE_REVIEW_EVIDENCE_COMPLETE',len(records),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path('/kaggle/input'));parser.add_argument('--out',type=Path,required=True)
    for name in ['plan','development','protected']:parser.add_argument('--'+name,type=Path,required=True)
    run(parser.parse_args())
