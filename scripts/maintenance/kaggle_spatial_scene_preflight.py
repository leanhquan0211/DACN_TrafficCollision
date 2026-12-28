"""Four real TRAIN clips: frozen spatial maps, partial-label gradients and resource benchmark."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import torch
    import numpy as np
    import ultralytics
    from src.cloud_media_sources import MediaResolver,sha,get_asset
    from src.scene_visual_features import selected_frames,tools
    from src.spatial_scene_probe import FrozenP3,CausalMapState,make_head,roi_mask,regional_mil_loss
    from scripts.maintenance.kaggle_native_region_review import map_author_box
    from src.research_state_codec import encode,decode
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('Requested Kaggle GPU unavailable; no automatic CPU/local fallback')
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    if ultralytics.__version__!='8.4.178':raise ValueError('Pinned Ultralytics changed')
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True);manifest=json.loads(args.manifest.read_text());items=manifest['records'];protected=json.loads(args.protected.read_text())['records'];held={tuple(i['source']) for i in protected}
    if len(items)!=4 or any(i['role']!='training' or tuple(i['source']) in held or i['video_id']=='20220620_acci-bg41' for i in items):raise ValueError('Only corrected4TRAIN sources allowed')
    units=subprocess.run([sys.executable,'-m','unittest','tests.test_spatial_scene_probe','tests.test_native_region_review','tests.test_scene_visual_features','-v'],capture_output=True,text=True);(args.out/'unit_tests.log').write_text(units.stdout+units.stderr)
    if units.returncode:raise RuntimeError('Spatial unit gates failed before actual pipeline')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_spatial_scene_preflight;import src.spatial_scene_probe;assert 'torch' not in sys.modules;print('ISOLATED_SPATIAL_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True);(args.out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise RuntimeError('Isolated spatial import failed')
    scratch=Path('/tmp/spatial_preflight_v109');scratch.mkdir();weight=get_asset('yolov8n.pt','f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36',args.input,scratch);encoder=FrozenP3(weight,args.device);resolver=MediaResolver(args.input,scratch/'media');index=json.loads((args.source/'development/feature_index.json').read_text());anchors={640:[],960:[]};boxes=[];positive=[];videos=[];summaries=[];started=time.monotonic();total_selected=0;frozen_before={k:v.detach().cpu().clone() for k,v in encoder.layers.state_dict().items()}
    def sync():
        if args.device.startswith('cuda'):torch.cuda.synchronize()
    heads={}
    for size in [640,960]:
        for policy in ['local','pooled2x2']:
            torch.manual_seed(42);heads[(size,policy)]=make_head(policy).to(args.device).eval()
    for item in items:
        vid=item['video_id'];path=args.source/'development/features'/(vid+'.jsonl.gz')
        if sha(path)!=index[vid]:raise ValueError('Original canonical feature archive differs')
        with gzip.open(path,'rt') as f:r=json.loads(f.read())
        if r['role']!='training' or r['source']!=item['source'] or r['media_sha256']!=item['declared_media_sha256']:raise ValueError('TRAIN lineage differs')
        is_positive=item['status']=='accepted_point';impact=r['native_pts_s'][int(item['point_frame'])] if is_positive else None;anchor=next(i for i,t in enumerate(r['timestamps_s']) if t+1e-9>=(impact if is_positive else 1.));wanted=r['frame_indices'][anchor];states={s:CausalMapState() for s in [640,960]};media=resolver.get(item);pixel=hashlib.sha256();observed=[];metadata=None;sync();video_start=time.monotonic();captured={}
        for frame,t,raw,metadata in selected_frames(media,size=960):
            slot=len(observed)
            if slot>=len(r['frame_indices']) or frame!=r['frame_indices'][slot] or abs(t-r['timestamps_s'][slot])>1e-6:raise ValueError('Real source index/clock differs')
            observed.append(frame);pixel.update(raw)
            for size in [640,960]:
                feature=encoder(raw,size);x,valid=states[size].step(feature,t);x=x.clamp(-10,10)
                with torch.inference_mode():
                    for policy in ['local','pooled2x2']:
                        z=heads[(size,policy)](x[None]);score=torch.sigmoid(z.amax())
                        if not torch.isfinite(score):raise ValueError('Spatial current-frame inference nonfinite')
                if frame==wanted:captured[size]=x.detach().clone()
        sync();elapsed=time.monotonic()-video_start
        if metadata is None or observed!=r['frame_indices'] or len(metadata['native_pts_ticks'])!=r['native_frames'] or pixel.hexdigest()!=r['resized_bgr_concat_sha256']:raise ValueError('Pixel/native scope changed; do not claim source parity')
        if set(captured)!={640,960}:raise ValueError('Nominated TRAIN anchor absent')
        stream=metadata['stream']
        if is_positive:
            author=item['author_metadata_row']
            if int(author['width'])!=int(stream['width']) or int(author['height'])!=int(stream['height']):raise ValueError('Author ROI coordinate basis differs')
            canonical_box=map_author_box(item['author_bbox_norm'],int(stream['width']),int(stream['height']));boxes.append([v/960 for v in canonical_box])
        else:boxes.append(None)
        for size in [640,960]:anchors[size].append(captured[size])
        positive.append(is_positive);videos.append(vid);total_selected+=len(observed);summary=dict(video_id=vid,role='training',media_sha256=item['declared_media_sha256'],native_frames=r['native_frames'],selected_observations=len(observed),elapsed_s=elapsed,selected_observations_per_second=len(observed)/elapsed,benchmark_scope='Actual fullnative decode/canonicalpixels +both640/960P3encoders+causalD+4untrainedheadforwards; no labels/qualityscore inferred. Media download/model initialization excluded.',pixels_equal_original_cache=True,nominated_anchor_native_frame=wanted)
        summaries.append(summary);print('REAL_SPATIAL_PIPELINE',json.dumps(summary),flush=True)
        if len(summaries)==1:print('FIRST_ACTUAL_MP4_PIXEL_ENCODER_SPATIAL_SMOKE_PASS',vid,flush=True)
    engine=[]
    for size in [640,960]:
        x=torch.stack(anchors[size]);labels=torch.tensor(positive,dtype=torch.bool,device=args.device);h,w=x.shape[-2:];masks=torch.stack([roi_mask(b,h,w,args.device) if b is not None else torch.zeros(h,w,dtype=torch.bool,device=args.device) for b in boxes])
        for policy in ['local','pooled2x2']:
            model=heads[(size,policy)];model.train();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);sync();start=time.monotonic()
            for _ in range(2):
                optimizer.zero_grad();z=model(x);loss=regional_mil_loss(z,labels,masks);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
                if not torch.isfinite(loss):raise ValueError('Real spatial optimizer loss nonfinite')
            sync();elapsed=time.monotonic()-start;model.eval()
            with torch.inference_mode():batch=torch.sigmoid(model(x).flatten(1).amax(1));single=torch.cat([torch.sigmoid(model(v[None]).flatten(1).amax(1)) for v in x]);delta=float((batch-single).abs().max())
            if delta>1e-5:raise ValueError('Spatial engineering batch confidence differs; never widen tolerance')
            state=decode(encode(model.state_dict()))
            if any(not torch.equal(v.detach().cpu(),state[k]) for k,v in model.state_dict().items()):raise ValueError('Spatial model state roundtrip differs')
            exported=dict(policy=policy,resolution=size,source_videos=videos,optimizer_steps=2,state=encode(model.state_dict()),scope='Engineering-only two steps on4TRAINcases; not an experimental bestmodel/qualityresult')
            with gzip.open(args.out/f'engineering_{size}_{policy}.jsonl.gz','xt') as f:f.write(json.dumps(exported,separators=(',',':'))+'\n')
            engine.append(dict(resolution=size,spatial_policy=policy,parameter_count=sum(p.numel() for p in model.parameters()),optimizer_steps=2,batch_images=4,elapsed_s=elapsed,seconds_per_batch_step=elapsed/2,loss=float(loss.detach()),max_batch_probability_delta=delta,tolerance=1e-5))
    if any(not torch.equal(v.detach().cpu(),frozen_before[k]) for k,v in encoder.layers.state_dict().items()) or any(p.grad is not None for p in encoder.layers.parameters()):raise ValueError('Frozen generic encoder changed during engineering')
    ffmpeg,_=tools();build=subprocess.run([ffmpeg,'-version'],capture_output=True,text=True);result=dict(status='SPATIAL_SCENE_PREFLIGHT_COMPLETE_NO_EXPERIMENT_FITS',compute_platform='Kaggle GPU' if args.device.startswith('cuda') else 'Kaggle CPU',device=args.device,runtime=dict(torch=torch.__version__,numpy=np.__version__,ultralytics=ultralytics.__version__,cuda_devices=torch.cuda.device_count(),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,ffmpeg=build.stdout),records=summaries,engineering_heads=engine,selected_observations=total_selected,elapsed_total_s=time.monotonic()-started,cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if args.device.startswith('cuda') else 0,cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved() if args.device.startswith('cuda') else 0,protected_feature_or_media_reads=0,new_experiment_fits=0,new_labels=0,frozen_encoder_unchanged=True,scope='Engineering resource/causality/partiallabel feasibility, notquality or fullCPU/T4/head-eventparity. Runtime includesbothresolutionsandfourrandomheads; futurefullstudy mustbudgetactualquota/cache/decode/fits/VAL/final and lock beforeprotectedreads. No wholecorpusspatialmaps exported.')
    (args.out/'summary.json').write_text(json.dumps(result,indent=2));print('SPATIAL_PREFLIGHT_COMPLETE',json.dumps(dict(platform=result['compute_platform'],elapsed_s=result['elapsed_total_s'],peak_bytes=result['cuda_peak_allocated_bytes'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('/kaggle/input'));p.add_argument('--device',choices=['cuda:0','cpu'],required=True)
    for name in ['source','manifest','protected','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
