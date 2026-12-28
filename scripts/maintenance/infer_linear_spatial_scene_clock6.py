"""Canonical complete-prefix local spatial inference, Kaggle CUDA only, no GT crops."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import torch
    from src.linear_spatial_probe import make_head
    from src.spatial_scene_probe import FrozenP3,CausalMapState
    from src.local_spatial_training import file_sha,normalize_map
    from src.research_state_codec import decode
    from src.cloud_media_sources import MediaResolver,get_asset
    from src.scene_visual_features import selected_frames
    if not torch.cuda.is_available():raise RuntimeError('Registered spatial inference requires Kaggle CUDA, no silent CPU/local fallback')
    torch.cuda.set_device(args.device);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True);device=torch.device(args.device)
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    if args.phase=='final':
        if args.lock is None:raise ValueError('Final inference requires validation lock')
        lock=json.loads(args.lock.read_text())
        if lock['status']!='LOCKED_BEFORE_FINAL_MEDIA_READ' or lock['test_feature_reads_for_selection']!=0:raise ValueError('Invalid final lock')
    checkpoints=[]
    for path in args.checkpoints:
        with gzip.open(path,'rt') as f:checkpoints.append(json.loads(f.read()))
    engineering=args.phase=='benchmark';schema='engineering_linear_spatial_head_v1' if engineering else 'linear_spatial_scene_head_v1'
    if len(checkpoints)!=3 or {c['seed'] for c in checkpoints}!={42,123,2026} or any(c['schema']!=schema or c['resolution']!=960 or c['spatial_policy']!='local' or (c['epochs']!=0 if engineering else c['epochs']<21) for c in checkpoints):raise ValueError('Exactly3 correct-phase canonical linear960 heads required; engineering states never masquerade as completed models')
    checkpoints.sort(key=lambda c:c['seed']);reference=checkpoints[0]
    if any(c['mean_fp32']!=reference['mean_fp32'] or c['scale_fp32']!=reference['scale_fp32'] or c['source_release_hashes']!=reference['source_release_hashes'] for c in checkpoints):raise ValueError('Ensemble data/scaler differs')
    models=[]
    for c in checkpoints:
        m=make_head('local').to(device).eval();m.load_state_dict(decode(c['state']));m.requires_grad_(False);models.append(m)
    mean=torch.tensor(reference['mean_fp32'],device=device);scale=torch.tensor(reference['scale_fp32'],device=device)
    if mean.shape!=(128,) or scale.shape!=(128,) or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or torch.any(scale<=0):raise ValueError('Invalid TRAIN-only normalization')
    scratch=Path('/tmp/linear_spatial_inference')/(args.phase+'_'+str(args.shard));scratch.mkdir(parents=True);weight=get_asset('yolov8n.pt','f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36',args.input,scratch);encoder=FrozenP3(weight,str(device));resolver=MediaResolver(args.input,scratch/'media');items=json.loads(args.manifest.read_text())['records'];expected_role='training' if engineering else 'validation' if args.phase=='validation' else 'protected_final'
    if engineering and len(items)!=4:raise ValueError('Engineering timing restricted to4TRAIN scenes')
    if any(i['role']!=expected_role for i in items):raise ValueError('Inference role/phase boundary crossed')
    original_index=json.loads(args.feature_index.read_text());records=[];scores=args.out/'scores';scores.mkdir();started=time.monotonic()
    for item in items[args.shard::args.shards]:
        if time.time()>args.deadline-90:
            (args.out/'budget_stop.json').write_text(json.dumps(dict(status='INFERENCE_STOPPED_BEFORE_RESOURCE_DEADLINE',phase=args.phase,completed=records,next_video=item['video_id'])));return
        vid=item['video_id'];source=args.features/(vid+'.jsonl.gz')
        if file_sha(source)!=original_index[vid]:raise ValueError('Original canonical metadata archive SHA differs')
        with gzip.open(source,'rt') as f:r=json.loads(f.read())
        if r['role']!=expected_role or r['source']!=item['source'] or r['media_sha256']!=item['declared_media_sha256']:raise ValueError('Inference source/media differs')
        media=resolver.get(item);state=CausalMapState();pixel=hashlib.sha256();observed=[];rows=[];metadata=None;start=time.monotonic()
        with torch.inference_mode():
            for frame,t,raw,metadata in selected_frames(media,size=960):
                slot=len(observed)
                if slot>=len(r['frame_indices']) or frame!=r['frame_indices'][slot] or abs(t-r['timestamps_s'][slot])>1e-6:raise ValueError('Whole-prefix native sample/index differs')
                observed.append(frame);pixel.update(raw);a=encoder(raw,960);feature_t=round(t,6)
                if feature_t!=r['timestamps_s'][slot]:raise ValueError('Frozen training feature-clock policy changed')
                value,valid=state.step(a,feature_t);packed=value.to(torch.float16)
                if not torch.isfinite(packed).all():raise ValueError('Runtime F16 feature overflow/nonfinite')
                x=normalize_map(packed,mean,scale)[None];probabilities=[];peaks=[]
                for model in models:
                    z=model(x)[0];flat=z.flatten();peak=int(flat.argmax());probability=float(torch.sigmoid(flat[peak]));probabilities.append(probability);peaks.append([(peak%120+.5)/120,(peak//120+.5)/120])
                rows.append(dict(frame_index=frame,timestamp_s=t,feature_timestamp_s=feature_t,seed_probabilities=probabilities,mean_probability=sum(probabilities)/3,peak_canvas_xy=peaks,derivative_valid=valid))
        if metadata is None or observed!=r['frame_indices'] or len(metadata['native_pts_ticks'])!=r['native_frames'] or pixel.hexdigest()!=r['resized_bgr_concat_sha256']:raise ValueError('Full inference pixel/native scope differs; no partial score accepted')
        path=scores/(vid+'.jsonl.gz')
        with gzip.open(path,'xt') as f:
            f.write(json.dumps(dict(kind='header',video_id=vid,role=expected_role,media_sha256=item['declared_media_sha256'],source_canonical_archive_sha256=original_index[vid],selected_bgr_concat_sha256=pixel.hexdigest(),seeds=[42,123,2026],model_schema=schema,engineering_only=engineering,input='Wholeframe, no GT/ROI/proposal/camera/sourceID supplied to model',feature_clock_policy='round(nativePTS,6); native timestamp_s andGT untouched',precision='FrozenP3FP32 → (A,D)F16roundtrip → TRAINscalerFP32 → headFP32'))+'\n')
            for row in rows:f.write(json.dumps(row,separators=(',',':'))+'\n')
        record=dict(video_id=vid,relative_path=path.relative_to(args.out).as_posix(),sha256=file_sha(path),observations=len(rows),elapsed_s=time.monotonic()-start,source_canonical_archive_sha256=original_index[vid],pixel_binding_exact=True);records.append(record)
        with (args.out/'completed.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        print('LINEAR_SPATIAL_INFERENCE',json.dumps(dict(phase=args.phase,shard=args.shard,complete=len(records),video_id=vid,observations=len(rows),elapsed_s=record['elapsed_s'])),flush=True)
    summary=dict(status='LINEAR_SPATIAL_INFERENCE_SHARD_COMPLETE',phase=args.phase,shard=args.shard,device=str(device),records=records,elapsed_s=time.monotonic()-started,checkpoints_sha256={p.name:file_sha(p) for p in args.checkpoints},training_platform='Kaggle CUDA Tesla T4',scope='Complete native0.125minimumspacing prefixes; no GTwindow restriction/noartificialeventcap. No qualityscore/thresholdselection in this worker.');(args.out/'summary.json').write_text(json.dumps(summary,indent=2));print('LINEAR_SPATIAL_INFERENCE_COMPLETE',json.dumps(dict(phase=args.phase,shard=args.shard,videos=len(records))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('/kaggle/input'));p.add_argument('--device',required=True);p.add_argument('--phase',choices=['benchmark','validation','final'],required=True);p.add_argument('--deadline',type=float,required=True);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--lock',type=Path);p.add_argument('--checkpoints',type=Path,nargs='+',required=True)
    for name in ['manifest','features','feature-index','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
