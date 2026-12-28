"""Kaggle-only helpers for lossless frame pairs, fixed spatial inputs and source-balanced loss."""
from __future__ import annotations
import base64
import gzip
import hashlib
import json
from pathlib import Path


def file_sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def pair_map(current,previous,current_time,previous_time):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import torch
    if previous is None:delta=torch.zeros_like(current)
    else:
        dt=float(current_time)-float(previous_time)
        if dt<=0:raise ValueError('Noncausal feature pair')
        delta=(current-previous)/dt if dt<=.25 else torch.zeros_like(current)
    value=torch.cat([current,delta],dim=0);packed=value.to(torch.float16)
    if not torch.isfinite(packed).all():raise ValueError('Spatial feature cache overflow/nonfinite')
    return packed


def group_weights(rows):
    """Common .5positive/.25authornormal/.25reviewedBG mass, equal video inside source."""
    masses={'positive':.5,'author_normal':.25,'reviewed_background':.25};weights=[0.]*len(rows)
    if {r['group'] for r in rows}!=set(masses):raise ValueError('All three known source classes required')
    for group,mass in masses.items():
        videos=sorted({r['video_id'] for r in rows if r['group']==group})
        for video in videos:
            indices=[i for i,r in enumerate(rows) if r['group']==group and r['video_id']==video]
            for i in indices:weights[i]=mass/(len(videos)*len(indices))
    return weights


def masked_bag_logits(logits,positive,masks):
    import torch
    if logits.shape!=masks.shape or positive.shape!=(len(logits),) or masks.dtype!=torch.bool:raise ValueError('Spatial bag/mask shape differs')
    if torch.any(positive&~masks.flatten(1).any(1)):raise ValueError('Empty positive ROI; scene-only fallback must use all-true mask')
    effective=torch.where(positive[:,None,None],masks,torch.ones_like(masks));return logits.masked_fill(~effective,-float('inf')).flatten(1).amax(1)


def weighted_mil_loss(logits,positive,masks,weights):
    from torch.nn import functional as F
    bag=masked_bag_logits(logits,positive,masks);return (F.binary_cross_entropy_with_logits(bag,positive.to(logits.dtype),reduction='none')*weights).sum()


def normalize_map(value,mean,scale):
    return ((value.float()-mean[:,None,None])/scale[:,None,None]).clamp(-10,10)


def read_pack(path,expected_sha):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    from src.spatial_framepack import decode_png_bgr
    if file_sha(path)!=expected_sha:raise ValueError('Lossless framepack archive SHA differs')
    with gzip.open(path,'rt',encoding='utf-8') as f:records=[json.loads(line) for line in f]
    header=records[0]
    if header['kind']!='header' or header['schema']!='lossless_spatial_scene_framepack_v1':raise ValueError('Unexpected framepack schema')
    frames={}
    for r in records[1:]:
        if r['kind']!='frame' or r['native_frame_index'] in frames:raise ValueError('Unknown/duplicate frame payload')
        png=base64.b64decode(r['png_base64'],validate=True);frames[r['native_frame_index']]=decode_png_bgr(png,r['png_sha256'],r['raw_bgr_sha256'])
    wanted={r['native_frame_index'] for r in header['examples']}|{r['previous_native_frame_index'] for r in header['examples'] if r['previous_native_frame_index'] is not None}
    if set(frames)!=wanted:raise ValueError('Unexpected/missing supervised current/predecessor frame')
    return header,frames


def prepare_feature_bank(args,specifications,out,pilot=False):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    import torch
    from src.spatial_scene_probe import FrozenP3
    from src.cloud_media_sources import get_asset
    manifest=json.loads(args.development.read_text())['records'];lookup={r['video_id']:r for r in manifest};headers=[];seen=set();source_records=[]
    for spec in specifications:
        owner,slug=spec['kernel'].split('/');root=args.input/'notebooks'/owner/slug/'results/framepack'
        if not root.is_dir():root=args.input/slug/'results/framepack'
        summary_path=root/'summary.json'
        if file_sha(summary_path)!=spec['summary_sha256']:raise ValueError('Framepack producer summary SHA differs')
        summary=json.loads(summary_path.read_text());expected_status='SPATIAL_FRAMEPACK_PILOT_PASS' if pilot else 'SPATIAL_FRAMEPACK_SHARD_COMPLETE'
        if summary['status']!=expected_status or summary['protected_feature_or_media_reads']!=0:raise ValueError('Invalid/noncomplete framepack source')
        for key,path in [('source_manifest_sha256',args.development),('background_sha256',args.background),('regions_sha256',args.regions)]:
            if summary[key]!=file_sha(path):raise ValueError('Source point/background/region release differs')
        for row in summary['records']:
            vid=row['video_id']
            if vid in seen or vid not in lookup or row['role']!=lookup[vid]['role'] or row['source_media_sha256']!=lookup[vid]['declared_media_sha256'] or not row['pixel_binding_exact']:raise ValueError('Framepack duplicate/media/role differs')
            seen.add(vid);source_records.append(dict(root=root,row=row))
    if not pilot and seen!=set(lookup):raise ValueError('Exactly860 development videos required')
    if pilot and (len(seen)!=4 or any(lookup[v]['role']!='training' for v in seen)):raise ValueError('Readiness requires exactly4TRAIN sources')
    source_records.sort(key=lambda x:(x['row']['role'],x['row']['video_id']));rows=[]
    # Read headers first; no PNG payload is retained across videos.
    for source in source_records:
        path=source['root']/source['row']['framepack_relative_path']
        if file_sha(path)!=source['row']['framepack_sha256']:raise ValueError('Framepack bytes differ')
        with gzip.open(path,'rt') as f:header=json.loads(next(f))
        item=lookup[header['video_id']]
        if header['role']!=item['role'] or header['source']!=item['source'] or header['media_sha256']!=item['declared_media_sha256']:raise ValueError('Lossless header source differs')
        start=len(rows)
        for example in header['examples']:
            if example['video_id']!=item['video_id'] or example['role']!=item['role']:raise ValueError('Point source/role differs')
            if example['group']=='positive' and example['author_point_native_frame']!=item['point_frame']:raise ValueError('Corrected event point was moved')
            rows.append(example)
        source.update(start=start,header=header)
    counts={role:{group:sum(r['role']==role and r['group']==group for r in rows) for group in ['positive','author_normal','reviewed_background']} for role in ['training','validation']}
    if not pilot and counts!={'training':dict(positive=709,author_normal=136,reviewed_background=48),'validation':dict(positive=124,author_normal=80,reviewed_background=30)}:raise ValueError('Point matrix populations differ')
    weight=get_asset('yolov8n.pt','f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36',args.input,out);encoder=FrozenP3(weight,'cuda:0');cache_path=out/'raw_spatial_points.f16';bank=np.memmap(cache_path,mode='w+',dtype='<f2',shape=(len(rows),128,120,120));train_ids=[i for i,r in enumerate(rows) if r['role']=='training'];train_weights=group_weights([rows[i] for i in train_ids]);weight_by_index=dict(zip(train_ids,train_weights));mean=torch.zeros(128,dtype=torch.float64,device='cuda:0');second=torch.zeros_like(mean);digest=hashlib.sha256();index=0
    for source in source_records:
        header,frames=read_pack(source['root']/source['row']['framepack_relative_path'],source['row']['framepack_sha256']);features={frame:encoder(raw,960) for frame,raw in sorted(frames.items())}
        for row in header['examples']:
            current=features[row['native_frame_index']];previous=features[row['previous_native_frame_index']] if row['previous_native_frame_index'] is not None else None;packed=pair_map(current,previous,row['timestamp_s'],row['previous_timestamp_s']);value=packed.detach().cpu().numpy();bank[index]=value;digest.update(value.tobytes())
            if index in weight_by_index:
                exact=packed.to(torch.float64);w=weight_by_index[index];mean+=w*exact.mean((1,2));second+=w*exact.square().mean((1,2))
            index+=1
        bank.flush();del features,frames;print('SPATIAL_POINT_CACHE',index,len(rows),header['role'],header['video_id'],flush=True)
    if index!=len(rows):raise ValueError('Point cache row order/count differs')
    scale=(second-mean.square()).clamp_min(1e-8).sqrt();mu=mean.float().cpu().tolist();sigma=scale.float().cpu().tolist();bank.flush();del bank,encoder;torch.cuda.empty_cache()
    metadata=dict(schema='raw_f16_local_spatial_points_v1',rows=rows,shape=[len(rows),128,120,120],cache_path=str(cache_path),cache_sha256=digest.hexdigest(),mean_fp32=mu,scale_fp32=sigma,counts=counts,source_specs=specifications,source_release_hashes=dict(development=file_sha(args.development),background=file_sha(args.background),regions=file_sha(args.regions)),scope='RawF16(A,D), scaler TRAIN-only with .5/.25/.25 per-source/per-video weights. Three corrected points keep scene-only mask. Cache only/tmp; no image/GT/proposal input at deployment.')
    (out/'point_cache_metadata.json').write_text(json.dumps(metadata,indent=2));return out/'point_cache_metadata.json'
