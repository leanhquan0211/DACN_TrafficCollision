"""Paired point/window/class-balance heads on immutable Kaggle feature caches."""
from __future__ import annotations
import argparse
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import time


def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def run(args):
    from src.training_platform_guard import require_kaggle_training
    require_kaggle_training()
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':raise RuntimeError('Preserve the canonical CUBLAS setting before torch import')
    import numpy as np
    import torch
    from src.multimodal_temporal_heads import features,target,make_head,losses,pack_tensor
    from src.window_event_loss import joint_window_nll,native_pair_masks
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('Requested Kaggle GPU unavailable; never automatically fall back')
    config=json.loads(args.config.read_text());out=args.out
    if config.get('generic_confirmed_camera_correction'):
        from src.generic_study_guard import validate_generic_modes,BLOCKED_TRAIN_IDS
        validate_generic_modes(config['modes'])
        if any(r['video_id'] in BLOCKED_TRAIN_IDS for r in json.loads(args.manifest.read_text())['records']):raise ValueError('Camera-exposed source cannot enter corrected fitting')
    if config['early_stopping_start']<=20:raise ValueError('Stopping before21 is forbidden')
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True);index=json.loads(args.index.read_text());original_inputs=json.loads(args.input_hashes.read_text());records=[];arrays=[];pair_masks=[];window_masks=[];omitted=[];anchor_deltas=[]
    for item in json.loads(args.manifest.read_text())['records']:
        if item['role'] not in ['training','validation']:raise ValueError('Protected source entered fitting')
        path=args.features/(item['video_id']+'.jsonl.gz')
        if sha(path)!=index[item['video_id']]:raise ValueError('Original cache gzip SHA changed '+item['video_id'])
        with gzip.open(path,'rt',encoding='utf-8') as handle:r=json.loads(handle.read())
        if (r['schema']!='kaggle_multimodal_cleanexpert_f16_v3' or r['media_sha256']!=item['declared_media_sha256'] or r['role']!=item['role'] or r['source']!=item['source'] or not r['runtime_device'].startswith('cuda')):raise ValueError('Original feature lineage/role mismatch')
        if r['feature_producer_sha256']!=original_inputs['src/kaggle_multimodal.py'] or r['clean_expert_sha256']!='7caf2c19bb75c2d36e78d4de8886fc33e76af3819d8c488728c25e2e722c9929':raise ValueError('Frozen encoder/expert changed')
        positive=r['status']=='accepted_point';anchor=r['native_pts_s'][int(item['point_frame'])] if positive else None
        if positive:
            delta=abs(anchor-r['point_timestamp_s']);anchor_deltas.append(delta)
            if delta>1e-6:raise ValueError('Native annotated point differs from frozen metadata')
            r['point_timestamp_s']=anchor  # Derived target clock; original gzip remains read-only.
        valid,allowed=native_pair_masks(r,anchor);label=target(r)
        if positive and (label is None or not any(allowed)):
            if item['role']=='validation':raise ValueError('Validation confirmation opportunity absent; do not reduce GT denominator')
            omitted.append(dict(video_id=r['video_id'],reason='Censored point/no legal two-observation alert opportunity'));continue
        if not positive and r['status']!='accepted_author_normal_clip':raise ValueError('Unreviewed data cannot become a normal')
        arrays.append(features(r));pair_masks.append(torch.tensor(valid,device=device));window_masks.append(torch.tensor(allowed,device=device));r.pop('features_f16_b64');r['target_index']=label;records.append(r)
    train=[i for i,r in enumerate(records) if r['role']=='training'];val=[i for i,r in enumerate(records) if r['role']=='validation'];positive=[i for i in train if records[i]['target_index']>=0];normal=[i for i in train if records[i]['target_index']<0]
    if not positive or not normal:raise ValueError('Both training classes are required')
    if len(val)!=134 or sum(records[i]['target_index']>=0 for i in val)!=124:raise ValueError('Frozen validation scope changed')
    if {tuple(records[i]['source']) for i in train}&{tuple(records[i]['source']) for i in val}:raise ValueError('Source overlap')
    def moments(ids):return np.mean([arrays[i].mean(0,dtype=np.float64) for i in ids],axis=0),np.mean([(arrays[i].astype(np.float64)**2).mean(0) for i in ids],axis=0)
    pm,ps=moments(positive);nm,ns=moments(normal);mean=.5*(pm+nm);scale=np.sqrt(np.maximum(.5*(ps+ns)-mean**2,1e-8))
    tensors=[torch.from_numpy(np.clip((x-mean)/scale,-10,10).astype(np.float32)).to(device) for x in arrays];del arrays
    relative=[torch.tensor([t-r['point_timestamp_s'] for t in r['timestamps_s']],dtype=torch.float32,device=device) if r['target_index']>=0 else torch.zeros(len(r['timestamps_s']),device=device) for r in records]
    def batch(ids,rng=None):
        starts=[];lengths=[];labels=[]
        for i in ids:
            label=records[i]['target_index'];limit=label-18 if label>=0 else len(tensors[i])-18;start=rng.randint(0,max(0,limit)) if rng is not None else 0
            starts.append(start);lengths.append(len(tensors[i])-start);labels.append(label-start if label>=0 else -1)
        shape=(len(ids),max(lengths));x=torch.zeros(*shape,tensors[0].shape[-1],device=device);times=torch.zeros(shape,device=device);pairs=torch.zeros(shape,dtype=torch.bool,device=device);window=torch.zeros_like(pairs)
        for j,i in enumerate(ids):
            n=lengths[j];start=starts[j];x[j,:n]=tensors[i][start:];times[j,:n]=relative[i][start:];pairs[j,:n]=pair_masks[i][start:];window[j,:n]=window_masks[i][start:]
        pairs[:,0]=False;window[:,0]=False
        labels=torch.tensor(labels,device=device);return x,torch.tensor(lengths,device=device),labels,times,pairs,window,labels>=0,lengths
    def evaluate(model,save=False):
        pos=[];neg=[];phase_errors=[];predictions=[]
        with torch.inference_mode():
            for offset in range(0,len(val),config['batch_size']):
                ids=val[offset:offset+config['batch_size']];x,lengths,labels,times,pairs,window,is_positive,counts=batch(ids);logits,phase=model(x)
                ce=joint_window_nll(logits,pairs,window,is_positive,'none').tolist()
                for j,i in enumerate(ids):
                    (pos if records[i]['target_index']>=0 else neg).append(ce[j]);n=counts[j]
                    if phase is not None and records[i]['target_index']>=0:
                        mask=times[j,:n].abs()<=2
                        if torch.any(mask):phase_errors.append(float((phase[j,:n][mask]-times[j,:n][mask]).abs().mean()))
                    if save:predictions.append(dict(video_id=records[i]['video_id'],logits=logits[j,:n].tolist(),phase_s=phase[j,:n].tolist() if phase is not None else None))
        return .5*(float(np.mean(pos))+float(np.mean(neg))),float(np.mean(pos)),float(np.mean(neg)),float(np.mean(phase_errors)) if phase_errors else None,predictions
    jobs=[(arm,mode,seed) for arm in config['arms'] for mode in config['modes'] for seed in config['seeds']][args.shard::args.shards];results=[];started=time.monotonic()
    for arm,mode,seed in jobs:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        model=make_head(mode,config['hidden']).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay']);best=None;best_value=float('inf');best_epoch=0;stale=0
        for epoch in range(1,config['epochs']+1):
            model.train();rng=random.Random(seed*10000+epoch);order=list(positive);rng.shuffle(order);train_loss=[]
            for offset in range(0,len(order),config['batch_size']-4):
                ids=order[offset:offset+config['batch_size']-4]+rng.choices(normal,k=4);x,lengths,labels,times,pairs,window,is_positive,_=batch(ids,rng);optimizer.zero_grad();logits,phase=model(x)
                old_total,_,aux=losses(logits,phase,lengths,labels,times)
                if arm=='point_common':total=old_total
                elif arm in ['joint_window','joint_balanced']:total=joint_window_nll(logits,pairs,window,is_positive,'balanced' if arm=='joint_balanced' else 'mean')+.25*aux
                else:raise ValueError('Unknown registered arm')
                total.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();train_loss.append(float(total.detach()))
            model.eval();value,vp,vn,mae,_=evaluate(model)
            if value<best_value-1e-8:best_value=value;best_epoch=epoch;best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
            else:stale+=1
            line=dict(arm=arm,mode=mode,seed=seed,epoch=epoch,train_loss=float(np.mean(train_loss)),val_joint_window_ce=value,val_positive_window_ce=vp,val_normal_null_ce=vn,val_phase_window_mae_s=mae,best_epoch=best_epoch,stale=stale)
            with (out/'epochs.jsonl').open('a',encoding='utf-8') as handle:handle.write(json.dumps(line)+'\n')
            print('EPOCH',json.dumps(line),flush=True)
            if epoch>=config['early_stopping_start'] and stale>=config['patience']:break
        model.load_state_dict(best);model.eval();value,vp,vn,mae,predictions=evaluate(model,True);result=dict(arm=arm,mode=mode,seed=seed,epochs=epoch,best_epoch=best_epoch,val_joint_window_ce=value,val_positive_window_ce=vp,val_normal_null_ce=vn,val_phase_window_mae_s=mae);results.append(result)
        checkpoint=dict(study_arm=arm,mode=mode,seed=seed,hidden=config['hidden'],best_epoch=best_epoch,state={k:pack_tensor(v) for k,v in best.items()},scaler_mean_b64=base64.b64encode(mean.astype('<f8').tobytes()).decode('ascii'),scaler_scale_b64=base64.b64encode(scale.astype('<f8').tobytes()).decode('ascii'),scaler_dtype='<f8',config=config,source_manifest_sha256=sha(args.manifest))
        with gzip.open(out/f'{arm}__{mode}_seed{seed}.jsonl.gz','xt',encoding='utf-8') as handle:handle.write(json.dumps(checkpoint,separators=(',',':'))+'\n')
        with gzip.open(out/'validation_predictions.jsonl.gz','at',encoding='utf-8') as handle:
            for row in predictions:handle.write(json.dumps(dict(arm=arm,mode=mode,seed=seed,**row),separators=(',',':'))+'\n')
        print('RUN_COMPLETE',json.dumps(result),flush=True);del model,optimizer;torch.cuda.empty_cache()
    summary=dict(status='KAGGLE_WINDOW_OBJECTIVE_HEADS_COMPLETE',training_platform='Kaggle CPU' if device.type=='cpu' else 'Kaggle GPU',feature_extraction_platform='Original immutable Kaggle T4 cache',shard=args.shard,runs=results,train_positive_videos=len(positive),train_normal_videos=len(normal),validation_videos=len(val),omitted_common_train_positives=omitted,max_native_vs_scalar_anchor_delta_s=max(anchor_deltas,default=0.),elapsed_s=time.monotonic()-started,config_sha256=sha(args.config),source_manifest_sha256=sha(args.manifest),source_feature_index_sha256=sha(args.index),checkpoint_criterion='Common class-balanced validation joint-window event CE for ALL arms; phase auxiliary excluded from selection.',scope='Only training objective/normal event class weights vary between paired arms on the SAME explicit backend. Comparison to original GPU point-CE-selected models includes backend/checkpoint-policy changes. No new negative labels, feature extraction, test labels, or test threshold selection.')
    with (out/'summary.json').open('x',encoding='utf-8') as handle:json.dump(summary,handle,indent=2)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['features','manifest','index','config','out','input-hashes']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--device',choices=['cuda:0','cpu'],default='cuda:0')
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);run(p.parse_args())
