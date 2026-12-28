"""Train matched multimodal heads on free Kaggle GPUs, sparse point/null labels."""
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


def digest(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def run(args):
    from src.training_platform_guard import require_kaggle_training
    require_kaggle_training()
    import numpy as np
    import torch
    from src.multimodal_temporal_heads import features,target,make_head,losses,pack_tensor
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    device=torch.device('cuda:0');config=json.loads(args.config.read_text());out=args.out
    if config['early_stopping_start']<=20:raise ValueError('Stop before21 forbidden')
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    records=[];arrays=[];omitted=[]
    manifest=json.loads(args.manifest.read_text())
    for item in manifest['records']:
        if item['role'] not in ['training','validation']:raise ValueError('Protected final role entered fitting')
        cache=args.features/(item['video_id']+'.jsonl.gz')
        with gzip.open(cache,'rt',encoding='utf-8') as handle:record=json.loads(handle.read())
        if record.get('schema')!='kaggle_multimodal_cleanexpert_f16_v3' or record.get('clean_expert_sha256')!='7caf2c19bb75c2d36e78d4de8886fc33e76af3819d8c488728c25e2e722c9929':raise ValueError('Feature contract/expert mismatch')
        if not record.get('runtime_device','').startswith('cuda'):raise ValueError('Do not mix CPU pilot caches into canonical GPU fitting')
        label=target(record)
        if label is None:omitted.append(dict(video_id=record['video_id'],role=record['role'],reason='No sampled observation at/after nominated point'));continue
        if record['media_sha256']!=item['declared_media_sha256']:raise ValueError('Feature media lineage mismatch')
        arrays.append(features(record));record.pop('features_f16_b64');record['target_index']=label;records.append(record)
    train=[i for i,r in enumerate(records) if r['role']=='training'];val=[i for i,r in enumerate(records) if r['role']=='validation']
    positive=[i for i in train if records[i]['target_index']>=0];normal=[i for i in train if records[i]['target_index']<0]
    if {tuple(records[i]['source']) for i in train}&{tuple(records[i]['source']) for i in val}:raise ValueError('Source overlap')
    # Class-balanced, video-balanced train-only moments. Never touch val/test moments.
    def moments(ids):
        return np.mean([arrays[i].mean(0,dtype=np.float64) for i in ids],axis=0),np.mean([(arrays[i].astype(np.float64)**2).mean(0) for i in ids],axis=0)
    pm,ps=moments(positive);nm,ns=moments(normal);mean=(pm+nm)*.5;scale=np.sqrt(np.maximum((ps+ns)*.5-mean**2,1e-8))
    tensors=[torch.from_numpy(np.clip((x-mean)/scale,-10,10).astype(np.float32)).to(device) for x in arrays];del arrays
    relative=[torch.tensor([t-r['point_timestamp_s'] for t in r['timestamps_s']],device=device,dtype=torch.float32) if r['target_index']>=0 else torch.zeros(len(r['timestamps_s']),device=device) for r in records]
    def batch(ids,rng=None):
        starts=[];lengths=[];labels=[]
        for i in ids:
            label=records[i]['target_index'];limit=label-18 if label>=0 else len(tensors[i])-18
            start=rng.randint(0,max(0,limit)) if rng is not None else 0
            starts.append(start);lengths.append(len(tensors[i])-start);labels.append(label-start if label>=0 else -1)
        x=torch.zeros(len(ids),max(lengths),tensors[0].shape[-1],device=device);times=torch.zeros(len(ids),max(lengths),device=device)
        for j,i in enumerate(ids):x[j,:lengths[j]]=tensors[i][starts[j]:];times[j,:lengths[j]]=relative[i][starts[j]:]
        return x,torch.tensor(lengths,device=device),torch.tensor(labels,device=device),times
    def evaluate(model,save=False):
        pos=[];neg=[];phase_error=[];predictions=[]
        with torch.inference_mode():
            for offset in range(0,len(val),config['batch_size']):
                ids=val[offset:offset+config['batch_size']];x,lengths,labels,times=batch(ids);logits,phase=model(x)
                for j,i in enumerate(ids):
                    _,ce,_=losses(logits[j:j+1],None,lengths[j:j+1],labels[j:j+1],times[j:j+1]);value=float(ce)
                    (pos if records[i]['target_index']>=0 else neg).append(value)
                    if phase is not None and records[i]['target_index']>=0:
                        mask=times[j,:lengths[j]].abs()<=2
                        if torch.any(mask):phase_error.append(float((phase[j,:lengths[j]][mask]-times[j,:lengths[j]][mask]).abs().mean()))
                    if save:predictions.append(dict(video_id=records[i]['video_id'],logits=logits[j,:lengths[j]].tolist(),phase_s=phase[j,:lengths[j]].tolist() if phase is not None else None))
        return .5*(float(np.mean(pos))+float(np.mean(neg))),float(np.mean(pos)),float(np.mean(neg)),float(np.mean(phase_error)) if phase_error else None,predictions
    modes=config['modes'][args.shard::args.shards];results=[];started=time.monotonic()
    for mode in modes:
        for seed in config['seeds']:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            model=make_head(mode,config['hidden']).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
            best=None;best_value=float('inf');best_epoch=0;stale=0
            for epoch in range(1,config['epochs']+1):
                model.train();rng=random.Random(seed*10000+epoch);order=list(positive);rng.shuffle(order);train_loss=[]
                for offset in range(0,len(order),config['batch_size']-4):
                    ids=order[offset:offset+config['batch_size']-4]+rng.choices(normal,k=4);x,lengths,labels,times=batch(ids,rng)
                    optimizer.zero_grad();logits,phase=model(x);total,ce,aux=losses(logits,phase,lengths,labels,times)
                    total.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();train_loss.append(float(total.detach()))
                model.eval();value,vp,vn,mae,_=evaluate(model)
                if value<best_value-1e-8:
                    best_value=value;best_epoch=epoch;best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
                else:stale+=1
                line=dict(mode=mode,seed=seed,epoch=epoch,train_loss=float(np.mean(train_loss)),val_event_ce=value,val_point_ce=vp,val_normal_null_ce=vn,val_phase_window_mae_s=mae,best_epoch=best_epoch,stale=stale)
                with (out/'epochs.jsonl').open('a',encoding='utf-8') as handle:handle.write(json.dumps(line)+'\n')
                print('EPOCH',json.dumps(line),flush=True)
                if epoch>=config['early_stopping_start'] and stale>=config['patience']:break
            model.load_state_dict(best);model.eval();value,vp,vn,mae,predictions=evaluate(model,True)
            run=dict(mode=mode,seed=seed,epochs=epoch,best_epoch=best_epoch,val_event_ce=value,val_point_ce=vp,val_normal_null_ce=vn,val_phase_window_mae_s=mae)
            results.append(run)
            checkpoint=dict(mode=mode,seed=seed,hidden=config['hidden'],best_epoch=best_epoch,state={k:pack_tensor(v) for k,v in best.items()},
                scaler_mean_b64=base64.b64encode(mean.astype('<f8').tobytes()).decode('ascii'),scaler_scale_b64=base64.b64encode(scale.astype('<f8').tobytes()).decode('ascii'),scaler_dtype='<f8',config=config,source_manifest_sha256=digest(args.manifest))
            with gzip.open(out/f'{mode}_seed{seed}.jsonl.gz','xt',encoding='utf-8') as handle:handle.write(json.dumps(checkpoint,separators=(',',':'))+'\n')
            with gzip.open(out/'validation_predictions.jsonl.gz','at',encoding='utf-8') as handle:
                for prediction in predictions:handle.write(json.dumps(dict(mode=mode,seed=seed,**prediction),separators=(',',':'))+'\n')
            print('RUN_COMPLETE',json.dumps(run),flush=True)
            del model,optimizer;torch.cuda.empty_cache()
    summary=dict(status='KAGGLE_MULTIMODAL_HEADS_COMPLETE',shard=args.shard,runs=results,training_platform='Kaggle GPU',visible_device=os.environ.get('CUDA_VISIBLE_DEVICES'),gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
        train_positive_videos=len(positive),train_normal_videos=len(normal),validation_videos=len(val),omitted_censored_positives=omitted,elapsed_s=time.monotonic()-started,
        manifest_sha256=digest(args.manifest),config_sha256=digest(args.config),source_clean_generic_and_B0control_only=True,
        notes='Point/null categorical event loss; no dense collision-background labels. fusion_phase_gru additionally predicts clipped signed time relative to nominated point, not collision presence. Normal clips have no phase target. Checkpoints selected by common validationeventCE, not test or phase target alone.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--features',type=Path,required=True);parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1);run(parser.parse_args())
