"""Prospective generic-only 2x2 sparse-background study, exclusively on Kaggle CPU."""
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
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,'xt',encoding='utf-8') as f:f.write(json.dumps(value,separators=(',',':'))+'\n')


def load_data(args,smoke=False):
    from src.training_platform_guard import require_kaggle_training
    require_kaggle_training()
    import numpy as np
    import torch
    from src.masked_generic_event import features,bind_background
    from src.multimodal_temporal_heads import target
    from src.window_event_loss import native_pair_masks
    manifest=json.loads(args.manifest.read_text());index=json.loads(args.index.read_text());inputs=json.loads(args.input_hashes.read_text());bg=json.loads(args.background.read_text())
    if bg['schema']!='source_matched_background_observations_v1':raise ValueError('Unknown sparse annotation schema')
    annotations=bg['records'];byvideo={}
    for a in annotations:byvideo.setdefault(a['video_id'],[]).append(a)
    if len(annotations)!=78 or sum(a['role']=='training' for a in annotations)!=48 or sum(a['role']=='validation' for a in annotations)!=30:raise ValueError('Sparse review release changed')
    items=manifest['records']
    if len(items)!=860 or any(i['role'] not in ['training','validation'] or i['video_id']=='20220620_acci-bg41' for i in items):raise ValueError('Corrected development scope changed')
    train_sources={tuple(i['source']) for i in items if i['role']=='training'};val_sources={tuple(i['source']) for i in items if i['role']=='validation'}
    if train_sources&val_sources:raise ValueError('Train/validation source overlap')
    protected=json.loads(Path('protected_sources.json').read_text())['records']
    if (train_sources|val_sources)&{tuple(i['source']) for i in protected} or {i['declared_media_sha256'] for i in items}&{i['media_sha256'] for i in protected}:raise ValueError('Development/protected source or media overlap')
    if not set(byvideo)<={i['video_id'] for i in items}:raise ValueError('Sparse annotation outside development')
    if smoke:
        picked=[i for i in items if i['role']=='training' and i['video_id'] in byvideo][:3]
        picked += [i for i in items if i['role']=='training' and i['status']=='accepted_author_normal_clip'][:1]
        if len(picked)!=4:raise ValueError('Four TRAIN-only smoke videos unavailable')
        items=picked
    records=[];arrays=[];pairs=[];windows=[];background=[]
    for item in items:
        path=args.features/(item['video_id']+'.jsonl.gz');digest=sha(path)
        if digest!=index[item['video_id']]:raise ValueError('Immutable cache gzip SHA changed')
        with gzip.open(path,'rt',encoding='utf-8') as f:r=json.loads(f.read())
        if (r['schema']!='kaggle_multimodal_cleanexpert_f16_v3' or r['media_sha256']!=item['declared_media_sha256'] or r['role']!=item['role'] or r['source']!=item['source'] or not r['runtime_device'].startswith('cuda') or r['feature_producer_sha256']!=inputs['src/kaggle_multimodal.py']):raise ValueError('Frozen cache lineage mismatch')
        positive=r['status']=='accepted_point'
        if not positive and r['status']!='accepted_author_normal_clip':raise ValueError('Unknown clip cannot become negative')
        anchor=r['native_pts_s'][int(item['point_frame'])] if positive else None
        if positive and abs(anchor-r['point_timestamp_s'])>1e-6:raise ValueError('Native impact GT changed')
        if positive:r['point_timestamp_s']=anchor
        valid,allowed=native_pair_masks(r,anchor);label=target(r)
        if positive and (label is None or not any(allowed)):raise ValueError('Censored positive: stop instead of reducing population')
        b=bind_background(r,item,byvideo.get(item['video_id'],[]),digest)
        arrays.append(features(r));pairs.append(torch.tensor(valid));windows.append(torch.tensor(allowed));background.append(b)
        r.pop('features_f16_b64');r['target_index']=label;records.append(r)
    train=[i for i,r in enumerate(records) if r['role']=='training'];val=[i for i,r in enumerate(records) if r['role']=='validation'];positive=[i for i in train if records[i]['target_index']>=0];normal=[i for i in train if records[i]['target_index']<0];bgpositive=[i for i in positive if background[i]]
    if not smoke and (len(positive),len(normal),len(val),sum(records[i]['target_index']>=0 for i in val))!=(709,17,134,124):raise ValueError('Frozen populations differ')
    if not smoke and (sum(len(background[i]) for i in train),sum(len(background[i]) for i in val))!=(48,30):raise ValueError('Sparse observations missing')
    def moments(ids):return np.mean([arrays[i].mean(0,dtype=np.float64) for i in ids],axis=0),np.mean([(arrays[i].astype(np.float64)**2).mean(0) for i in ids],axis=0)
    pm,ps=moments(positive);nm,ns=moments(normal);mean=.5*(pm+nm);scale=np.sqrt(np.maximum(.5*(ps+ns)-mean**2,1e-8))
    tensors=[torch.from_numpy(np.clip((a-mean)/scale,-10,10).astype(np.float32)) for a in arrays]
    def batch(ids,rng=None):
        starts=[];labels=[];lengths=[]
        for i in ids:
            label=records[i]['target_index'];limit=label-18 if label>=0 else len(tensors[i])-18
            if background[i]:limit=min(limit,max(background[i])-18)
            start=rng.randint(0,max(0,limit)) if rng else 0
            starts.append(start);labels.append(label-start if label>=0 else -1);lengths.append(len(tensors[i])-start)
        shape=(len(ids),max(lengths));x=torch.zeros(*shape,5632);pair=torch.zeros(shape,dtype=torch.bool);window=torch.zeros_like(pair);bgmask=torch.zeros_like(pair)
        for j,i in enumerate(ids):
            start=starts[j];n=lengths[j];x[j,:n]=tensors[i][start:];pair[j,:n]=pairs[i][start:];window[j,:n]=windows[i][start:]
            for k in background[i]:
                if k>=start:bgmask[j,k-start]=True
        pair[:,0]=False;window[:,0]=False
        return x,torch.tensor(labels),pair,window,bgmask,lengths
    return dict(records=records,train=train,val=val,positive=positive,normal=normal,bgpositive=bgpositive,batch=batch,mean=mean,scale=scale,background=background)


def run(args):
    from src.training_platform_guard import require_kaggle_training
    require_kaggle_training()
    import numpy as np
    import torch
    from src.masked_generic_event import make_head,confidence_losses
    from src.window_event_loss import joint_window_nll
    from src.research_state_codec import encode
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    config=json.loads(args.config.read_text());condition=next(c for c in config['conditions'] if c['id']==args.condition)
    if config['early_stopping_start']<=20 or config['batch_size']!=32:raise ValueError('Registered recipe changed')
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True);data=load_data(args);results=[];started=time.monotonic()
    def evaluate(model,save_predictions=False):
        positives=[];normals=[];anchors=[];bgrows=[];predictions=[]
        with torch.inference_mode():
            for offset in range(0,len(data['val']),32):
                ids=data['val'][offset:offset+32];x,labels,pairs,windows,bg,lengths=data['batch'](ids);z=model(x);ce=joint_window_nll(z,pairs,windows,labels>=0,'none')
                for j,i in enumerate(ids):
                    (positives if labels[j]>=0 else normals).append(float(ce[j]))
                    p,b=confidence_losses(z[j:j+1],labels[j:j+1],bg[j:j+1])
                    if labels[j]>=0:anchors.append(float(p))
                    if bg[j].any():bgrows.append(float(b))
                    if save_predictions:predictions.append(dict(video_id=data['records'][i]['video_id'],logits=z[j,:lengths[j]].tolist(),phase_s=None))
        joint=.5*(float(np.mean(positives))+float(np.mean(normals)));pc=float(np.mean(anchors));bc=float(np.mean(bgrows))
        return joint+.5*pc+.5*bc,dict(val_joint=joint,val_positive_bce=pc,val_background_bce=bc),predictions
    for seed in config['seeds'][args.shard::args.shards]:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        model=make_head(condition['mask']);optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay']);best=None;best_value=float('inf');best_epoch=0;stale=0
        for epoch in range(1,config['epochs']+1):
            model.train();rng=random.Random(seed*10000+epoch);order=list(data['positive']);rng.shuffle(order);losses=[]
            for offset in range(0,len(order),27):
                ids=order[offset:offset+27]+rng.choices(data['bgpositive'],k=1)+rng.choices(data['normal'],k=4)
                x,labels,pairs,windows,bg,lengths=data['batch'](ids,rng);optimizer.zero_grad(set_to_none=True);z=model(x);p,b=confidence_losses(z,labels,bg)
                loss=joint_window_nll(z,pairs,windows,labels>=0,'balanced')+.5*p+.5*condition['background_weight']*b
                if not torch.isfinite(loss):raise ValueError('Nonfinite training objective')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step();losses.append(float(loss.detach()))
            model.eval();value,metrics,_=evaluate(model)
            if value<best_value-1e-8:best_value=value;best_epoch=epoch;stale=0;best={k:v.detach().clone() for k,v in model.state_dict().items()}
            else:stale+=1
            line=dict(condition=args.condition,seed=seed,epoch=epoch,train_loss=float(np.mean(losses)),val_criterion=value,**metrics,best_epoch=best_epoch,stale=stale)
            with (args.out/'epochs.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(line)+'\n')
            print('EPOCH',json.dumps(line),flush=True)
            stop=epoch>=config['early_stopping_start'] and stale>=config['patience']
            if epoch==1 or epoch%5==0 or stop or epoch==config['epochs']:
                recovery=dict(schema='masked_generic_full_recovery_v1',condition=condition,seed=seed,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),best_model=best,best_value=best_value,best_epoch=best_epoch,stale=stale,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),ema=None,source_manifest_sha256=sha(args.manifest),background_sha256=sha(args.background),config_sha256=sha(args.config),feature_code_sha256=sha(Path('src/masked_generic_event.py')),scaler_mean=data['mean'],scaler_scale=data['scale'],config=config)
                save(args.out/'recovery'/f'{args.condition}_seed{seed}'/f'epoch{epoch:03d}.jsonl.gz',encode(recovery))
            if stop:break
        model.load_state_dict(best);model.eval();value,metrics,predictions=evaluate(model,True)
        checkpoint=dict(schema='masked_generic_head_v1',condition=args.condition,mask=condition['mask'],background_weight=condition['background_weight'],mode=args.condition,seed=seed,hidden=64,state=encode(best),scaler_mean_b64=base64.b64encode(data['mean'].astype('<f8').tobytes()).decode('ascii'),scaler_scale_b64=base64.b64encode(data['scale'].astype('<f8').tobytes()).decode('ascii'),config=config,source_manifest_sha256=sha(args.manifest),background_sha256=sha(args.background),best_epoch=best_epoch,epochs=epoch)
        save(args.out/f'{args.condition}_seed{seed}.jsonl.gz',checkpoint)
        with gzip.open(args.out/'validation_predictions.jsonl.gz','at',encoding='utf-8') as f:
            for r in predictions:f.write(json.dumps(dict(condition=args.condition,seed=seed,**r))+'\n')
        result=dict(condition=args.condition,seed=seed,epochs=epoch,best_epoch=best_epoch,val_criterion=value,**metrics);results.append(result);print('RUN_COMPLETE',json.dumps(result),flush=True)
    summary=dict(status='MASKED_GENERIC_3_SEED_TRAINING_COMPLETE',training_platform='Kaggle CPU',runs=results,elapsed_s=time.monotonic()-started,source_manifest_sha256=sha(args.manifest),background_sha256=sha(args.background),config_sha256=sha(args.config),train_positive_videos=709,train_normal_videos=17,validation_videos=134,reviewed_train_background_observations=48,reviewed_val_background_observations=30,protected_feature_reads=0,scope='Fresh generic-only models. Sparse assistant-reviewed exact observations, not human gold. Original T4 features; current training CPU. No event threshold fitting or protected feature reads in producer. Full recovery states preserve optimizer/best stopper/RNG; no cross-platform bitwise resume claim.')
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2));print('TRAINING_COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['features','manifest','index','input-hashes','background','config','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--condition',required=True);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);run(p.parse_args())
