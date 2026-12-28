"""Kaggle-only visual scene-point/null learning with matched causal controls."""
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


def run(data,config_path,out):
    from src.training_platform_guard import require_kaggle_training
    require_kaggle_training()
    import numpy as np
    import torch
    from src.scene_visual_model import unpack_record,target_index,make_model,null_point_loss
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    config=json.loads(config_path.read_text(encoding='utf-8'))
    if config['early_stopping_start']<=20:raise ValueError('Early stopping before21 forbidden')
    if digest(data)!=config['data_sha256']:raise ValueError('Input SHA mismatch')
    with data.open(encoding='utf-8') as handle:records=[json.loads(line) for line in handle]
    arrays=[];valid=[];censored=[]
    for record in records:
        target=target_index(record)
        if target is None:censored.append(dict(video_id=record['video_id'],reason='No uniformly sampled observation at/after point in0.5s'));continue
        record['target_index']=target;arrays.append(unpack_record(record));valid.append(record)
    train_ids=[i for i,r in enumerate(valid) if r['role']=='training'];val_ids=[i for i,r in enumerate(valid) if r['role']=='validation']
    if {tuple(valid[i]['source']) for i in train_ids}&{tuple(valid[i]['source']) for i in val_ids}:raise ValueError('Train/validation source overlap')
    mean=np.mean([arrays[i].mean(0,dtype=np.float64) for i in train_ids],axis=0)
    second=np.mean([(arrays[i].astype(np.float64)**2).mean(0) for i in train_ids],axis=0)
    scale=np.sqrt(np.maximum(second-mean**2,1e-8))
    tensors=[torch.from_numpy(np.clip((x-mean)/scale,-10,10).astype(np.float32)) for x in arrays]
    del arrays
    positive=[i for i in train_ids if valid[i]['target_index']>=0];normal=[i for i in train_ids if valid[i]['target_index']<0]
    if not positive or not normal:raise ValueError('Both point and normal training clips required')
    def batch(indices,rng=None):
        starts=[];targets=[];lengths=[]
        for i in indices:
            target=valid[i]['target_index'];limit=(target-18 if target>=0 else len(tensors[i])-18)
            first=rng.randint(0,max(0,limit)) if rng is not None else 0
            starts.append(first);lengths.append(len(tensors[i])-first);targets.append(target-first if target>=0 else -1)
        x=torch.zeros(len(indices),max(lengths),tensors[0].shape[1])
        for j,i in enumerate(indices):x[j,:lengths[j]]=tensors[i][starts[j]:]
        return x,torch.tensor(lengths),torch.tensor(targets)
    def evaluate(model,include_scores=False):
        total_pos=[];total_neg=[];predictions=[]
        with torch.inference_mode():
            for offset in range(0,len(val_ids),config['batch_size']):
                ids=val_ids[offset:offset+config['batch_size']];x,lengths,targets=batch(ids);scores=model(x)
                for j,i in enumerate(ids):
                    # Per-video loss retained; aggregate classes with equal weight.
                    loss=float(null_point_loss(scores[j:j+1],lengths[j:j+1],targets[j:j+1]))
                    (total_pos if targets[j]>=0 else total_neg).append(loss)
                    if include_scores:predictions.append(dict(video_id=valid[i]['video_id'],scores=scores[j,:lengths[j]].tolist()))
        vp=float(np.mean(total_pos));vn=float(np.mean(total_neg));return (vp+vn)*.5,vp,vn,predictions
    runs=[];started=time.monotonic()
    for mode in config['modes']:
        for seed in config['seeds']:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            model=make_model(mode,hidden=config['hidden']);optimizer=torch.optim.Adam(model.parameters(),lr=config['lr'])
            best=None;best_loss=float('inf');best_epoch=0;stale=0
            for epoch in range(1,config['epochs']+1):
                model.train();rng=random.Random(seed*10000+epoch);order=list(positive);rng.shuffle(order);losses=[]
                for offset in range(0,len(order),config['batch_size']-4):
                    ids=order[offset:offset+config['batch_size']-4]+rng.choices(normal,k=4)
                    x,lengths,targets=batch(ids,rng);optimizer.zero_grad();loss=null_point_loss(model(x),lengths,targets)
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip_norm']);optimizer.step();losses.append(float(loss.detach()))
                model.eval();val_loss,vp,vn,_=evaluate(model)
                if val_loss<best_loss-1e-8:
                    best_loss=val_loss;best_epoch=epoch;best={k:v.detach().clone() for k,v in model.state_dict().items()};stale=0
                else:stale+=1
                line=dict(mode=mode,seed=seed,epoch=epoch,train_loss=float(np.mean(losses)),val_balanced_null_point_ce=val_loss,val_point_ce=vp,val_normal_null_ce=vn,best_epoch=best_epoch,stale=stale)
                with (out/'epochs.jsonl').open('a',encoding='utf-8') as handle:handle.write(json.dumps(line)+'\n')
                print('EPOCH',json.dumps(line),flush=True)
                if epoch>=config['early_stopping_start'] and stale>=config['patience']:break
            model.load_state_dict(best);model.eval();val_loss,vp,vn,predictions=evaluate(model,True)
            result=dict(mode=mode,seed=seed,epochs=epoch,best_epoch=best_epoch,val_balanced_null_point_ce=val_loss,val_point_ce=vp,val_normal_null_ce=vn)
            runs.append(result)
            with gzip.open(out/'checkpoints.jsonl.gz','at',encoding='utf-8') as handle:
                handle.write(json.dumps(dict(mode=mode,seed=seed,hidden=config['hidden'],best_epoch=best_epoch,state={k:v.tolist() for k,v in best.items()},
                    scaler_mean_b64=base64.b64encode(mean.astype('<f8').tobytes()).decode('ascii'),scaler_scale_b64=base64.b64encode(scale.astype('<f8').tobytes()).decode('ascii'),
                    scaler_dtype='<f8',input_data_sha256=config['data_sha256'],config=config))+'\n')
            with gzip.open(out/'validation_logits.jsonl.gz','at',encoding='utf-8') as handle:
                for record in predictions:handle.write(json.dumps(dict(mode=mode,seed=seed,**record))+'\n')
            print('RUN_COMPLETE',json.dumps(result),flush=True)
    summary=dict(status='KAGGLE_SCENE_VISUAL_HEADS_COMPLETE',platform='Kaggle CPU',device='cpu',torch=torch.__version__,cpu_count=os.cpu_count(),
        config_sha256=digest(config_path),data_sha256=digest(data),runs=runs,training_point_videos=len(positive),training_normal_videos=len(normal),
        validation_videos=len(val_ids),censored_positive_records=censored,elapsed_s=time.monotonic()-started,
        objective='Balanced point/null categorical loss; no off-anchor dense collision labels. Chronological train-only prefix jitter preserves18predecessors where available. All checkpoints chosen using validation balancedCE.',
        scopes='No CohortC/new226 inputs, no online threshold or event-rule selection in this training worker. Sparse point targets and author-normal labels are not human dense/pair gold.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True);parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();run(args.data,args.config,args.out)
