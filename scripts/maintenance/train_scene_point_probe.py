"""Portable Kaggle-only conditional scene-point probe; no event/F1 claim."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import time


def digest(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def run(data,config_path,out):
    from src.training_platform_guard import require_kaggle_training
    require_kaggle_training()  # Before loading data, creating outputs, optimizer or model.
    import numpy as np
    import torch
    from src.scene_point_probe import make_model,point_loss,FEATURE_NAMES
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    config=json.loads(config_path.read_text(encoding='utf-8'))
    if digest(data)!=config['data_sha256']:raise ValueError('Data SHA mismatch')
    if config['early_stopping_start']<=20:raise ValueError('Early stopping must start after epoch 20')
    opener=gzip.open if data.suffix=='.gz' else open
    with opener(data,'rt',encoding='utf-8') as handle:records=[json.loads(line) for line in handle]
    positives=[r for r in records if r.get('target_index') is not None]
    train=[r for r in positives if r['role']=='training'];val=[r for r in positives if r['role']=='validation']
    if not train or not val:raise ValueError('Empty split')
    sources=lambda rows:{tuple(r['source']) for r in rows}
    if sources(train)&sources(val):raise ValueError('Source overlap')
    # Equal weight per training video in scaler moments; no val/test moments.
    means=np.array([np.asarray(r['features'],np.float64).mean(0) for r in train]);mean=means.mean(0)
    second=np.array([(np.asarray(r['features'],np.float64)**2).mean(0) for r in train]).mean(0)
    scale=np.sqrt(np.maximum(second-mean**2,1e-8))
    def batch(rows):
        lengths=torch.tensor([len(r['features']) for r in rows]);x=torch.zeros(len(rows),int(lengths.max()),len(FEATURE_NAMES))
        for i,r in enumerate(rows):x[i,:lengths[i]]=torch.tensor(np.clip((np.asarray(r['features'])-mean)/scale,-10,10),dtype=torch.float32)
        return x,lengths,torch.tensor([r['target_index'] for r in rows])
    def evaluate(model):
        total=0.;details=[]
        with torch.inference_mode():
            for start in range(0,len(val),config['batch_size']):
                rows=val[start:start+config['batch_size']];x,lengths,target=batch(rows);score=model(x)
                total+=float(point_loss(score,lengths,target))*len(rows)
                for j,r in enumerate(rows):
                    values=score[j,:lengths[j]].tolist();chosen=max(range(len(values)),key=values.__getitem__)
                    delta=r['timestamps_s'][chosen]-r['point_timestamp_s']
                    details.append(dict(video_id=r['video_id'],nominated_point_s=r['point_timestamp_s'],selected_timestamp_s=r['timestamps_s'][chosen],
                        error_s=delta,within_strict_post_window=(-1e-9<=delta<=.500000001),absolute_error_s=abs(delta),scores=values))
        return total/len(val),details
    summaries=[];start_all=time.monotonic()
    for mode in config['modes']:
        for seed in config['seeds']:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            model=make_model(mode,len(FEATURE_NAMES));optimizer=torch.optim.Adam(model.parameters(),lr=config['lr'])
            best=None;best_loss=float('inf');best_epoch=0;stale=0;epochs=[]
            for epoch in range(1,config['epochs']+1):
                model.train();order=list(range(len(train)));random.Random(seed+epoch).shuffle(order);loss_sum=0.
                for offset in range(0,len(order),config['batch_size']):
                    rows=[train[k] for k in order[offset:offset+config['batch_size']]];x,lengths,target=batch(rows)
                    optimizer.zero_grad();loss=point_loss(model(x),lengths,target);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();loss_sum+=float(loss.detach())*len(rows)
                model.eval();val_loss,_=evaluate(model)
                if val_loss<best_loss-1e-8:
                    best_loss=val_loss;best_epoch=epoch;best={k:v.detach().clone() for k,v in model.state_dict().items()};stale=0
                else:stale+=1
                line=dict(mode=mode,seed=seed,epoch=epoch,train_point_ce=loss_sum/len(train),val_point_ce=val_loss,best_epoch=best_epoch,stale=stale)
                with (out/'epochs.jsonl').open('a',encoding='utf-8') as handle:handle.write(json.dumps(line)+'\n')
                print('EPOCH',json.dumps(line),flush=True);epochs.append(line)
                if epoch>=config['early_stopping_start'] and stale>=config['patience']:break
            model.load_state_dict(best);model.eval();val_loss,details=evaluate(model)
            result=dict(mode=mode,seed=seed,epochs=len(epochs),best_epoch=best_epoch,val_point_ce=val_loss,
                validation_videos=len(details),strict_post_window_retrieval=sum(d['within_strict_post_window'] for d in details),
                mean_absolute_error_s=sum(d['absolute_error_s'] for d in details)/len(details),
                median_absolute_error_s=float(np.median([d['absolute_error_s'] for d in details])))
            summaries.append(result)
            with gzip.open(out/'validation_predictions.jsonl.gz','at',encoding='utf-8') as handle:
                for d in details:handle.write(json.dumps(dict(mode=mode,seed=seed,**d))+'\n')
            with gzip.open(out/'checkpoints.jsonl.gz','at',encoding='utf-8') as handle:
                handle.write(json.dumps(dict(mode=mode,seed=seed,best_epoch=best_epoch,model_state={k:v.tolist() for k,v in best.items()},
                    scaler_mean=mean.tolist(),scaler_scale=scale.tolist(),data_sha256=digest(data),config=config))+'\n')
            print('RUN_COMPLETE',json.dumps(result),flush=True)
    # Baselines expose point-position priors without fitting additional models.
    fixed=[]
    median_train=float(np.median([r['point_timestamp_s'] for r in train]))
    for name,selector in [('first_sample',lambda r:0),('training_median_time',lambda r:min(range(len(r['timestamps_s'])),key=lambda i:abs(r['timestamps_s'][i]-median_train)))]:
        deltas=[r['timestamps_s'][selector(r)]-r['point_timestamp_s'] for r in val]
        fixed.append(dict(mode=name,validation_videos=len(val),strict_post_window_retrieval=sum(-1e-9<=d<=.500000001 for d in deltas),mean_absolute_error_s=float(np.mean(np.abs(deltas)))))
    result=dict(status='KAGGLE_CONDITIONAL_POINT_PROBE_COMPLETE',platform='Kaggle CPU',training_device='cpu',torch=torch.__version__,
        training_videos=len(train),validation_videos=len(val),normal_videos_not_used_for_fitting=sum(r.get('target_index') is None for r in records),
        data_sha256=digest(data),config_sha256=digest(config_path),runs=summaries,fixed_baselines=fixed,elapsed_s=time.monotonic()-start_all,
        scope='Conditional retrieval of one author/user nominated scene impact point in known-positive clips. Causal scores; offline clip argmax is a diagnostic, NOT online event detection, NOT Strict TP/FP/FN or F1. Off-anchor frames have no dense background labels. Normal clips are retained but not fitted or used for threshold selection. No test read.',
        limitations='Frozen heterogeneous historical vehicle caches retain decoder/class provenance and are not production new-runtime caches. Physical camera independence remains provisional. Selected checkpoints use validation point CE; validation is development, not independent test.')
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--data',type=Path,required=True);parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();run(args.data,args.config,args.out)
