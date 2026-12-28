"""Kaggle-only full-batch linear calibration, exact sparse labels and author normal clips."""
from __future__ import annotations
import base64
import gzip
import json
from pathlib import Path
import random
import time


def load_points(args,scaler,smoke=False):
    from src.training_platform_guard import require_kaggle_training
    require_kaggle_training()
    import numpy as np
    import torch
    from src.masked_generic_event import features,bind_background
    from src.multimodal_temporal_heads import target
    import scripts.maintenance.kaggle_multimodal_pipeline as p
    development=json.loads(args.development.read_text())['records'];background=json.loads(args.background.read_text());protected=json.loads(args.protected.read_text())['records'];original=json.loads((args.source.parent/'input_hashes.json').read_text());index=json.loads((args.source/'development/feature_index.json').read_text());annotations=background['records'];byvideo={}
    if len(development)!=860 or len(annotations)!=78 or any(i['role'] not in ['training','validation'] or i['video_id']=='20220620_acci-bg41' for i in development):raise ValueError('Corrected source/label release changed')
    for a in annotations:byvideo.setdefault(a['video_id'],[]).append(a)
    train_sources={tuple(i['source']) for i in development if i['role']=='training'};val_sources={tuple(i['source']) for i in development if i['role']=='validation'}
    if train_sources&val_sources or (train_sources|val_sources)&{tuple(i['source']) for i in protected} or {i['declared_media_sha256'] for i in development}&{i['media_sha256'] for i in protected}:raise ValueError('Train/validation/protected source or byte overlap')
    mean=np.frombuffer(base64.b64decode(scaler['scaler_mean_b64']),dtype='<f8');scale=np.frombuffer(base64.b64decode(scaler['scaler_scale_b64']),dtype='<f8')
    if mean.shape!=(5632,) or scale.shape!=(5632,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale<=0):raise ValueError('Invalid frozen TRAIN-only scaler')
    if smoke:development=[i for i in development if i['role']=='training' and i['video_id'] in byvideo][:3]+[i for i in development if i['role']=='training' and i['status']=='accepted_author_normal_clip'][:1]
    data={role:dict(x=[],y=[],groups=[],videos=[],rows=[]) for role in ['training','validation']};val_records={};counts={role:dict(positive=0,normal=0,background_points=0,background_videos=0) for role in data}
    for item in development:
        vid=item['video_id'];path=args.source/'development/features'/(vid+'.jsonl.gz')
        if p.sha(path)!=index[vid]:raise ValueError('Frozen feature GZip SHA changed')
        r=p.lines(path)[0]
        if r['media_sha256']!=item['declared_media_sha256'] or r['role']!=item['role'] or r['source']!=item['source'] or r['feature_producer_sha256']!=original['src/kaggle_multimodal.py']:raise ValueError('Cache role/source/producer differs')
        positive=r['status']=='accepted_point';anchor=r['native_pts_s'][int(item['point_frame'])] if positive else None
        if positive and abs(anchor-r['point_timestamp_s'])>1e-6:raise ValueError('Native impact GT differs')
        if positive:r['point_timestamp_s']=anchor
        if not positive and r['status']!='accepted_author_normal_clip':raise ValueError('Unknown cannot become negative')
        bg=bind_background(r,item,byvideo.get(vid,[]),index[vid]);label=target(r)
        if positive and label is None:raise ValueError('No nominated positive anchor; never silently censor')
        x=np.clip((features(r)-mean)/scale,-10,10).astype(np.float32);selected=[(label,1.,'positive')] if positive else [(i,0.,'normal') for i in range(len(x))];selected += [(i,0.,'background') for i in bg]
        role=item['role'];counts[role]['positive' if positive else 'normal']+=1;counts[role]['background_points']+=len(bg);counts[role]['background_videos']+=int(bool(bg))
        for i,y,group in selected:
            data[role]['x'].append(x[i].copy());data[role]['y'].append(y);data[role]['groups'].append(group);data[role]['videos'].append(vid);data[role]['rows'].append(dict(video_id=vid,cache_observation_index=i,group=group))
        if role=='validation' or smoke:val_records[vid]=r
    if not smoke:
        if counts!={'training':dict(positive=709,normal=17,background_points=48,background_videos=9),'validation':dict(positive=124,normal=10,background_points=30,background_videos=5)}:raise ValueError('Frozen label/video populations differ')
    for role,d in data.items():
        if d['x']:d['x']=torch.from_numpy(np.stack(d['x']));d['y']=torch.tensor(d['y'])
    return data,val_records,counts


def train(args,config,scaler,data,out):
    from src.training_platform_guard import require_kaggle_training
    require_kaggle_training()
    import numpy as np
    import torch
    from src.regularized_scene_linear import make_head,balanced_weights,binary_objective
    from src.research_state_codec import encode
    import scripts.maintenance.kaggle_multimodal_pipeline as p
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);training=data['training'];validation=data['validation'];valweights=balanced_weights(validation['groups'],validation['videos'],.5);results=[];checkpoints=[]
    if config['early_stopping_start']<=20 or len(config['conditions'])*len(config['seeds'])!=39:raise ValueError('Preregistered delayed stopper/fit population changed')
    for condition in config['conditions']:
        weights=balanced_weights(training['groups'],training['videos'],condition['background_fraction'])
        for seed in config['seeds']:
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);model=make_head(condition['mask']);optimizer=torch.optim.LBFGS(model.parameters(),lr=1.,max_iter=1,max_eval=10,history_size=10,line_search_fn='strong_wolfe');best=None;best_value=float('inf');best_epoch=0;stale=0;calls=0
            for epoch in range(1,config['epochs']+1):
                before=calls
                def closure():
                    nonlocal calls
                    optimizer.zero_grad(set_to_none=True);value=binary_objective(model,training['x'],training['y'],weights,condition['l2'])
                    if not torch.isfinite(value):raise ValueError('Nonfinite linear training objective')
                    value.backward();calls+=1
                    if any(not torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None):raise ValueError('Nonfinite linear gradient')
                    return value
                optimizer.step(closure)
                with torch.inference_mode():
                    value=float(binary_objective(model,validation['x'],validation['y'],valweights));train_value=float(binary_objective(model,training['x'],training['y'],weights,condition['l2']))
                if value<best_value-1e-8:best_value=value;best_epoch=epoch;stale=0;best={k:v.detach().clone() for k,v in model.state_dict().items()}
                else:stale+=1
                row=dict(condition=condition['id'],seed=seed,epoch=epoch,epoch_semantics='One outer full-batch L-BFGS call; line search may reevaluate data',closure_evaluations_this_epoch=calls-before,total_closure_evaluations=calls,train_penalized_bce=train_value,val_common_bce=value,best_epoch=best_epoch,stale=stale)
                with (out/'epochs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print('EPOCH',json.dumps(row),flush=True)
                stop=epoch>=config['early_stopping_start'] and stale>=config['patience']
                if epoch==1 or epoch%5==0 or stop or epoch==config['epochs']:
                    state=dict(schema='regularized_linear_full_recovery_v1',condition=condition,seed=seed,epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),best_model=best,best_value=best_value,best_epoch=best_epoch,stale=stale,total_closure_evaluations=calls,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),ema=None,scaler=scaler,config=config,source_manifest_sha256=p.sha(args.development),background_sha256=p.sha(args.background),source_feature_index_sha256=p.sha(args.source/'development/feature_index.json'),trainer_sha256=p.sha(Path(__file__)))
                    recovery=out/'recovery'/(condition['id']+'_seed'+str(seed));recovery.mkdir(parents=True,exist_ok=True)
                    with gzip.open(recovery/f'epoch{epoch:03d}.jsonl.gz','xt') as f:f.write(json.dumps(encode(state),separators=(',',':'))+'\n')
                if stop:break
            model.load_state_dict(best);model.eval();checkpoint=dict(schema='regularized_linear_head_v1',condition=condition['id'],mask=condition['mask'],seed=seed,condition_config=condition,epochs=epoch,best_epoch=best_epoch,state=encode(best),scaler_mean_b64=scaler['scaler_mean_b64'],scaler_scale_b64=scaler['scaler_scale_b64'],source_manifest_sha256=p.sha(args.development),background_sha256=p.sha(args.background),config=config)
            path=out/(condition['id']+'_seed'+str(seed)+'.jsonl.gz')
            with gzip.open(path,'xt') as f:f.write(json.dumps(checkpoint,separators=(',',':'))+'\n')
            checkpoints.append(checkpoint)
            with torch.inference_mode():logits=model(validation['x']).tolist()
            with gzip.open(out/'validation_point_logits.jsonl.gz','at') as f:f.write(json.dumps(dict(condition=condition['id'],seed=seed,logits=logits))+'\n')
            result=dict(condition=condition['id'],seed=seed,outer_epochs=epoch,total_closure_evaluations=calls,best_epoch=best_epoch,val_common_bce=best_value);results.append(result);print('RUN_COMPLETE',json.dumps(result),flush=True)
    p.new_json(out/'summary.json',dict(status='ALL39_LINEAR_HEADS_TRAINED_ON_KAGGLE_CPU',runs=results,training_platform='Kaggle CPU',outer_epochs=sum(r['outer_epochs'] for r in results),closure_evaluations=sum(r['total_closure_evaluations'] for r in results),new_labels=0,protected_feature_reads=0,scope='Outer optimizer calls, not a claim of one forward/data-pass per epoch. Fresh linear weights; only original TRAIN-only scaler transferred.'))
    return checkpoints
