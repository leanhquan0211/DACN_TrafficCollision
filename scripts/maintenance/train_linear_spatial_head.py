"""Fresh three-seed spatial MIL heads, Kaggle GPU only, complete recovery states."""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import random
import time


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,'xt',encoding='utf-8') as f:f.write(json.dumps(value,separators=(',',':'))+'\n')


def load_bank(meta,device,role):
    import numpy as np
    import torch
    from src.local_spatial_training import normalize_map
    raw=np.memmap(meta['cache_path'],mode='r',dtype='<f2',shape=tuple(meta['shape']));ids=[i for i,r in enumerate(meta['rows']) if r['role']==role];bank=torch.empty(len(ids),128,120,120,device=device,dtype=torch.float32);mean=torch.tensor(meta['mean_fp32'],device=device);scale=torch.tensor(meta['scale_fp32'],device=device)
    for start in range(0,len(ids),16):
        current=ids[start:start+16];value=torch.from_numpy(raw[current].copy()).to(device);bank[start:start+len(current)]=normalize_map(value,mean,scale)
    return bank,[meta['rows'][i] for i in ids]


def run(args):
    from src.training_platform_guard import require_kaggle_training
    require_kaggle_training()
    import numpy as np
    import torch
    from src.linear_spatial_probe import make_head
    from src.spatial_scene_probe import roi_mask
    from src.local_spatial_training import group_weights,weighted_mil_loss,masked_bag_logits,file_sha
    from src.research_state_codec import encode
    if not torch.cuda.is_available():raise RuntimeError('Kaggle GPU required for this registered fit; no local/CPU fallback')
    torch.cuda.set_device(args.device);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True);device=torch.device(args.device)
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True);meta=json.loads(args.metadata.read_text());config=json.loads(args.config.read_text());deadline=args.deadline
    if config['early_stopping_start']<=20 or config['seeds']!=[42,123,2026]:raise ValueError('Locked recipe/seed population differs')
    train,train_rows=load_bank(meta,device,'training');val,val_rows=load_bank(meta,device,'validation');n=len(train_rows)
    if (n,len(val_rows))!=(893,234):raise ValueError('Supervised row population differs')
    def labels_masks(rows):
        labels=torch.tensor([r['group']=='positive' for r in rows],device=device,dtype=torch.bool);masks=torch.stack([roi_mask(r['roi_norm_canvas'],120,120,device) if r['roi_norm_canvas'] is not None else torch.ones(120,120,device=device,dtype=torch.bool) for r in rows]);return labels,masks
    train_labels,train_masks=labels_masks(train_rows);val_labels,val_masks=labels_masks(val_rows);valweights=torch.tensor(group_weights(val_rows),device=device);positive=[i for i,r in enumerate(train_rows) if r['group']=='positive'];negative_groups={group:{} for group in ['author_normal','reviewed_background']}
    for i,r in enumerate(train_rows):
        if r['group'] in negative_groups:negative_groups[r['group']].setdefault(r['video_id'],[]).append(i)
    if len(positive)!=709 or tuple(len(negative_groups[k]) for k in negative_groups)!=(17,9):raise ValueError('Independent source-group populations differ')
    def evaluate(model,save_predictions=False):
        total=0.;predictions=[]
        with torch.inference_mode():
            for start in range(0,len(val_rows),16):
                z=model(val[start:start+16]);total+=float(weighted_mil_loss(z,val_labels[start:start+16],val_masks[start:start+16],valweights[start:start+16]))
                if save_predictions:
                    probs=torch.sigmoid(z.flatten(1).amax(1)).tolist();bags=torch.sigmoid(masked_bag_logits(z,val_labels[start:start+16],val_masks[start:start+16])).tolist()
                    for j,p in enumerate(probs):predictions.append(dict(example_id=val_rows[start+j]['id'],global_probability=p,region_bag_probability=bags[j]))
        return total,predictions
    results=[]
    for seed in config['seeds'][args.shard::args.shards]:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed(seed);model=make_head('local').to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay']);best=None;best_value=float('inf');best_epoch=0;stale=0;checkpoint_prefix=args.out/('linear960_seed'+str(seed));began=time.monotonic()
        def recovery(epoch,partial=False,offset=0,order=None,rng=None,epoch_losses=None):
            return encode(dict(schema='linear_spatial_full_recovery_v1',seed=seed,epoch=epoch,partial_epoch=partial,positive_offset=offset,positive_order=order,sampling_rng_state=rng.getstate() if rng else None,partial_epoch_losses=epoch_losses,model=model.state_dict(),optimizer=optimizer.state_dict(),best_model=best,best_value=best_value,best_epoch=best_epoch,stale=stale,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_cpu_rng=torch.get_rng_state(),torch_cuda_rng=torch.cuda.get_rng_state(device),torch_cuda_device=str(device),ema=None,config=config,point_cache_metadata_sha256=file_sha(args.metadata),point_cache_sha256=meta['cache_sha256'],source_release_hashes=meta['source_release_hashes'],mean_fp32=meta['mean_fp32'],scale_fp32=meta['scale_fp32'],scope='Full actual-worker RNG/optimizer/beststopper state. No claim of cross-platform bitwise identical continuation; regenerated cache SHA must match before resume.'))
        for epoch in range(1,config['epochs']+1):
            if time.time()>deadline-120:
                save(args.out/'recovery'/f'seed{seed}_before_epoch{epoch:03d}.jsonl.gz',recovery(epoch,True));(args.out/'budget_stop.json').write_text(json.dumps(dict(status='TRAINING_STOPPED_BEFORE_RESOURCE_DEADLINE',seed=seed,next_epoch=epoch,completed_runs=results)));return
            model.train();rng=random.Random(seed*10000+epoch);order=list(positive);rng.shuffle(order);losses=[]
            for offset in range(0,len(order),8):
                if time.time()>deadline-60:
                    save(args.out/'recovery'/f'seed{seed}_partial_epoch{epoch:03d}.jsonl.gz',recovery(epoch,True,offset,order,rng,losses));(args.out/'budget_stop.json').write_text(json.dumps(dict(status='TRAINING_STOPPED_INSIDE_EPOCH',seed=seed,epoch=epoch,positive_offset=offset,completed_runs=results)));return
                ids=order[offset:offset+8]
                for group in ['author_normal','reviewed_background']:
                    groups=negative_groups[group];videos=sorted(groups)
                    ids += [rng.choice(groups[rng.choice(videos)]) for _ in range(4)]
                kinds=[train_rows[i]['group'] for i in ids];mass={'positive':.5,'author_normal':.25,'reviewed_background':.25};weights=torch.tensor([mass[k]/kinds.count(k) for k in kinds],device=device);indices=torch.tensor(ids,device=device);optimizer.zero_grad(set_to_none=True);z=model(train.index_select(0,indices));loss=weighted_mil_loss(z,train_labels[indices],train_masks[indices],weights)
                if not torch.isfinite(loss):raise ValueError('Nonfinite source-balanced spatial MIL loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step();losses.append(float(loss.detach()))
            model.eval();value,_=evaluate(model)
            if value<best_value-1e-8:best_value=value;best_epoch=epoch;stale=0;best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:stale+=1
            row=dict(seed=seed,epoch=epoch,train_loss=float(np.mean(losses)),val_common_source_balanced_region_mil=value,best_epoch=best_epoch,stale=stale,elapsed_s=time.monotonic()-began)
            with (args.out/'epochs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print('EPOCH',json.dumps(row),flush=True);stop=epoch>=config['early_stopping_start'] and stale>=config['patience']
            if epoch==1 or epoch%5==0 or stop or epoch==config['epochs']:save(args.out/'recovery'/f'seed{seed}_epoch{epoch:03d}.jsonl.gz',recovery(epoch))
            if stop:break
        if best is None:raise ValueError('No finite best model')
        model.load_state_dict(best);model.eval();value,predictions=evaluate(model,True);checkpoint=dict(schema='linear_spatial_scene_head_v1',kind='experimental_linear_spatial_temporal_mil',seed=seed,resolution=960,spatial_policy='local',parameter_count=sum(p.numel() for p in model.parameters()),state=encode(best),mean_fp32=meta['mean_fp32'],scale_fp32=meta['scale_fp32'],config=config,epochs=epoch,best_epoch=best_epoch,point_cache_metadata_sha256=file_sha(args.metadata),point_cache_sha256=meta['cache_sha256'],source_release_hashes=meta['source_release_hashes'],training_platform='Kaggle CUDA Tesla T4');save(checkpoint_prefix.with_suffix('.jsonl.gz'),checkpoint)
        with gzip.open(args.out/'validation_point_predictions.jsonl.gz','at') as f:f.write(json.dumps(dict(seed=seed,predictions=predictions))+'\n')
        result=dict(seed=seed,epochs=epoch,best_epoch=best_epoch,val_common_source_balanced_region_mil=value,elapsed_s=time.monotonic()-began);results.append(result);print('RUN_COMPLETE',json.dumps(result),flush=True);del model,optimizer;torch.cuda.empty_cache()
    summary=dict(status='LINEAR_SPATIAL_HEAD_SHARD_COMPLETE',shard=args.shard,seeds=[r['seed'] for r in results],runs=results,training_platform='Kaggle CUDA Tesla T4',protected_feature_reads=0,point_cache_metadata_sha256=file_sha(args.metadata),source_release_hashes=meta['source_release_hashes'],runtime=dict(torch=torch.__version__,numpy=np.__version__,device=str(device)),checkpoint_archives_sha256={f.name:file_sha(f) for f in args.out.glob('linear960_seed*.jsonl.gz')});(args.out/'summary.json').write_text(json.dumps(summary,indent=2));print('LINEAR_SPATIAL_TRAIN_SHARD_COMPLETE',json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--metadata',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',required=True);p.add_argument('--deadline',type=float,required=True);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);run(p.parse_args())
