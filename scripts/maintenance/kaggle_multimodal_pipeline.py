"""All-Kaggle development extraction -> fitting -> validation lock -> final.

Only whitelisted source paths are read. Final media/features are blocked until
the validation configuration and checkpoint SHA snapshot have been written.
"""
from __future__ import annotations
import argparse
import base64
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def new_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as handle:json.dump(value,handle,indent=2)


def lines(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8') as handle:return [json.loads(line) for line in handle]


def batches(items):
    max_bytes=300_000_000  # User budget is decimal MB, not MiB.
    result=[];current=[];frames=0;size=0
    for item in items:
        n=int(item['declared_frames']);b=int(item['size_bytes'])
        if n>35000 or b>max_bytes:raise ValueError('Single video exceeds source batch budget')
        if current and (frames+n>35000 or size+b>max_bytes):result.append(current);current=[];frames=0;size=0
        current.append(item);frames+=n;size+=b
    if current:result.append(current)
    return result


def extract_stage(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    from src.kaggle_multimodal import CausalMultimodalEncoder,extract_record,CLEAN_EXPERT_SHA256
    from src.scene_visual_features import WEIGHT_SHA256
    from src.cloud_media_sources import MediaResolver,get_asset
    if args.phase=='final':
        lock=json.loads(args.lock.read_text())
        if lock['status']!='LOCKED_BEFORE_FINAL_MEDIA_READ':raise ValueError('Final lock is not valid')
    items=json.loads(args.manifest.read_text())['records']
    if args.phase=='development' and any(r['role'] not in ['training','validation'] for r in items):raise ValueError('Final role entered development')
    if args.phase=='final' and any(r['role']!='protected_final' for r in items):raise ValueError('Wrong final role')
    out=args.out;out.mkdir(parents=True,exist_ok=True);scratch=Path('/tmp')/f'multimodal_{args.phase}_{args.shard}';scratch.mkdir(exist_ok=True)
    resolver=MediaResolver(args.input,scratch);generic=get_asset('yolov8n.pt',WEIGHT_SHA256,args.input,scratch);expert=get_asset('b0_clean_control.pt',CLEAN_EXPERT_SHA256,args.input,scratch)
    encoder=CausalMultimodalEncoder(generic,app_weight=expert);done=[];started=time.monotonic();global_index=0
    for bid,group in enumerate(batches(items)):
        for item in group:
            index=global_index;global_index+=1
            if index%args.shards!=args.shard:continue
            target=out/(item['video_id']+'.jsonl.gz')
            if target.exists():raise FileExistsError('Refuse silently replacing previous feature cache '+str(target))
            media=resolver.get(item);record=extract_record(item,media,encoder)
            if item['role'] in ['training','validation'] and item['status']=='accepted_point':
                if abs(record['native_pts_s'][int(item['point_frame'])]-float(item['point_timestamp_s']))>1e-6:raise ValueError('Development point/sourcePTS changed')
            with gzip.open(target,'xt',encoding='utf-8') as handle:handle.write(json.dumps(record,separators=(',',':'))+'\n')
            done.append(dict(video_id=item['video_id'],native_frames=record['native_frames'],sampled_frames=len(record['timestamps_s']),sha256=sha(target),source_sha256=record['media_sha256']))
            print('FEATURE',args.phase,args.shard,len(done),item['video_id'],record['feature_shape'],flush=True)
        print('SOURCE_BATCH_COMPLETE',args.phase,args.shard,bid,flush=True)
    new_json(out.parent/f'{args.phase}_shard{args.shard}_summary.json',dict(status='KAGGLE_FEATURES_COMPLETE',phase=args.phase,shard=args.shard,device='KaggleCUDA',records=done,elapsed_s=time.monotonic()-started,
        source_range_bytes=resolver.remote.transferred if resolver.remote else 0,manifest_sha256=sha(args.manifest),video_weights_sha256=sha(encoder.weight_path)))


def spawn_and_wait(commands,out):
    children=[];positions={};feature_counts={}
    for index,command in enumerate(commands):
        log=(out/f'worker{index}.log').open('w');env={**os.environ,'CUDA_VISIBLE_DEVICES':str(index),'CUBLAS_WORKSPACE_CONFIG':':4096:8'}
        children.append((subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT),log))
    while any(process.poll() is None for process,_ in children):
        for index,(process,_) in enumerate(children):
            path=out/f'worker{index}.log'
            with path.open(encoding='utf-8',errors='replace') as stream:
                stream.seek(positions.get(index,0));fresh=stream.read();positions[index]=stream.tell()
            for line in fresh.splitlines():
                if line.startswith('FEATURE '):
                    feature_counts[index]=feature_counts.get(index,0)+1
                    if feature_counts[index]%20==0:print('CLOUD_FEATURE_PROGRESS',index,feature_counts[index],line,flush=True)
                elif line.startswith(('EPOCH ','RUN_COMPLETE ','SOURCE_BATCH_COMPLETE')):print('CLOUD_WORKER',index,line,flush=True)
        failed=[process.returncode for process,_ in children if process.poll() not in [None,0]]
        if failed:
            for index,(process,_) in enumerate(children):
                if process.poll() not in [None,0]:print('CLOUD_WORKER_FAILED',index,(out/f'worker{index}.log').read_text(encoding='utf-8',errors='replace')[-5000:],flush=True)
            for process,_ in children:
                if process.poll() is None:process.terminate()
            break
        time.sleep(10)
    codes=[]
    for process,log in children:codes.append(process.wait());log.close()
    if any(codes):raise RuntimeError('Cloud worker failed; preserve partial outputs, no automatic rerun: '+repr(codes))


def get_checkpoints(train_dir):
    results=[]
    for path in sorted(train_dir.glob('gpu*/*_seed*.jsonl.gz')):results.extend(lines(path))
    return results


def predict(records,checkpoints):
    import numpy as np
    import torch
    from src.multimodal_temporal_heads import features,make_head,unpack_state
    output={}
    for checkpoint in checkpoints:
        key=(checkpoint['mode'],checkpoint['seed']);model=make_head(key[0],checkpoint['hidden']).cuda().eval();model.load_state_dict(unpack_state(checkpoint['state']))
        mean=np.frombuffer(base64.b64decode(checkpoint['scaler_mean_b64']),dtype='<f8');scale=np.frombuffer(base64.b64decode(checkpoint['scaler_scale_b64']),dtype='<f8');bank={}
        with torch.inference_mode():
            for vid,record in records.items():
                raw=features(record);x=torch.from_numpy(np.clip((raw-mean)/scale,-10,10).astype(np.float32))[None].cuda()
                logits,phase=model(x);bank[vid]=dict(probabilities=torch.sigmoid(logits[0]).cpu().tolist(),logits=logits[0].cpu().tolist(),phase_s=phase[0].cpu().tolist() if phase is not None else None)
        output[key]=bank;del model;torch.cuda.empty_cache()
    return output


def ensembles(predictions,modes,seeds):
    import numpy as np
    definitions={mode:[(mode,s) for s in seeds] for mode in modes}
    definitions['generic_plus_expert']=[(m,s) for m in ['generic_gru','expert_gru'] for s in seeds]
    definitions['delta_plus_phase']=[(m,s) for m in ['fusion_delta_gru','fusion_phase_gru'] for s in seeds]
    result={}
    for name,members in definitions.items():
        bank={}
        for vid in predictions[members[0]]:
            values=[predictions[member][vid] for member in members];phase=[v['phase_s'] for v in values if v['phase_s'] is not None]
            bank[vid]=dict(probabilities=np.mean([v['probabilities'] for v in values],axis=0).tolist(),phase_s=np.mean(phase,axis=0).tolist() if phase else None)
        result[name]=bank
    return result,definitions


def score_profiles(items,records,bank,profiles):
    from src.cloud_scene_evaluation import score_record,metrics
    values={}
    for name,profile in profiles.items():
        scored=[];predictions={}
        for item in items:
            signal=bank[profile['ensemble']][item['video_id']]
            score,prediction=score_record(item,records[item['video_id']],signal['probabilities'],profile['high'],profile['cooldown_s'],signal.get('phase_s'),profile['phase_gate'],profile['decision'])
            scored.append(score);predictions[item['video_id']]=prediction
        values[name]=dict(metrics=metrics(scored),scored=scored,predictions=predictions)
    return values


def all_stages(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import torch
    from src.cloud_scene_evaluation import choose_validation
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if torch.cuda.device_count()<1:raise RuntimeError('Full stage needs free Kaggle GPU, never fall back to laptop')
    out=args.out
    if out.exists() and any(out.iterdir()):raise FileExistsError('Full run outputs already exist')
    out.mkdir(parents=True,exist_ok=True);config=json.loads(args.config.read_text());development=json.loads(args.development.read_text())['records'];protected=json.loads(args.protected_sources.read_text())['records']
    train={tuple(r['source']) for r in development if r['role']=='training'};val={tuple(r['source']) for r in development if r['role']=='validation'};held={tuple(r['source']) for r in protected}
    if train&val or (train|val)&held:raise ValueError('Source group leakage')
    if {r['declared_media_sha256'] for r in development}&{r['media_sha256'] for r in protected}:raise ValueError('Media byte overlap')
    new_json(out/'source_audit.json',dict(source_train_val_overlap=0,source_development_protected_overlap=0,media_SHA_overlap=0,camera_independence='provisional, not certified',final_feature_reads_for_selection=0))
    # Remote tests and real-video pilot precede full source dispatch in this session.
    subprocess.run([sys.executable,'scripts/maintenance/kaggle_multimodal_pilot.py','--manifest',str(args.pilot),'--out',str(out/'preflight'),'--clean-expert'],check=True)
    pilot_summary=json.loads((out/'preflight/summary.json').read_text())
    if pilot_summary.get('public_source_check',{}).get('status')!='HASH_VERIFIED':raise ValueError('Public pinned-source bytes are not verified; do not dispatch full batches')
    devices=min(2,torch.cuda.device_count());development_out=out/'development';development_out.mkdir()
    commands=[]
    for shard in range(devices):commands.append([sys.executable,'-u',__file__,'--stage','extract','--phase','development','--manifest',str(args.development),'--out',str(development_out/'features'),'--shard',str(shard),'--shards',str(devices)])
    spawn_and_wait(commands,development_out)
    actual=list((development_out/'features').glob('*.jsonl.gz'))
    if {p.name[:-9] for p in actual}!={r['video_id'] for r in development}:raise ValueError('Development cache scope mismatch')
    new_json(development_out/'feature_index.json',{p.name[:-9]:sha(p) for p in actual})
    training=out/'training';training.mkdir();commands=[]
    for shard in range(devices):commands.append([sys.executable,'-u','scripts/maintenance/train_multimodal_heads.py','--features',str(development_out/'features'),'--manifest',str(args.development),'--config',str(args.config),'--out',str(training/f'gpu{shard}'),'--shard',str(shard),'--shards',str(devices)])
    spawn_and_wait(commands,training)
    checkpoints=get_checkpoints(training)
    if len(checkpoints)!=len(config['modes'])*len(config['seeds']) or {(c['mode'],c['seed']) for c in checkpoints}!={(m,s) for m in config['modes'] for s in config['seeds']}:raise ValueError('Missing/duplicated paired checkpoints')
    validation=out/'validation';validation.mkdir();items=[r for r in development if r['role']=='validation'];records={r['video_id']:lines(development_out/'features'/(r['video_id']+'.jsonl.gz'))[0] for r in items}
    # Canonical deployment scorer is batch1 on the same Kaggle backend.
    predictions=predict(records,checkpoints)
    # Validate deployment batch1 against logged training-batch inference BEFORE test.
    import numpy as np
    parity=[]
    for path in training.glob('gpu*/validation_predictions.jsonl.gz'):
        for logged in lines(path):
            current=predictions[(logged['mode'],logged['seed'])][logged['video_id']]
            other=1/(1+np.exp(-np.asarray(logged['logits'],np.float64)))
            delta=float(np.max(np.abs(np.asarray(current['probabilities'])-other)))
            phase_delta=float(np.max(np.abs(np.asarray(current['phase_s'])-np.asarray(logged['phase_s'])))) if current['phase_s'] is not None else 0.
            parity.append(dict(mode=logged['mode'],seed=logged['seed'],video_id=logged['video_id'],max_probability_delta=delta,max_phase_delta_s=phase_delta))
    new_json(validation/'batch_probability_parity.json',dict(tolerance=1e-5,comparisons=parity,canonical_batch=1,scope='Same KaggleFP32 backend/input tensors, logged batch32 vsdeploymentbatch1. No CPU/laptop parity claim.'))
    if any(max(p['max_probability_delta'],p['max_phase_delta_s'])>1e-5 for p in parity):raise ValueError('Development numerical probability/phase tolerance exceeded; stop before final')
    bank,definitions=ensembles(predictions,config['modes'],config['seeds']);selection=choose_validation(items,records,bank)
    grid=selection.pop('grid');new_json(validation/'validation_grid.json',grid)
    for mode in config['modes']:
        keys=[k for k in grid if k.startswith(mode+'/')]
        best=max(keys,key=lambda k:(grid[k]['f1'] or 0.,-(grid[k]['false_alerts_per_hour'] or 0.),grid[k]['recall'] or 0.))
        parts=best.split('/');profile=dict(ensemble=mode,high=float(parts[1][1:]),cooldown_s=float(parts[2][1:]),phase_gate=bool(int(parts[3][-1])),decision=parts[4])
        selection.setdefault('per_architecture_profiles',{})[mode]=profile
    lock={**selection,'status':'LOCKED_BEFORE_FINAL_MEDIA_READ','locked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'ensemble_members':{k:[list(v) for v in members] for k,members in definitions.items()},'config_sha256':sha(args.config),'development_manifest_sha256':sha(args.development),
        'checkpoints_sha256':{p.relative_to(training).as_posix():sha(p) for p in training.glob('gpu*/*_seed*.jsonl.gz')},'test_feature_reads_for_selection':0,
        'canonical_scorer':'KaggleCUDA batch1 FP32; no laptop replay or batch changes after opening final','pipeline_source_sha256':sha(Path(__file__))}
    new_json(validation/'locked_configuration.json',lock);print('VALIDATION_LOCKED',json.dumps({'primary':selection['primary'],'metrics':selection['primary_metrics']}),flush=True)
    profiles={'Primary':lock['primary'],'Secondary':lock['secondary'],**lock['per_architecture_profiles']}
    profiles.update({'matched/'+mode:dict(ensemble=mode,high=.5,cooldown_s=1.5,phase_gate=False,decision='causal_peak') for mode in config['modes']})
    validation_scored=score_profiles(items,records,bank,profiles);new_json(validation/'profile_metrics.json',{k:v['metrics'] for k,v in validation_scored.items()})
    if any(v['metrics']['evaluable_events']!=124 or v['metrics']['negative_videos']!=10 for v in validation_scored.values()):raise ValueError('Validation GT/exposure scope changed')
    del records,predictions,bank;torch.cuda.empty_cache()
    # The final GT/source manifest is deliberately first opened only after lock.
    final=json.loads(args.final_manifest.read_text());final_dir=out/'final_features';final_dir.mkdir();commands=[]
    for shard in range(devices):commands.append([sys.executable,'-u',__file__,'--stage','extract','--phase','final','--manifest',str(args.final_manifest),'--lock',str(validation/'locked_configuration.json'),'--out',str(final_dir/'features'),'--shard',str(shard),'--shards',str(devices)])
    spawn_and_wait(commands,final_dir)
    final_records={r['video_id']:lines(final_dir/'features'/(r['video_id']+'.jsonl.gz'))[0] for r in final['records']};predictions=predict(final_records,checkpoints);bank,_=ensembles(predictions,config['modes'],config['seeds'])
    evaluation=out/'final';evaluation.mkdir();cohorts={};all_predictions={}
    for cohort,ids in final['cohorts'].items():
        cohort_items=[r for r in final['records'] if r['video_id'] in set(ids)]
        scored=score_profiles(cohort_items,final_records,bank,profiles);cohorts[cohort]={k:v['metrics'] for k,v in scored.items()}
        expected={'v033_cohort_c_strict':(26,76,3662.054),'e4_new_test_full':(217,9,237.24),'e4_new_test_temporal_clean':(217,3,None)}[cohort]
        for result in scored.values():
            metric=result['metrics']
            if (metric['evaluable_events'],metric['negative_videos'])!=expected[:2]:raise ValueError('Frozen final GT scope changed/censored: '+cohort)
            if expected[2] is not None and abs(metric['labeled_negative_seconds']-expected[2])>1e-6:raise ValueError('Frozen negative exposure differs: '+cohort)
        all_predictions[cohort]={k:v['predictions'] for k,v in scored.items()}
        with gzip.open(evaluation/(cohort+'_scored.jsonl.gz'),'xt',encoding='utf-8') as handle:
            for profile,result in scored.items():
                for record in result['scored']:handle.write(json.dumps(dict(profile=profile,**record))+'\n')
    cids=set(final['cohort_c_video_level_ids']);lookup={r['video_id']:r for r in final['records']};video_metrics={}
    for profile in ['Primary','Secondary']:
        p=profiles[profile];events={}
        from src.scene_visual_model import episodes_on_native_clock
        for vid in cids:
            signal=bank[p['ensemble']][vid];prob=signal['probabilities']
            if p['phase_gate']:prob=[x if 0<=t<=.75 else 0. for x,t in zip(prob,signal['phase_s'])]
            events[vid]=episodes_on_native_clock(final_records[vid],prob,final_records[vid]['native_pts_s'],p['high'],p['cooldown_s'],p['decision'])['events']
        tp=sum(bool(events[v]) and lookup[v]['is_positive'] for v in cids);fp=sum(bool(events[v]) and not lookup[v]['is_positive'] for v in cids)
        fn=sum(not events[v] and lookup[v]['is_positive'] for v in cids);tn=len(cids)-tp-fp-fn
        video_metrics[profile]=dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),accuracy=(tp+tn)/len(cids),scope='Supplementary any-emitted-event video classification, NOT strict impact metric')
    target={profile:all((cohorts[c][profile]['f1'] or 0.)>.5 for c in ['v033_cohort_c_strict','e4_new_test_full']) for profile in ['Primary','Secondary']}
    report=dict(status='FINAL_EVALUATION_COMPLETE',quality_target='StrictF1>0.50 on each requested cohort, not video accuracy',target_met=target,cohorts=cohorts,cohort_c_video_level=video_metrics,
        validation=selection,lock_sha256=sha(validation/'locked_configuration.json'),training_platform='Kaggle GPU',local_heavy_computation=False,
        scope='Consumed v033C102strict/107video and E4new226 plus220legacy-temporal-clean reference subsets. Not an untouched independent test. Selection and thresholds frozen before new final feature reads; sparse positive outside-window alerts stay unknown under the original protocol.',
        limitations='Author scene points/normals not uniformly human gold. Physical camera independence provisional. New pipeline includes different canonical RGB preprocessing, video encoder, source-clean appearance expert, labels/recipe and temporal heads; not a one-factor attribution against historicalE4. No guarantee target met.',
        source_labels='Frozen original GTframes and0.50s post-impact window; normal-video presentation-time exposure, not a certified real deployment exposure. No artificial one-event cap.')
    new_json(evaluation/'final_report.json',report)
    if args.legacy is not None:
        legacy=json.loads(args.legacy.read_text())
        new_json(evaluation/'legacy_and_new_comparison.json',dict(legacy=legacy,new=cohorts,
            comparability='Same historical cohort IDs and native annotated frames, strict0.50s post-impact policy and uncappedfinite events. Legacy artifact bytes/results remain unchanged. New preprocessing/featurebackbones/data/headrecipe all differ; do not attribute all delta to one factor. All cohorts already consumed reference, not pristine tests.'))
    with gzip.open(evaluation/'final_predictions.jsonl.gz','xt',encoding='utf-8') as handle:
        for cohort,by_profile in all_predictions.items():
            for profile,by_video in by_profile.items():
                for vid,value in by_video.items():handle.write(json.dumps(dict(cohort=cohort,profile=profile,video_id=vid,**value))+'\n')
    print('FINAL_COMPLETE',json.dumps(dict(target_met=target,primary={c:v['Primary'] for c,v in cohorts.items()})),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['all','extract'],default='all');parser.add_argument('--phase',choices=['development','final'],default='development');parser.add_argument('--manifest',type=Path);parser.add_argument('--lock',type=Path)
    parser.add_argument('--input',type=Path,default=Path('/kaggle/input'));parser.add_argument('--out',type=Path,required=True);parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1)
    for name in ['config','development','protected-sources','final-manifest','pilot','legacy']:parser.add_argument('--'+name,type=Path)
    args=parser.parse_args();extract_stage(args) if args.stage=='extract' else all_stages(args)
