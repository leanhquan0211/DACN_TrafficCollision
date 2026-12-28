"""Validation-selected paired objective study, reusing immutable v079 GPU features."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':raise RuntimeError('Canonical CUBLAS setting required before torch import')
    import numpy as np
    import torch
    from scripts.maintenance.resume_multimodal_final import source_root
    import scripts.maintenance.kaggle_multimodal_pipeline as p
    from src.cloud_scene_evaluation import choose_validation
    from src.window_study_inference import mean_signals,study_ensembles,parse_profile,select_rate_secondary,predict_device
    from src.cloud_locked_finalization import evaluate_locked_final
    from src.multimodal_temporal_heads import make_head,features,pack_tensor,unpack_state,target,losses
    from src.window_event_loss import native_pair_masks,joint_window_nll
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    device=torch.device(args.device)
    if device.type=='cuda' and torch.cuda.device_count()<1:raise RuntimeError('Requested free Kaggle GPU unavailable; no automatic backend fallback')
    source=source_root(args.input);old_lock=json.loads((source/'validation/locked_configuration.json').read_text());old_inputs=json.loads((source.parent/'input_hashes.json').read_text())
    if old_lock['status']!='LOCKED_BEFORE_FINAL_MEDIA_READ' or old_lock['test_feature_reads_for_selection']!=0:raise ValueError('Invalid original validation lock')
    for name,path in [('development_manifest.json',args.development),('training_config.json',args.config),('protected_sources.json',args.protected_sources),('final_manifest.json',args.final_manifest),('legacy_metrics.json',args.legacy),('pilot_manifest.json',args.pilot)]:
        if p.sha(path)!=old_inputs[name]:raise ValueError('Original input metadata changed '+name)
    critical=['src/kaggle_multimodal.py','src/scene_visual_features.py','src/multimodal_temporal_heads.py','src/scene_visual_model.py','src/cloud_scene_evaluation.py','src/expanded_event_evaluator.py','src/explicit_video_decoder.py','scripts/maintenance/ffmpeg_pixel_contract.py']
    if any(p.sha(Path(name))!=old_inputs[name] for name in critical):raise ValueError('Frozen feature/scoring code changed')
    out=args.out
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True);development=json.loads(args.development.read_text())['records'];protected=json.loads(args.protected_sources.read_text())['records']
    train_sources={tuple(r['source']) for r in development if r['role']=='training'};val_sources={tuple(r['source']) for r in development if r['role']=='validation'};held={tuple(r['source']) for r in protected}
    if train_sources&val_sources or (train_sources|val_sources)&held or {r['declared_media_sha256'] for r in development}&{r['media_sha256'] for r in protected}:raise ValueError('Protected source/SHA overlap')
    p.new_json(out/'source_audit.json',dict(train_val_overlap=0,development_protected_overlap=0,new_negative_labels=0,test_feature_reads_for_selection=0,scope='Source groups/bytes, physical-camera independence provisional'))
    # Bundle unit/import tests run here before any real fitting or final cache read.
    modules=['tests.test_window_event_loss','tests.test_multimodal_final_continuation','tests.test_multimodal_temporal_heads','tests.test_scene_visual_model','tests.test_window_study_inference']
    units=subprocess.run([sys.executable,'-m','unittest',*modules,'-v'],capture_output=True,text=True)
    (out/'unit_tests.log').write_text(units.stdout+units.stderr)
    if units.returncode:raise RuntimeError('Cloud study unit tests failed before fitting')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_window_objective_study;import scripts.maintenance.train_window_event_heads;assert 'torch' not in sys.modules;print('ISOLATED_STUDY_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True)
    (out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise RuntimeError('Study isolated import failed')
    original_config=json.loads(args.config.read_text());metrics=json.loads((source/'validation/profile_metrics.json').read_text());members=old_lock['ensemble_members'][old_lock['primary']['ensemble']]
    modes=list(dict.fromkeys(member[0] for member in members))
    if len(modes)==1:
        choices=[m for m in original_config['modes'] if m not in modes+['clock_gru']]
        modes.append(max(choices,key=lambda m:(metrics[m]['f1'] or 0.,-(metrics[m]['false_alerts_per_hour'] or 0.),metrics[m]['recall'] or 0.)))
    modes=modes[:2];config={**original_config,'modes':modes,'arms':['point_common','joint_window','joint_balanced'],'checkpoint_criterion':'Common class-balanced validation joint-window CE','label_anchor':'Original annotated native frame; scalar difference logged, no cache/GT mutation','new_negative_labels':0,'head_training_backend':'Kaggle CPU' if device.type=='cpu' else 'Kaggle GPU','feature_backend':'Immutable original Kaggle T4 features'}
    config_path=out/'study_training_config.json';p.new_json(config_path,config)
    index=json.loads((source/'development/feature_index.json').read_text());items=[r for r in development if r['role']=='validation'];records={}
    for item in items:
        path=source/'development/features'/(item['video_id']+'.jsonl.gz')
        if p.sha(path)!=index[item['video_id']]:raise ValueError('Validation cache SHA changed')
        records[item['video_id']]=p.lines(path)[0]
    old_checkpoints=p.get_checkpoints(source/'training')
    for name,digest in old_lock['checkpoints_sha256'].items():
        if p.sha(source/'training'/name)!=digest:raise ValueError('Original model checkpoint changed')
    wanted={tuple(m) for m in members}|{('clock_gru',seed) for seed in original_config['seeds']};old_used=[c for c in old_checkpoints if (c['mode'],c['seed']) in wanted]
    old_prediction=predict_device(records,old_used,str(device));baseline=mean_signals([old_prediction[tuple(m)] for m in members]);clock=mean_signals([old_prediction[('clock_gru',seed)] for seed in original_config['seeds']])
    original_profile={**old_lock['primary'],'ensemble':'baseline_v079'}
    replay=p.score_profiles(items,records,{'baseline_v079':baseline},{'original_primary':original_profile})['original_primary']['metrics']
    if replay!=old_lock['primary_metrics']:raise ValueError('Original canonical validation event replay differs; do not fit or retune')
    # Actual development-video-derived cache smoke, not fabricated fixture metrics.
    pilot_items=json.loads(args.pilot.read_text())['records'];smoke_records=[]
    for item in pilot_items:
        path=source/'preflight'/(item['video_id']+'.jsonl.gz');r=p.lines(path)[0]
        if r['role']!='training' or tuple(r['source']) not in train_sources or r['media_sha256']!=item['declared_media_sha256']:raise ValueError('Smoke must use project training media only')
        smoke_records.append(r)
    raw=[features(r) for r in smoke_records];lengths=[len(x) for x in raw];shape=(len(raw),max(lengths));x=torch.zeros(*shape,raw[0].shape[1],device=device);pairs=torch.zeros(shape,dtype=torch.bool,device=device);window=torch.zeros_like(pairs);positive=torch.tensor([r['status']=='accepted_point' for r in smoke_records],device=device)
    for j,(r,array) in enumerate(zip(smoke_records,raw)):
        x[j,:len(array)]=torch.from_numpy(np.clip(array,-10,10)).to(device);v,w=native_pair_masks(r,r['point_timestamp_s'] if positive[j] else None);pairs[j,:len(array)]=torch.tensor(v,device=device);window[j,:len(array)]=torch.tensor(w,device=device)
    model=make_head(modes[0],64).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    for _ in range(2):
        optimizer.zero_grad();logits,_=model(x);value=joint_window_nll(logits,pairs,window,positive,'balanced');value.backward()
        if not torch.isfinite(value) or any(not torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None):raise ValueError('Real-cache smoke gradient nonfinite')
        optimizer.step()
    state={k:pack_tensor(v) for k,v in model.state_dict().items()};restored=unpack_state(state)
    if any(not torch.equal(v.cpu(),restored[k]) for k,v in model.state_dict().items()):raise ValueError('Smoke checkpoint roundtrip failed')
    p.new_json(out/'real_cache_smoke.json',dict(status='REAL_DEVELOPMENT_VIDEO_CACHE_FORWARD_BACKWARD_STATE_PASS',videos=4,optimizer_steps=2,scope='Engineering smoke only, not a trained experiment or validation score',pixel_decoder='Unchanged immutable v079 real-video preflight lineage; no new CNN extraction'))
    del model,optimizer,x,raw,smoke_records;torch.cuda.empty_cache()
    training=out/'training';training.mkdir();devices=min(2,torch.cuda.device_count()) if device.type=='cuda' else 1;commands=[]
    if device.type=='cpu':
        ram=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')
        for limit in [Path('/sys/fs/cgroup/memory.max'),Path('/sys/fs/cgroup/memory/memory.limit_in_bytes')]:
            if limit.exists() and limit.read_text().strip().isdigit() and 0<int(limit.read_text())<2**60:ram=min(ram,int(limit.read_text()))
        devices=2 if ram>=24*1024**3 else 1
        p.new_json(out/'cpu_resource_decision.json',dict(memory_limit_bytes=ram,workers=devices,threads_per_worker=2,reason='Two workers only with >=24GiB due immutable feature tensors and normalization peak; no local work.'))
    for shard in range(devices):commands.append([sys.executable,'-u','scripts/maintenance/train_window_event_heads.py','--features',str(source/'development/features'),'--manifest',str(args.development),'--index',str(source/'development/feature_index.json'),'--input-hashes',str(source.parent/'input_hashes.json'),'--config',str(config_path),'--out',str(training/f'{device.type}{shard}'),'--device',str(device),'--shard',str(shard),'--shards',str(devices)])
    p.spawn_and_wait(commands,training);checkpoints=[]
    for path in training.glob('*/*_seed*.jsonl.gz'):checkpoints.extend(p.lines(path))
    if len(checkpoints)!=len(config['arms'])*len(modes)*3:raise ValueError('Missing paired fits')
    def predict_study(current_records):
        result={}
        for arm in config['arms']:
            selected=[c for c in checkpoints if c['study_arm']==arm];predicted=predict_device(current_records,selected,str(device))
            for (mode,seed),values in predicted.items():result[(arm,mode,seed)]=values
        return result
    predictions=predict_study(records);parity=[]
    for path in training.glob('*/validation_predictions.jsonl.gz'):
        for row in p.lines(path):
            current=predictions[(row['arm'],row['mode'],row['seed'])][row['video_id']];prob=1/(1+np.exp(-np.asarray(row['logits'],np.float64)))
            delta=float(np.max(np.abs(prob-np.asarray(current['probabilities']))));phase_delta=float(np.max(np.abs(np.asarray(current['phase_s'])-np.asarray(row['phase_s'])))) if current['phase_s'] is not None else 0.
            parity.append(dict(arm=row['arm'],mode=row['mode'],seed=row['seed'],video_id=row['video_id'],probability_delta=delta,phase_delta_s=phase_delta))
    if any(max(r['probability_delta'],r['phase_delta_s'])>1e-5 for r in parity):raise ValueError('Study batch32/batch1 development tolerance exceeded')
    bank,definitions=study_ensembles(predictions,config['arms'],modes,config['seeds'],baseline,clock);selection=choose_validation(items,records,bank);grid=selection.pop('grid');selection=select_rate_secondary(selection,grid,.4)
    candidate_profiles={}
    for name in bank:
        keys=[k for k in grid if k.startswith(name+'/')];key=max(keys,key=lambda k:(grid[k]['f1'] or 0.,-(grid[k]['false_alerts_per_hour'] or 0.),grid[k]['recall'] or 0.));candidate_profiles[name]=parse_profile(key)
    profiles={'Primary':selection['primary'],'Secondary':selection['secondary'],**candidate_profiles}
    profiles.update({f'matched_level__{name}':dict(ensemble=name,high=.5,cooldown_s=1.5,phase_gate=False,decision='level') for name in bank})
    profiles.update({f'matched_peak__{name}':dict(ensemble=name,high=.5,cooldown_s=1.5,phase_gate=False,decision='causal_peak') for name in bank})
    validation=out/'validation';validation.mkdir();p.new_json(validation/'validation_grid.json',grid);p.new_json(validation/'batch_probability_parity.json',dict(tolerance=1e-5,comparisons=parity))
    lock={**selection,'status':'LOCKED_BEFORE_FINAL_MEDIA_READ','locked_at':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),'test_feature_reads_for_selection':0,'config_sha256':p.sha(config_path),'development_manifest_sha256':p.sha(args.development),'profiles':profiles,'ensemble_members':definitions,'old_baseline_members':members,'new_checkpoints_sha256':{f.relative_to(training).as_posix():p.sha(f) for f in training.glob('*/*_seed*.jsonl.gz')},'pipeline_source_sha256':p.sha(Path(__file__))}
    lock_path=validation/'locked_configuration.json';p.new_json(lock_path,lock);p.new_json(validation/'profile_metrics.json',{k:v['metrics'] for k,v in p.score_profiles(items,records,bank,profiles).items()})
    print('STUDY_VALIDATION_LOCKED',json.dumps(dict(primary=selection['primary'],primary_metrics=selection['primary_metrics'],secondary=selection['secondary'],secondary_metrics=selection['secondary_metrics'])),flush=True)
    del records,predictions,bank;torch.cuda.empty_cache()
    # Existing protected features are opened only AFTER the new validation lock.
    final=json.loads(args.final_manifest.read_text());final_records={}
    continuation_root=args.input/'notebooks/laqun0211/dacn-e4-multimodal-continuation-v079/results/full'
    continuation_sources=json.loads((continuation_root/'final_feature_sources.json').read_text()) if (continuation_root/'final_feature_sources.json').is_file() else None
    for item in final['records']:
        name=item['video_id'];path=source/'final_features/features'/(name+'.jsonl.gz')
        if continuation_sources is not None:
            location=continuation_sources[name]
            if location['kernel']=='laqun0211/dacn-e4-multimodal-full-v079/1':path=source.parent.parent/location['file']
            else:path=continuation_root.parent.parent/location['file']
            if p.sha(path)!=location['sha256']:raise ValueError('Final union feature SHA changed')
        r=p.lines(path)[0]
        if r['role']!='protected_final' or r['media_sha256']!=item['declared_media_sha256'] or r['feature_producer_sha256']!=old_inputs['src/kaggle_multimodal.py']:raise ValueError('Final feature lineage changed')
        final_records[item['video_id']]=r
    predictions=predict_study(final_records);old_final=predict_device(final_records,old_used,str(device));baseline=mean_signals([old_final[tuple(m)] for m in members]);clock=mean_signals([old_final[('clock_gru',s)] for s in original_config['seeds']]);bank,_=study_ensembles(predictions,config['arms'],modes,config['seeds'],baseline,clock)
    provenance=dict(status='PAIRED_WINDOW_OBJECTIVE_STUDY',source_feature_kernel='laqun0211/dacn-e4-multimodal-full-v079/1',new_cnn_extraction=False,new_negative_labels=False,architecture_selection='Original validation Primary component(s) plus next best non-clock validation architecture',old_baseline_replay_equal=True,training_platform='Kaggle CPU' if device.type=='cpu' else 'Kaggle GPU',checkpoint_policy_change='Shared joint-window validation CE for point/joint/balanced arms; v079 old point-CE-selected reference kept separate.',decision_policy_factor='Secondary normalFP/hr subjectRecall>=.40 preregistered from validation diagnostics; matched level/peak profiles reported separately.',scope='No new/test-driven threshold or GT change. Paired arms share explicit backend; comparison to old GPU selected model includes backend/checkpoint changes. Existing consumed reference cohorts; normal source/domain/camera limits remain.')
    report=evaluate_locked_final(args,final,final_records,[],original_config,profiles,selection,lock_path,out,provenance,bank_override=bank)
    old_report=source/'final/final_report.json'
    if old_report.exists():p.new_json(out/'final/v079_and_window_comparison.json',dict(old=json.loads(old_report.read_text())['cohorts'],new=report['cohorts'],selection='Both configurations selected validation-only; no best-test selection.'))
    return report


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--input',type=Path,default=Path('/kaggle/input'));q.add_argument('--out',type=Path,required=True);q.add_argument('--device',choices=['cuda:0','cpu'],default='cuda:0')
    for name in ['config','development','protected-sources','final-manifest','legacy','pilot']:q.add_argument('--'+name,type=Path,required=True)
    run(q.parse_args())
