"""Read-only finite past-window salience study on eighteen corrected generic heads."""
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
    if not args.completed_training_roots or args.training_only or args.training_arms or args.preflight_only:raise ValueError("Read-only salience study requires all18completed frozen models; no fitting permitted")
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':raise RuntimeError('Canonical CUBLAS setting required before torch import')
    import numpy as np
    import torch
    from scripts.maintenance.resume_multimodal_final import source_root
    import scripts.maintenance.kaggle_multimodal_pipeline as p
    from src.cloud_scene_evaluation import choose_validation
    from src.window_study_inference import mean_signals,parse_profile,select_rate_secondary,predict_device
    from src.generic_study_guard import validate_corrected_development,validate_generic_modes,ALLOWED_MODES,study_bank,training_partition
    from src.cloud_locked_finalization import evaluate_locked_final
    from src.causal_local_salience import salience_bank
    from src.multimodal_temporal_heads import make_head,features,pack_tensor,unpack_state,target,losses
    from src.window_event_loss import native_pair_masks,joint_window_nll
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    device=torch.device(args.device)
    if device.type=='cuda' and torch.cuda.device_count()<1:raise RuntimeError('Requested free Kaggle GPU unavailable; no automatic backend fallback')
    source=source_root(args.input);old_lock=json.loads((source/'validation/locked_configuration.json').read_text());old_inputs=json.loads((source.parent/'input_hashes.json').read_text())
    if old_lock['status']!='LOCKED_BEFORE_FINAL_MEDIA_READ' or old_lock['test_feature_reads_for_selection']!=0:raise ValueError('Invalid original validation lock')
    for name,path in [('development_manifest.json',args.original_development),('training_config.json',args.config),('protected_sources.json',args.protected_sources),('final_manifest.json',args.final_manifest),('legacy_metrics.json',args.legacy),('pilot_manifest.json',args.pilot)]:
        if p.sha(path)!=old_inputs[name]:raise ValueError('Original input metadata changed '+name)
    critical=['src/kaggle_multimodal.py','src/scene_visual_features.py','src/multimodal_temporal_heads.py','src/scene_visual_model.py','src/cloud_scene_evaluation.py','src/expanded_event_evaluator.py','src/explicit_video_decoder.py','scripts/maintenance/ffmpeg_pixel_contract.py']
    if any(p.sha(Path(name))!=old_inputs[name] for name in critical):raise ValueError('Frozen feature/scoring code changed')
    out=args.out
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True);development=json.loads(args.development.read_text())['records'];protected=json.loads(args.protected_sources.read_text())['records']
    correction=validate_corrected_development(json.loads(args.original_development.read_text())['records'],development);p.new_json(out/'known_camera_correction.json',correction)
    train_sources={tuple(r['source']) for r in development if r['role']=='training'};val_sources={tuple(r['source']) for r in development if r['role']=='validation'};held={tuple(r['source']) for r in protected}
    if train_sources&val_sources or (train_sources|val_sources)&held or {r['declared_media_sha256'] for r in development}&{r['media_sha256'] for r in protected}:raise ValueError('Protected source/SHA overlap')
    p.new_json(out/'source_audit.json',dict(train_val_overlap=0,development_protected_overlap=0,new_negative_labels=0,test_feature_reads_for_selection=0,scope='Source groups/bytes, physical-camera independence provisional'))
    # Bundle unit/import tests run here before any real fitting or final cache read.
    modules=['tests.test_window_event_loss','tests.test_multimodal_final_continuation','tests.test_multimodal_temporal_heads','tests.test_scene_visual_model','tests.test_window_study_inference','tests.test_generic_study_guard','tests.test_causal_local_salience']
    units=subprocess.run([sys.executable,'-m','unittest',*modules,'-v'],capture_output=True,text=True)
    (out/'unit_tests.log').write_text(units.stdout+units.stderr)
    if units.returncode:raise RuntimeError('Cloud study unit tests failed before fitting')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_local_salience_study;import scripts.maintenance.train_window_event_heads;assert 'torch' not in sys.modules;print('ISOLATED_STUDY_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True)
    (out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise RuntimeError('Study isolated import failed')
    original_config=json.loads(args.config.read_text());metrics=json.loads((source/'validation/profile_metrics.json').read_text())
    modes=sorted(ALLOWED_MODES,key=lambda m:(metrics[m]['f1'] or 0.,-(metrics[m]['false_alerts_per_hour'] or 0.),metrics[m]['recall'] or 0.),reverse=True)[:2];validate_generic_modes(modes);members=[[modes[0],seed] for seed in original_config['seeds']]
    config={**original_config,'modes':modes,'arms':['point_common','joint_window','joint_balanced'],'generic_confirmed_camera_correction':True,'excluded_training_video_ids':correction['removed_video_ids'],'forbidden_expert_inputs':'B0 appearance, derivative and B0 gate','camera_scope':'Known exposure removed; global physical camera independence still provisional, consumed references only','checkpoint_criterion':'Common class-balanced validation joint-window CE','label_anchor':'Original annotated native frame; scalar difference logged, no cache/GT mutation','new_negative_labels':0,'head_training_backend':'Kaggle CPU' if device.type=='cpu' else 'Kaggle GPU','feature_backend':'Immutable original Kaggle T4 generic prefix only; B0 columns provably unused'}
    config['arms']=training_partition(args.training_arms,args.training_only)
    if args.completed_training_roots and (args.training_only or args.training_arms):raise ValueError('Completed-arm merge cannot launch partial fitting')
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
    original_profile={**old_lock['per_architecture_profiles'][modes[0]],'ensemble':'baseline_v079'}
    replay=p.score_profiles(items,records,{'baseline_v079':baseline},{'original_primary':original_profile})['original_primary']['metrics']
    p.new_json(out/'original_generic_validation_control.json',dict(mode=modes[0],original_profile=old_lock['per_architecture_profiles'][modes[0]],expected=metrics[modes[0]],observed=replay,scope='Exact old per-architecture validation operator, not original fusion Primary; control only, never eligible for new final selection'))
    if replay!=metrics[modes[0]]:raise ValueError('Original canonical validation event replay differs; do not fit or retune')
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
    if args.preflight_only:
        p.new_json(out/'preflight_complete.json',dict(status='GENERIC_KNOWN_CAMERA_CORRECTION_PREFLIGHT_PASS',backend=str(device),modes=modes,training_video_smoke=4,optimizer_steps=2,new_experiment_fits=0,protected_feature_reads=0,generic_columns_gradient_isolation_test=True,correction=correction,scope='Engineering preflight only; not a model result or independent-camera certificate'))
        print('GENERIC_CORRECTED_PREFLIGHT_PASS',json.dumps(dict(modes=modes,backend=str(device))),flush=True)
        return
    training=out/'training';training.mkdir();devices=min(2,torch.cuda.device_count()) if device.type=='cuda' else 1;commands=[]
    if device.type=='cpu':
        ram=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')
        for limit in [Path('/sys/fs/cgroup/memory.max'),Path('/sys/fs/cgroup/memory/memory.limit_in_bytes')]:
            if limit.exists() and limit.read_text().strip().isdigit() and 0<int(limit.read_text())<2**60:ram=min(ram,int(limit.read_text()))
        devices=2 if ram>=24*1024**3 else 1
        p.new_json(out/'cpu_resource_decision.json',dict(memory_limit_bytes=ram,workers=devices,threads_per_worker=2,reason='Two workers only with >=24GiB due immutable feature tensors and normalization peak; no local work.'))
    for shard in range(devices):commands.append([sys.executable,'-u','scripts/maintenance/train_window_event_heads.py','--features',str(source/'development/features'),'--manifest',str(args.development),'--index',str(source/'development/feature_index.json'),'--input-hashes',str(source.parent/'input_hashes.json'),'--config',str(config_path),'--out',str(training/f'{device.type}{shard}'),'--device',str(device),'--shard',str(shard),'--shards',str(devices)])
    if args.completed_training_roots:
        import shutil
        seen=set();imports=[]
        for training_root in args.completed_training_roots:
            summary=json.loads((training_root/'training_complete.json').read_text())
            if summary['status']!='GENERIC_ARM_TRAINING_COMPLETE' or summary['protected_feature_reads']!=0 or summary['training_platform']!='Kaggle CPU':raise ValueError('Invalid completed CPU training source')
            if len(summary['arms'])!=1 or summary['arms'][0] in seen:raise ValueError('Duplicate/ambiguous training arm')
            arm=summary['arms'][0];seen.add(arm)
            if arm not in config['arms'] or summary['development_manifest_sha256']!=p.sha(args.development):raise ValueError('Imported data/arm differs')
            source_config=json.loads((training_root/'study_training_config.json').read_text())
            if {k:v for k,v in source_config.items() if k!='arms'}!={k:v for k,v in config.items() if k!='arms'}:raise ValueError('Paired numerical recipe/backend differs')
            for relative,digest in summary['checkpoint_archives_sha256'].items():
                if p.sha(training_root/'training'/relative)!=digest:raise ValueError('Imported checkpoint archive SHA changed')
            for folder in (training_root/'training').iterdir():
                if folder.is_dir():
                    if folder.name not in ['cpu0','cpu1']:raise ValueError('Unexpected imported CPU worker directory')
                    shutil.copytree(folder,training/(arm+'_'+folder.name))
                elif folder.suffix=='.log':shutil.copyfile(folder,training/(arm+'_'+folder.name))
            imports.append(dict(arm=arm,source=str(training_root),summary=summary))
        if seen!=set(config['arms']):raise ValueError('All three training arms required before validation selection')
        p.new_json(out/'imported_training_sources.json',dict(imports=imports,new_experiment_fits_in_merge=0))
    else:p.spawn_and_wait(commands,training)
    checkpoints=[]
    for path in training.glob('*/*_seed*.jsonl.gz'):checkpoints.extend(p.lines(path))
    if len(checkpoints)!=len(config['arms'])*len(modes)*3:raise ValueError('Missing paired fits')
    identities={(c['study_arm'],c['mode'],c['seed']) for c in checkpoints}
    if identities!={(a,m,s) for a in config['arms'] for m in modes for s in config['seeds']}:raise ValueError('Wrong/duplicate paired checkpoint identities')
    if any(c['source_manifest_sha256']!=p.sha(args.development) for c in checkpoints):raise ValueError('Model checkpoint was fitted on a different release')
    if args.training_only:
        p.new_json(out/'training_complete.json',dict(status='GENERIC_ARM_TRAINING_COMPLETE',arms=config['arms'],modes=modes,seeds=config['seeds'],completed_fits=len(checkpoints),protected_feature_reads=0,training_platform='Kaggle CPU' if device.type=='cpu' else 'Kaggle GPU',development_manifest_sha256=p.sha(args.development),checkpoint_archives_sha256={f.relative_to(training).as_posix():p.sha(f) for f in training.glob('*/*_seed*.jsonl.gz')},runtime=dict(torch=torch.__version__,numpy=np.__version__,python=sys.version,threads=torch.get_num_threads()),scope='Training and common validation checkpoint selection only; no new event threshold selection or protected cache reads. All3arms required for combined final.'))
        print('GENERIC_ARM_TRAINING_COMPLETE',json.dumps(dict(arms=config['arms'],fits=len(checkpoints))),flush=True)
        return
    def predict_study(current_records):
        result={}
        for arm in config['arms']:
            selected=[c for c in checkpoints if c['study_arm']==arm];predicted=predict_device(current_records,selected,str(device))
            for (mode,seed),values in predicted.items():
                for vid in values:values[vid]['timestamps_s']=current_records[vid]['timestamps_s']
                result[(arm,mode,seed)]=values
        return result
    predictions=predict_study(records);parity=[]
    for path in training.glob('*/validation_predictions.jsonl.gz'):
        for row in p.lines(path):
            current=predictions[(row['arm'],row['mode'],row['seed'])][row['video_id']];prob=1/(1+np.exp(-np.asarray(row['logits'],np.float64)))
            delta=float(np.max(np.abs(prob-np.asarray(current['probabilities']))));phase_delta=float(np.max(np.abs(np.asarray(current['phase_s'])-np.asarray(row['phase_s'])))) if current['phase_s'] is not None else 0.
            parity.append(dict(arm=row['arm'],mode=row['mode'],seed=row['seed'],video_id=row['video_id'],probability_delta=delta,phase_delta_s=phase_delta))
    if any(max(r['probability_delta'],r['phase_delta_s'])>1e-5 for r in parity):raise ValueError('Study batch32/batch1 development tolerance exceeded')
    bank,definitions=study_bank(predictions,config['arms'],modes,config['seeds'],clock)
    local_bank,local_definitions=salience_bank(predictions,config['arms'],modes,config['seeds'],records);eligible_local={k for k,v in local_definitions.items() if v['mature_observations']==18};bank.update({k:local_bank[k] for k in local_bank if k in eligible_local});definitions.update(local_definitions)
    selection=choose_validation(items,records,bank);grid=selection.pop('grid');selection=select_rate_secondary(selection,grid,.4);selection['local_salience_candidate_policy']='Only m18 is eligible; m0 deterministically starts q0=1 and is diagnostic only. Fixed finite W1/2/4/8, no null, no future, no one-event cap.'
    candidate_names=list(bank);bank.update(local_bank)
    candidate_profiles={}
    for name in candidate_names:
        keys=[k for k in grid if k.startswith(name+'/')];key=max(keys,key=lambda k:(grid[k]['f1'] or 0.,-(grid[k]['false_alerts_per_hour'] or 0.),grid[k]['recall'] or 0.));candidate_profiles[name]=parse_profile(key)
    profiles={'Primary':selection['primary'],'Secondary':selection['secondary'],**candidate_profiles}
    local_keys=[k for k in grid if k.split('/')[0] in eligible_local];best_local=max(local_keys,key=lambda k:(grid[k]['f1'] or 0.,-(grid[k]['false_alerts_per_hour'] or 0.),grid[k]['recall'] or 0.));local_profile=parse_profile(best_local)
    profiles['warmup_control_m18']=local_profile;profiles['warmup_control_m0']={**local_profile,'ensemble':local_profile['ensemble'].removesuffix('_m18')+'_m0'};profiles['relative_score_control_raw']={**local_profile,'ensemble':local_profile['ensemble'].split('__salience')[0]+'__raw'}
    profiles.update({f'matched_level__{name}':dict(ensemble=name,high=.5,cooldown_s=1.5,phase_gate=False,decision='level') for name in bank})
    profiles.update({f'matched_peak__{name}':dict(ensemble=name,high=.5,cooldown_s=1.5,phase_gate=False,decision='causal_peak') for name in bank})
    validation=out/'validation';validation.mkdir();p.new_json(validation/'validation_grid.json',grid);p.new_json(validation/'batch_probability_parity.json',dict(tolerance=1e-5,comparisons=parity))
    lock={**selection,'status':'LOCKED_BEFORE_FINAL_MEDIA_READ','locked_at':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),'test_feature_reads_for_selection':0,'config_sha256':p.sha(config_path),'development_manifest_sha256':p.sha(args.development),'profiles':profiles,'ensemble_members':definitions,'old_baseline_members':members,'new_checkpoints_sha256':{f.relative_to(training).as_posix():p.sha(f) for f in training.glob('*/*_seed*.jsonl.gz')},'pipeline_source_sha256':p.sha(Path(__file__))}
    lock_path=validation/'locked_configuration.json';p.new_json(lock_path,lock);p.new_json(validation/'profile_metrics.json',{k:v['metrics'] for k,v in p.score_profiles(items,records,bank,profiles).items()})
    print('STUDY_VALIDATION_LOCKED',json.dumps(dict(primary=selection['primary'],primary_metrics=selection['primary_metrics'],secondary=selection['secondary'],secondary_metrics=selection['secondary_metrics'])),flush=True)
    del records,predictions,bank;torch.cuda.empty_cache()
    # Existing protected features are opened only AFTER the new validation lock.
    final=json.loads(args.final_manifest.read_text());final_records={}
    expected_archives={}
    for summary_path in (source/'final_features').glob('final_shard*_summary.json'):
        for record in json.loads(summary_path.read_text())['records']:expected_archives[record['video_id']]=record['sha256']
    if set(expected_archives)!={r['video_id'] for r in final['records']}:raise ValueError('Frozen333 reference archive SHA index incomplete')
    continuation_root=args.input/'notebooks/laqun0211/dacn-e4-multimodal-continuation-v079/results/full'
    continuation_sources=json.loads((continuation_root/'final_feature_sources.json').read_text()) if (continuation_root/'final_feature_sources.json').is_file() else None
    for item in final['records']:
        name=item['video_id'];path=source/'final_features/features'/(name+'.jsonl.gz')
        if continuation_sources is not None:
            location=continuation_sources[name]
            if location['kernel']=='laqun0211/dacn-e4-multimodal-full-v079/1':path=source.parent.parent/location['file']
            else:path=continuation_root.parent.parent/location['file']
            if p.sha(path)!=location['sha256']:raise ValueError('Final union feature SHA changed')
        if p.sha(path)!=expected_archives[name]:raise ValueError('Original reference archive SHA changed')
        r=p.lines(path)[0]
        if r['role']!='protected_final' or r['media_sha256']!=item['declared_media_sha256'] or r['feature_producer_sha256']!=old_inputs['src/kaggle_multimodal.py']:raise ValueError('Final feature lineage changed')
        final_records[item['video_id']]=r
    predictions=predict_study(final_records);old_final=predict_device(final_records,[c for c in old_used if c['mode']=='clock_gru'],str(device));clock=mean_signals([old_final[('clock_gru',seed)] for seed in original_config['seeds']]);bank,_=study_bank(predictions,config['arms'],modes,config['seeds'],clock);extra,_=salience_bank(predictions,config['arms'],modes,config['seeds'],final_records);bank.update(extra)
    provenance=dict(status='FROZEN_GENERIC_FINITE_PAST_SALIENCE_STUDY',new_model_training=False,score_semantics='Relative temporal salience conditional on observed finite past/current context, not a calibrated accident posterior',source_feature_kernel='laqun0211/dacn-e4-multimodal-full-v079/1',new_cnn_extraction=False,new_negative_labels=False,architecture_selection='Top2 ALLOWED generic-only modes by original validation fixed-profile F1/FPhr/Recall, before any new fit; expert/fusion candidates prohibited',old_baseline_replay_equal=True,training_platform='Kaggle CPU' if device.type=='cpu' else 'Kaggle GPU',checkpoint_policy_change='Shared joint-window validation CE for point/joint/balanced arms; v079 old point-CE-selected reference kept separate.',decision_policy_factor='Secondary normalFP/hr subjectRecall>=.40 preregistered from validation diagnostics; matched level/peak profiles reported separately.',scope='Confirmed TAD trainbg41/Cbg1 exposure removed and B0 expert/derivative/gates prohibited. 14newnormal candidates remain quarantined. Current known-case correction does NOT certify0global camera/pretrain overlap or restore untouched test. All coefficients select VAL, sameGT/window/uncapped events. Matched objective and raw/causal-contrast controls retained; no best-test selection.')
    report=evaluate_locked_final(args,final,final_records,[],original_config,profiles,selection,lock_path,out,provenance,bank_override=bank)
    supplements={}
    for cohort,ids in final['cohorts'].items():
        cohort_items=[r for r in final['records'] if r['video_id'] in set(ids)];by_profile={}
        for profile_name in ['Primary','Secondary','warmup_control_m0','warmup_control_m18','relative_score_control_raw']:
            definition=definitions.get(profiles[profile_name]['ensemble'],{});mature=definition.get('mature_observations',0);blind=0.;forced_misses=0
            for item in cohort_items:
                record=final_records[item['video_id']];native=record['native_pts_s'];times=record['timestamps_s'];duration=float(item.get('declared_duration_s') or item.get('duration_s') or native[-1]+(native[-1]-native[-2] if len(native)>1 else .04))
                if not item['is_positive'] and mature:blind+=min(duration,max(0.,times[mature-1]-native[0])) if len(times)>=mature else duration
                if item['is_positive'] and mature:
                    onset=int(item.get('point_frame',item.get('impact_frame')));earliest=times[mature] if len(times)>mature else float('inf');forced_misses+=native[onset]+.5<earliest-1e-9
            metric=report['cohorts'][cohort][profile_name];active=metric['labeled_negative_seconds']-blind;by_profile[profile_name]=dict(mature_observations=mature,locked_protocol_normal_seconds=metric['labeled_negative_seconds'],warmup_blind_normal_seconds=blind,active_normal_seconds=active,fp_per_active_hour=metric['false_alerts']*3600/active if active>0 else None,positive_events_structurally_missed_by_warmup=forced_misses,scope='Supplement only; ALL originalGT/FN/full-exposure FP/hour remain unchanged in locked protocol metrics.')
        supplements[cohort]=by_profile
    p.new_json(out/'final/warmup_exposure_supplement.json',supplements)
    old_report=source/'final/final_report.json'
    if old_report.exists():p.new_json(out/'final/v079_and_window_comparison.json',dict(old=json.loads(old_report.read_text())['cohorts'],new=report['cohorts'],selection='Both configurations selected validation-only; no best-test selection.'))
    return report


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--input',type=Path,default=Path('/kaggle/input'));q.add_argument('--out',type=Path,required=True);q.add_argument('--device',choices=['cuda:0','cpu'],default='cuda:0');q.add_argument('--preflight-only',action='store_true');q.add_argument('--training-only',action='store_true');q.add_argument('--training-arms');q.add_argument('--completed-training-roots',type=Path,nargs='*',default=[])
    for name in ['config','development','original-development','protected-sources','final-manifest','legacy','pilot']:q.add_argument('--'+name,type=Path,required=True)
    run(q.parse_args())
