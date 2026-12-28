"""Training-only frozen-head density fitting; validation lock before reference use."""
from __future__ import annotations
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    import torch
    import scripts.maintenance.kaggle_multimodal_pipeline as p
    from src.latent_density_gate import fit_density,ensemble_density,gate_scores,predict_hidden
    from src.causal_score_contrast import contrast_scores,cached_dense_b0,gated_scores
    from src.multimodal_temporal_heads import target
    from src.window_study_inference import mean_signals,select_rate_secondary
    from src.cloud_scene_evaluation import choose_validation
    from src.cloud_locked_finalization import evaluate_locked_final
    torch.set_num_threads(2);out=args.out
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    source=args.input/'notebooks/laqun0211/dacn-e4-output-republish-v087/results/full'
    if not source.exists():source=args.input/'dacn-e4-output-republish-v087/results/full'
    old_inputs=json.loads((source.parent/'input_hashes.json').read_text());original=json.loads((source/'validation/locked_configuration.json').read_text());base_lock=json.loads(args.reference_lock.read_text())
    if base_lock['status']!='LOCKED_BEFORE_FINAL_MEDIA_READ' or base_lock['test_feature_reads_for_selection']!=0:raise ValueError('Invalid previous validation lock')
    if base_lock['original_lock_sha256']!=p.sha(source/'validation/locked_configuration.json'):raise ValueError('Original model lock changed')
    for name,path in [('development_manifest.json',args.development),('final_manifest.json',args.final_manifest),('legacy_metrics.json',args.legacy)]:
        if p.sha(path)!=old_inputs[name]:raise ValueError('Frozen metadata changed')
    for name in ['src/multimodal_temporal_heads.py','src/cloud_scene_evaluation.py','src/expanded_event_evaluator.py','src/scene_visual_model.py']:
        if p.sha(Path(name))!=old_inputs[name]:raise ValueError('Frozen feature/event code changed')
    units=subprocess.run([sys.executable,'-m','unittest','tests.test_latent_density_gate','tests.test_causal_score_contrast','tests.test_window_study_inference','tests.test_multimodal_final_continuation','-v'],capture_output=True,text=True);(out/'unit_tests.log').write_text(units.stdout+units.stderr)
    if units.returncode:raise ValueError('Density units failed before real fitting')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_latent_density_study;assert 'torch' not in sys.modules;print('ISOLATED_DENSITY_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True);(out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise ValueError('Isolated density import failed')
    dev=json.loads(args.development.read_text())['records'];protected=json.loads(args.protected_sources.read_text())['records'];index=json.loads((source/'development/feature_index.json').read_text());train=[r for r in dev if r['role']=='training'];items=[r for r in dev if r['role']=='validation']
    ts={tuple(r['source']) for r in train};vs={tuple(r['source']) for r in items};held={tuple(r['source']) for r in protected}
    if ts&vs or (ts|vs)&held or {r['declared_media_sha256'] for r in dev}&{r['media_sha256'] for r in protected}:raise ValueError('Source/SHA overlap')
    members=base_lock['frozen_model_members'];seeds=[m[1] for m in members]
    if len(members)!=3 or len({m[0] for m in members})!=1:raise ValueError('Expected frozen single-architecture three-seed primary')
    config=json.loads(args.config.read_text());wanted={tuple(m) for m in members}|{('clock_gru',s) for s in config['seeds']};checkpoints=p.get_checkpoints(source/'training');selected=[c for c in checkpoints if (c['mode'],c['seed']) in wanted]
    for name,digest in original['checkpoints_sha256'].items():
        if p.sha(source/'training'/name)!=digest:raise ValueError('Frozen model archive changed')
    def load(rows):
        result={}
        for item in rows:
            path=source/'development/features'/(item['video_id']+'.jsonl.gz')
            if p.sha(path)!=index[item['video_id']]:raise ValueError('Development archive changed')
            r=p.lines(path)[0]
            if r['role']!=item['role'] or r['source']!=item['source'] or r['media_sha256']!=item['declared_media_sha256'] or r['clean_expert_sha256']!='7caf2c19bb75c2d36e78d4de8886fc33e76af3819d8c488728c25e2e722c9929' or r['schema']!='kaggle_multimodal_cleanexpert_f16_v3' or r['feature_producer_sha256']!=old_inputs['src/kaggle_multimodal.py']:raise ValueError('Feature/label lineage changed')
            result[item['video_id']]=r
        return result
    def base_signals(predictions,records):
        result={};dense={v:cached_dense_b0(r) for v,r in records.items()}
        for label in ['primary','secondary']:
            profile=base_lock[label];definition=base_lock['operator_definitions'][profile['ensemble']];values={}
            for vid,r in records.items():
                signals=[predictions[tuple(m)][vid] for m in members];tau=definition['tau_s'];a=[s['probabilities'] if tau is None else contrast_scores(s['logits'],r['timestamps_s'],tau) for s in signals]
                values[vid]=dict(probabilities=gated_scores(np.mean(a,axis=0).tolist(),dense[vid],definition['dense_clean_b0_f16_gate']),phase_s=None)
            result[label]=values
        return result
    records=load(items);prediction,hidden=predict_hidden(records,selected);bases=base_signals(prediction,records)
    controls={k.title():{**base_lock[k],'ensemble':k} for k in ['primary','secondary']};control=p.score_profiles(items,records,bases,controls)
    if any(control[k.title()]['metrics']!=base_lock[k+'_metrics'] for k in ['primary','secondary']):raise ValueError('Original v092 validation control differs')
    # Prefix replay is a real training-video cache smoke before fitting, not a final probe.
    smoke_cp=next(c for c in selected if (c['mode'],c['seed'])==tuple(members[0]));smoke=load(train[:1]);vid=next(iter(smoke));full,full_h=predict_hidden(smoke,[smoke_cp]);short={**smoke[vid]};n=min(18,len(short['timestamps_s']))
    import base64
    short['features_f16_b64']=base64.b64encode(base64.b64decode(short['features_f16_b64'])[:n*3844*2]).decode('ascii')
    for key in ['timestamps_s','source_timestamps_s','frame_indices']: 
        if key in short:short[key]=short[key][:n]
    prefix,prefix_h=predict_hidden({vid:short},[smoke_cp]);key=(smoke_cp['mode'],smoke_cp['seed']);delta=float(np.max(np.abs(prefix_h[key][vid]-full_h[key][vid][:n])))
    if delta>1e-5:raise ValueError('Frozen causal latent prefix parity failed')
    p.new_json(out/'real_cache_smoke.json',dict(status='REAL_TRAIN_VIDEO_LATENT_PREFIX_PASS',maximum_hidden_delta=delta,tolerance=1e-5,old_v092_validation_event_control_equal=True))
    training=load(train);train_cp=[c for c in selected if (c['mode'],c['seed']) in {tuple(m) for m in members}];_,train_h=predict_hidden(training,train_cp);models={};positive_ids=[];normal_ids=[]
    for vid,r in training.items():
        if r['status']=='accepted_author_normal_clip':normal_ids.append(vid)
        elif r['status']=='accepted_point' and target(r) is not None:positive_ids.append(vid)
        elif r['status']!='accepted_point':raise ValueError('Unknown clips cannot become normal')
    for mode,seed in members:models[seed]=fit_density([train_h[(mode,seed)][vid][target(training[vid])] for vid in positive_ids],[train_h[(mode,seed)][vid] for vid in normal_ids],.1)
    point_h={seed:np.stack([train_h[(mode,seed)][v][target(training[v])] for v in positive_ids]) for mode,seed in members};td,tm=ensemble_density(point_h,models)
    definitions={'unfiltered':dict(maximum_distance=None,minimum_margin=None)}
    for q in [.90,.95,.99,1.]:definitions['distance'+str(q)]=dict(maximum_distance=float(np.quantile(td,q)),minimum_margin=None)
    for q in [0.,.05,.1,.25]:definitions['margin'+str(q)]=dict(maximum_distance=None,minimum_margin=float(np.quantile(tm,q)))
    for qd in [.95,.99]:
        for qm in [0.,.1]:definitions['joint'+str(qd)+'_'+str(qm)]=dict(maximum_distance=float(np.quantile(td,qd)),minimum_margin=float(np.quantile(tm,qm)))
    p.new_json(out/'density_models.json',dict(models=models,definitions=definitions,fit_positive_points=len(positive_ids),fit_normal_clips=len(normal_ids),fit_roles=['training'],validation_used_for_moments=False,normal_label_scope='Frozen author-normal clips only; outside positive point remains unknown',covariance='Shared class-balanced, normal-clip-balanced; shrink0.1 fixed before fitting',fit_platform='Kaggle CPU closed-form; no neural optimization/epochs'))
    del training,train_h,point_h
    def density_bank(bases,current_h,current_records):
        distances={v:ensemble_density({seed:current_h[(mode,seed)][v] for mode,seed in members},models) for v in current_records};bank={}
        for label,signals in bases.items():
            for name,d in definitions.items():bank[label+'__'+name]={v:dict(probabilities=gate_scores(s['probabilities'],*distances[v],**d),phase_s=None) for v,s in signals.items()}
        return bank
    bank=density_bank(bases,hidden,records);bank['clock_gru']=mean_signals([prediction[('clock_gru',s)] for s in config['seeds']]);selection=choose_validation(items,records,bank);grid=selection.pop('grid');selection=select_rate_secondary(selection,grid,.4)
    profiles={'Primary':selection['primary'],'Secondary':selection['secondary'],'v092_Primary':{**base_lock['primary'],'ensemble':'primary__unfiltered'},'v092_Secondary':{**base_lock['secondary'],'ensemble':'secondary__unfiltered'}}
    val=out/'validation';val.mkdir();p.new_json(val/'validation_grid.json',grid);p.new_json(val/'profile_metrics.json',{k:v['metrics'] for k,v in p.score_profiles(items,records,bank,profiles).items()})
    lock={**selection,'status':'LOCKED_BEFORE_FINAL_MEDIA_READ','test_feature_reads_for_selection':0,'locked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'profiles':profiles,'density_model_sha256':p.sha(out/'density_models.json'),'base_v092_lock_sha256':p.sha(args.reference_lock),'density_definitions':definitions,'density_fit_roles':['training'],'adaptive_consumed_reference_research':True,'no_new_negative_labels':True,'no_GT_window_metric_change':True};lp=val/'locked_configuration.json';p.new_json(lp,lock)
    print('DENSITY_VALIDATION_LOCKED',json.dumps(dict(primary=selection['primary'],primary_metrics=selection['primary_metrics'],secondary=selection['secondary'],secondary_metrics=selection['secondary_metrics'])),flush=True)
    del records,hidden,prediction,bank,bases
    final=json.loads(args.final_manifest.read_text());records={};expected={}
    for path in (source/'final_features').glob('final_shard*_summary.json'):
        for r in json.loads(path.read_text())['records']:expected[r['video_id']]=r['sha256']
    for item in final['records']:
        path=source/'final_features/features'/(item['video_id']+'.jsonl.gz')
        if item['video_id'] in expected and p.sha(path)!=expected[item['video_id']]:raise ValueError('Final cache changed')
        r=p.lines(path)[0]
        if r['role']!='protected_final' or r['media_sha256']!=item['declared_media_sha256']:raise ValueError('Final lineage changed')
        records[item['video_id']]=r
    prediction,hidden=predict_hidden(records,train_cp);bank=density_bank(base_signals(prediction,records),hidden,records)
    provenance=dict(status='TRAINING_ONLY_LATENT_DENSITY_VALIDATION_LOCKED',training_platform='Frozen original Kaggle T4 neural heads; new density moments fitted Kaggle CPU',inference_platform='Kaggle CPU FP32 head/FP64 density',new_neural_training=False,new_labels=False,no_local_heavy_computation=True,scope='Adaptive consumed reference; not untouched test; fixed class/clip balanced shrink0.1, thresholds validation-only; no source/camera rule; no artificial event cap.')
    return evaluate_locked_final(args,final,records,[],config,profiles,selection,lp,out,provenance,bank_override=bank)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path('/kaggle/input'));parser.add_argument('--out',type=Path,required=True)
    for name in ['config','development','final-manifest','legacy','protected-sources','reference-lock']:parser.add_argument('--'+name,type=Path,required=True)
    run(parser.parse_args())
