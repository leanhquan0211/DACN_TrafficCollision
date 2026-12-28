"""Cloud gates, regularized frozen linear probes, VAL lock and unchanged reference final."""
from __future__ import annotations
import argparse
import datetime
import gzip
import json
from pathlib import Path
import subprocess
import sys


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    import torch
    from src.regularized_scene_linear import make_head,balanced_weights,binary_objective,predict,ensembles
    from src.research_state_codec import encode,decode
    from src.masked_generic_event import features
    from scripts.maintenance.train_regularized_scene_linear import load_points,train
    from scripts.maintenance.kaggle_masked_motion_final import choose
    from src.cloud_scene_evaluation import score_record
    from src.cloud_locked_finalization import evaluate_locked_final
    import scripts.maintenance.kaggle_multimodal_pipeline as p
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if torch.__version__!='2.11.0+cpu' or np.__version__!='2.1.3':raise ValueError('Registered CPU runtime changed')
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True);config=json.loads(args.config.read_text());spec=config['scaler_source'];summary_path=args.scaler_source/'training_complete.json'
    original=json.loads((args.source.parent/'input_hashes.json').read_text())
    for name in ['src/scene_visual_model.py','src/cloud_scene_evaluation.py','src/expanded_event_evaluator.py']:
        if p.sha(Path(name))!=original[name]:raise ValueError('Frozen event evaluator/decision changed')
    if p.sha(summary_path)!=spec['summary_sha256']:raise ValueError('Scaler producer summary SHA differs')
    summary=json.loads(summary_path.read_text());paths=[(name,digest) for name,digest in summary['checkpoint_archives_sha256'].items() if name.endswith('_seed42.jsonl.gz')]
    if summary['status']!='MASKED_CONDITION_3_SEEDS_COMPLETE' or summary['condition']!='ad_bg0' or summary['protected_feature_reads']!=0 or len(paths)!=1:raise ValueError('Invalid TRAIN-only scaler producer')
    name,digest=paths[0];path=args.scaler_source/name
    if p.sha(path)!=digest:raise ValueError('Scaler source archive changed')
    c=p.lines(path)[0]
    if c['source_manifest_sha256']!=p.sha(args.development) or c['background_sha256']!=p.sha(args.background):raise ValueError('Scaler derived from another development release')
    scaler={k:c[k] for k in ['scaler_mean_b64','scaler_scale_b64']};del c
    p.new_json(args.out/'scaler_provenance.json',dict(source=spec,archive=name,archive_sha256=digest,transfer='Only TRAIN-only shared mean/scale transferred. NO trained GRU/B0 parameters or protected features used.',development_sha256=p.sha(args.development),background_sha256=p.sha(args.background),source_feature_index_sha256=p.sha(args.source/'development/feature_index.json')))
    modules=['tests.test_regularized_scene_linear','tests.test_masked_generic_event','tests.test_masked_motion_inference','tests.test_window_event_loss','tests.test_scene_visual_model']
    units=subprocess.run([sys.executable,'-m','unittest',*modules,'-v'],capture_output=True,text=True);(args.out/'unit_tests.log').write_text(units.stdout+units.stderr)
    if units.returncode:raise RuntimeError('Linear unit gates failed before real smoke/fits')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_regularized_linear_study;import scripts.maintenance.train_regularized_scene_linear;import src.regularized_scene_linear;assert 'torch' not in sys.modules;print('ISOLATED_LINEAR_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True);(args.out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise RuntimeError('Linear isolated import failed')
    smoke,smoke_records,smoke_counts=load_points(args,scaler,True);d=smoke['training'];w=balanced_weights(d['groups'],d['videos'],.5);model=make_head('combined');optimizer=torch.optim.LBFGS(model.parameters(),lr=1,max_iter=1,max_eval=10,history_size=10,line_search_fn='strong_wolfe');calls=0
    for _ in range(2):
        def closure():
            nonlocal calls
            optimizer.zero_grad();value=binary_objective(model,d['x'],d['y'],w,.1);value.backward();calls+=1
            if not torch.isfinite(value) or any(not torch.isfinite(v.grad).all() for v in model.parameters() if v.grad is not None):raise ValueError('Real TRAIN-cache linear objective/gradient nonfinite')
            return value
        optimizer.step(closure)
    restored=decode(encode(dict(model=model.state_dict(),optimizer=optimizer.state_dict())))
    if any(not torch.equal(v,restored['model'][k]) for k,v in model.state_dict().items()):raise ValueError('Real-cache state roundtrip failed')
    checks=[]
    for mask in ['appearance','combined','none']:
        current=make_head(mask);checkpoint=dict(condition=mask,mask=mask,seed=42,state=encode(current.state_dict()),**scaler);predicted=predict(smoke_records,[checkpoint])[(mask,42)];maximum=0.
        for vid,r in smoke_records.items():
            mean=np.frombuffer(__import__('base64').b64decode(scaler['scaler_mean_b64']),dtype='<f8');scale=np.frombuffer(__import__('base64').b64decode(scaler['scaler_scale_b64']),dtype='<f8');x=torch.from_numpy(np.clip((features(r)-mean)/scale,-10,10).astype(np.float32))
            with torch.inference_mode():z=torch.sigmoid(current(x)).tolist()
            maximum=max(maximum,float(np.max(np.abs(np.asarray(z)-predicted[vid]['probabilities']))))
        if maximum>1e-5:raise ValueError('Real TRAIN-cache vectorization differs')
        checks.append(dict(mask=mask,parameter_count=sum(v.numel() for v in current.parameters()),max_probability_delta=maximum))
    p.new_json(args.out/'real_train_cache_smoke.json',dict(status='LINEAR_UNITS_IMPORT_4_REAL_TRAIN_CACHE_PASS',videos=list(smoke_records),counts=smoke_counts,outer_optimizer_calls=2,closure_evaluations=calls,masks=checks,new_experiment_fits=0,protected_feature_reads=0,platform='Kaggle CPU',scope='Engineering only, not model quality or independent data result'))
    del smoke,smoke_records,model,optimizer
    if args.preflight_only:
        p.new_json(args.out/'preflight_complete.json',dict(status='REGULARIZED_LINEAR_PREFLIGHT_PASS',new_experiment_fits=0,protected_feature_reads=0,training_platform='Kaggle CPU',runtime=dict(torch=torch.__version__,numpy=np.__version__,python=sys.version)));print('LINEAR_PREFLIGHT_PASS',flush=True);return
    data,records,counts=load_points(args,scaler);p.new_json(args.out/'training_label_matrix_audit.json',dict(counts=counts,rows={role:len(d['y']) for role,d in data.items()},scope='Only existing positive anchor, author-normal observations, reviewed BG exact points. Unknown positive frames ignored; no new negative intervals.'))
    training=args.out/'training';training.mkdir();checkpoints=train(args,config,scaler,data,training)
    if len(checkpoints)!=39:raise ValueError('All39 fits required before selection')
    predictions=predict(records,checkpoints);parity=[];valrows=data['validation']['rows']
    for row in p.lines(training/'validation_point_logits.jsonl.gz'):
        observed=[predictions[(row['condition'],row['seed'])][r['video_id']]['probabilities'][r['cache_observation_index']] for r in valrows];expected=1/(1+np.exp(-np.asarray(row['logits'],np.float64)));delta=float(np.max(np.abs(expected-observed)));parity.append(dict(condition=row['condition'],seed=row['seed'],points=len(observed),max_probability_delta=delta))
    if len(parity)!=39 or any(r['max_probability_delta']>1e-5 for r in parity):raise ValueError('VAL vectorized/single-model confidence tolerance exceeded; do not widen')
    bank,definitions=ensembles(predictions,config['conditions'],config['seeds']);items=[i for i in json.loads(args.development.read_text())['records'] if i['role']=='validation'];background=json.loads(args.background.read_text());selection,profiles,grid,probes=choose(items,records,bank,definitions,background,config['thresholds'])
    gate_parity=[];lookup={(c['condition'],c['seed']):c for c in checkpoints}
    for profile_name in ['Primary','Secondary']:
        profile=profiles[profile_name];members=definitions[profile['ensemble']]['members'];models=[]
        for member in members:
            c=lookup[tuple(member)];m=make_head(c['mask']).eval();m.load_state_dict(decode(c['state']));models.append(m)
        for item in items:
            vid=item['video_id'];r=records[vid];mean=np.frombuffer(__import__('base64').b64decode(scaler['scaler_mean_b64']),dtype='<f8');scale=np.frombuffer(__import__('base64').b64decode(scaler['scaler_scale_b64']),dtype='<f8');x=torch.from_numpy(np.clip((features(r)-mean)/scale,-10,10).astype(np.float32))
            with torch.inference_mode():reference=np.mean([torch.sigmoid(m(x)).tolist() for m in models],axis=0).tolist()
            current=bank[profile['ensemble']][vid]['probabilities'];delta=float(np.max(np.abs(np.asarray(reference)-current)));a,pa=score_record(item,r,current,profile['high'],profile['cooldown_s'],decision=profile['decision']);b,pb=score_record(item,r,reference,profile['high'],profile['cooldown_s'],decision=profile['decision'])
            if delta>1e-5 or a!=b or pa['active_flags']!=pb['active_flags']:raise ValueError('Selected VAL gate/event differs from individual canonical probe inference')
            gate_parity.append(dict(profile=profile_name,video_id=vid,max_probability_delta=delta,gate_event_exact=True))
    validation=args.out/'validation';validation.mkdir();p.new_json(validation/'validation_grid.json',grid);p.new_json(validation/'background_probes.json',probes);p.new_json(validation/'numerical_gate_parity.json',dict(tolerance=1e-5,point_matrix=parity,selected_profile_video_comparisons=gate_parity))
    lock=dict(status='LOCKED_BEFORE_FINAL_MEDIA_READ',locked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),test_feature_reads_for_selection=0,**selection,profiles=profiles,ensemble_definitions=definitions,config_sha256=p.sha(args.config),source_manifest_sha256=p.sha(args.development),background_sha256=p.sha(args.background),checkpoints_sha256={f.name:p.sha(f) for f in training.glob('*_seed*.jsonl.gz')})
    lock_path=validation/'locked_configuration.json';p.new_json(lock_path,lock);p.new_json(validation/'profile_metrics.json',{k:v['metrics'] for k,v in p.score_profiles(items,records,bank,profiles).items()});print('LINEAR_VALIDATION_LOCKED',json.dumps(selection),flush=True)
    del data,records,predictions,bank
    final=json.loads(args.final_manifest.read_text());archives={}
    for path in (args.source/'final_features').glob('final_shard*_summary.json'):
        for r in json.loads(path.read_text())['records']:archives[r['video_id']]=r['sha256']
    if set(archives)!={i['video_id'] for i in final['records']}:raise ValueError('Reference333 cache index incomplete')
    records={};original=json.loads((args.source.parent/'input_hashes.json').read_text())
    for item in final['records']:
        path=args.source/'final_features/features'/(item['video_id']+'.jsonl.gz')
        if p.sha(path)!=archives[item['video_id']]:raise ValueError('Reference GZip SHA differs')
        r=p.lines(path)[0]
        if r['media_sha256']!=item['declared_media_sha256'] or r['role']!='protected_final' or r['feature_producer_sha256']!=original['src/kaggle_multimodal.py']:raise ValueError('Reference lineage changed')
        records[item['video_id']]=r
    predictions=predict(records,checkpoints);bank,_=ensembles(predictions,config['conditions'],config['seeds']);provenance=dict(status='REGULARIZED_GENERIC_LINEAR_PROBE',training_platform='Kaggle CPU',local_heavy_computation=False,new_encoder_fitting=False,new_label_annotations=0,scaler_only_transferred=True,model_capacity='5633 nominal; appearance2817effective, combined5633effective, bias-only1effective. No learned step counter, B0 or explicit clock.',epoch_semantics='Outer full-batch L-BFGS calls; actual closure/data evaluations separately logged.',limitations_override='Sparse public positive anchors and author-normal scene labels, assistant-reviewed48TRAIN/30VALBG points not human gold. Knownbg41 camera removed, allB0 inputs/gates excluded, global physical camera/pretraining independence provisional. Entirev101→v104 recipe changes capacity/objective/optimizer/normal absence usage/threshold grid; no single-factor attribution. Cohorts consumed, not pristine tests. OriginalGT/native+.50/fullnormalexposure/no1eventcap unchanged. No guarantee target met.')
    report=evaluate_locked_final(args,final,records,checkpoints,config,profiles,selection,lock_path,args.out,provenance,bank_override=bank);p.new_json(args.out/'execution_complete.json',dict(status='LINEAR_STUDY_39_FITS_VAL_LOCK_REFERENCE_FINAL_COMPLETE',target_met=report['target_met'],training_platform='Kaggle CPU',new_local_heavy_computation=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','scaler-source','development','background','protected','config','final-manifest','legacy','out']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--preflight-only',action='store_true');run(p.parse_args())
