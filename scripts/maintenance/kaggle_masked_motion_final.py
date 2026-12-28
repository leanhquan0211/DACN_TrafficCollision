"""Verify15 prospective heads, select on validation only, lock, score consumed cohorts."""
from __future__ import annotations
import argparse
import datetime
import gzip
import json
from pathlib import Path
import subprocess
import sys


def choose(items,records,bank,definitions,background,thresholds=None):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    from src.cloud_scene_evaluation import score_record,metrics
    from src.window_study_inference import parse_profile
    if any(i['role']!='validation' for i in items):raise ValueError('Only validation may choose profiles')
    thresholds=[.01,.03,.10,.30,.50,.70,.90,.97] if thresholds is None else list(thresholds);grid={};probes={}
    if not thresholds or any(not 0<t<1 for t in thresholds) or len(set(thresholds))!=len(thresholds):raise ValueError('Invalid preregistered threshold grid')
    bg=[a for a in background['records'] if a['role']=='validation']
    if len(bg)!=30:raise ValueError('Validation sparse probe population changed')
    for name,values in bank.items():
        for high in thresholds:
            for cooldown in [0.,1.5,3.]:
                for decision in ['level','causal_peak']:
                    key=f'{name}/p{high:.2f}/c{cooldown:.1f}/phase0/{decision}';scored=[]
                    for item in items:
                        s,_=score_record(item,records[item['video_id']],values[item['video_id']]['probabilities'],high,cooldown,decision=decision);scored.append(s)
                    grid[key]=metrics(scored)
                    probes[key]=dict(points=30,score_positive_points=sum(values[a['video_id']]['probabilities'][a['cache_observation_index']]>=high for a in bg),mature_context_points=sum(a['cache_observation_index']+1>=18 for a in bg) if definitions[name]['operator']=='salience' else 30,scope='Exact assistant-reviewed points only. Score-positive fraction is not event FP/hour, and adds no negative exposure; local-salience startup exclusions disclosed.')
    def fraction(k):return probes[k]['score_positive_points']/30
    def rate(k):return grid[k]['false_alerts_per_hour'] if grid[k]['false_alerts_per_hour'] is not None else float('inf')
    def p_rank(k):return grid[k]['f1'] or 0.,-rate(k),-fraction(k),grid[k]['recall'] or 0.
    eligible=[k for k in grid if definitions[k.split('/')[0]]['eligible_primary'] and definitions[k.split('/')[0]]['eligible_secondary']]
    primary=max(eligible,key=p_rank);secondary_eligible=[k for k in eligible if (grid[k]['recall'] or 0.)>=.4]
    if not secondary_eligible:raise ValueError('No registered Secondary satisfies VAL Recall>=0.40; do not lower the floor on final')
    secondary=max(secondary_eligible,key=lambda k:(-rate(k),-fraction(k),grid[k]['precision'] or 0.,grid[k]['f1'] or 0.,grid[k]['recall'] or 0.))
    controls=[k for k in grid if not definitions[k.split('/')[0]]['eligible_primary']]
    control=max(controls,key=p_rank)
    selected=dict(primary=parse_profile(primary),secondary=parse_profile(secondary),primary_key=primary,secondary_key=secondary,primary_metrics=grid[primary],secondary_metrics=grid[secondary],nonvisual_best_validation=dict(key=control,metrics=grid[control],eligible_primary=False,eligible_secondary=False),selection='Primary max validation Strict F1, lower normal FP/h, lower sparse BG score-positive fraction, Recall. Secondary minimum normal FP/h with Recall>=0.40, lower BG fraction, Precision/F1/Recall. Same finite grid, all3seeds, no source rule/one-event cap/test-tuned weighting.')
    profiles={'Primary':selected['primary'],'Secondary':selected['secondary']}
    for name in bank:
        key=max((k for k in grid if k.startswith(name+'/')),key=p_rank);profiles['diagnostic__'+name]=parse_profile(key)
    return selected,profiles,grid,probes


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    import torch
    from src.masked_motion_inference import predict_records,score_bank
    from src.masked_generic_event import bind_background
    from src.cloud_locked_finalization import evaluate_locked_final
    import scripts.maintenance.kaggle_multimodal_pipeline as p
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    if torch.__version__!='2.11.0+cpu' or np.__version__!='2.1.3':raise ValueError('Registered CPU runtime changed')
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    source=args.source;config=json.loads(args.config.read_text());specs=json.loads(args.training_sources.read_text())['sources'];development=json.loads(args.development.read_text())['records'];protected=json.loads(args.protected.read_text())['records'];background=json.loads(args.background.read_text())
    if len(development)!=860 or len(background['records'])!=78:raise ValueError('Development release changed')
    train={tuple(r['source']) for r in development if r['role']=='training'};val={tuple(r['source']) for r in development if r['role']=='validation'}
    if train&val or (train|val)&{tuple(r['source']) for r in protected} or {r['declared_media_sha256'] for r in development}&{r['media_sha256'] for r in protected}:raise ValueError('Source/media overlap')
    if any(r['video_id']=='20220620_acci-bg41' for r in development):raise ValueError('Known exposed camera retained')
    originals=json.loads((source.parent/'input_hashes.json').read_text());critical=['src/scene_visual_model.py','src/cloud_scene_evaluation.py','src/expanded_event_evaluator.py']
    if any(p.sha(Path(n))!=originals[n] for n in critical):raise ValueError('Frozen event scoring source changed')
    checkpoints=[];seen=set();collected=[]
    for spec in specs:
        owner,slug=spec['kernel'].split('/');root=args.input/'notebooks'/owner/slug/'results'
        if not root.is_dir():root=args.input/slug/'results'
        summary_path=root/'training_complete.json'
        if p.sha(summary_path)!=spec['summary_sha256']:raise ValueError('Producer summary SHA differs')
        summary=json.loads(summary_path.read_text());condition=summary['condition']
        if summary['status']!='MASKED_CONDITION_3_SEEDS_COMPLETE' or summary['protected_feature_reads']!=0 or summary['training_platform']!='Kaggle CPU' or condition in seen:raise ValueError('Invalid/duplicate producer')
        seen.add(condition)
        for field,path in [('config_sha256',args.config),('development_manifest_sha256',args.development),('background_sha256',args.background)]:
            if summary[field]!=p.sha(path):raise ValueError('Producer data/numerical config differs')
        for relative,digest in summary['checkpoint_archives_sha256'].items():
            path=root/relative
            if p.sha(path)!=digest:raise ValueError('Model archive SHA changed')
            c=p.lines(path)[0]
            if c['condition']!=condition or c['source_manifest_sha256']!=p.sha(args.development) or c['background_sha256']!=p.sha(args.background) or c['config']!=config:raise ValueError('Model identity/data/config differs')
            condition_config=next(d for d in config['conditions'] if d['id']==condition)
            if c['mask']!=condition_config['mask'] or c['background_weight']!=condition_config['background_weight'] or c['epochs']<21:raise ValueError('Registered factor/epoch differs')
            checkpoints.append(c)
        collected.append(dict(spec=spec,root=str(root),summary=summary))
    if seen!={c['id'] for c in config['conditions']} or len(checkpoints)!=15 or {(c['condition'],c['seed']) for c in checkpoints}!={(c['id'],s) for c in config['conditions'] for s in config['seeds']}:raise ValueError('All15 unique paired models required')
    if len({(c['scaler_mean_b64'],c['scaler_scale_b64']) for c in checkpoints})!=1:raise ValueError('Training-only scalers differ between paired arms')
    p.new_json(args.out/'verified_training_sources.json',dict(sources=collected,training_platform='Kaggle CPU',new_fits_in_merge=0,source_feature_kernel='laqun0211/dacn-e4-output-republish-v087/1',source_feature_index_sha256=p.sha(source/'development/feature_index.json'),original_input_hashes_sha256=p.sha(source.parent/'input_hashes.json'),recovery_scope='Producer epoch recovery has full model/optimizer/beststopper/RNG/scalers/config. This supplement binds original immutable feature index and extraction code inputs; no cross-VM bitwise resume claim.'))
    units=subprocess.run([sys.executable,'-m','unittest','tests.test_masked_motion_inference','tests.test_masked_generic_event','tests.test_causal_local_salience','tests.test_window_event_loss','tests.test_scene_visual_model','-v'],capture_output=True,text=True);(args.out/'unit_tests.log').write_text(units.stdout+units.stderr)
    if units.returncode:raise RuntimeError('Final bundle unit gates failed before reference read')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_masked_motion_final;import src.masked_motion_inference;assert 'torch' not in sys.modules;print('ISOLATED_FINAL_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True);(args.out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise RuntimeError('Isolated final import failed')
    index=json.loads((source/'development/feature_index.json').read_text());items=[i for i in development if i['role']=='validation'];records={}
    # Actual TRAIN-only cache smoke of this new inference/bank path precedes VAL and final.
    smoke_items=[i for i in development if i['role']=='training' and any(a['video_id']==i['video_id'] for a in background['records'])][:3]+[i for i in development if i['role']=='training' and i['status']=='accepted_author_normal_clip'][:1]
    smoke_records={}
    for i in smoke_items:
        path=source/'development/features'/(i['video_id']+'.jsonl.gz')
        if p.sha(path)!=index[i['video_id']]:raise ValueError('TRAIN smoke cache changed')
        smoke_records[i['video_id']]=p.lines(path)[0]
    if len(smoke_records)!=4:raise ValueError('Four TRAIN-only smoke videos required')
    smoke_predictions=predict_records(smoke_records,checkpoints,1);smoke_bank,smoke_definitions=score_bank(smoke_predictions,smoke_records,config['seeds'])
    if len(smoke_bank)!=54 or sum(d['eligible_primary'] for d in smoke_definitions.values())!=45:raise ValueError('Candidate/eligibility boundary differs')
    p.new_json(args.out/'real_train_cache_inference_smoke.json',dict(status='NEW_INFERENCE_15_HEADS_4_REAL_TRAIN_CACHE_SMOKE_PASS',videos=list(smoke_records),heads=15,score_banks=54,eligible_banks=45,new_fits=0,protected_feature_reads=0))
    del smoke_records,smoke_predictions,smoke_bank
    for item in items:
        path=source/'development/features'/(item['video_id']+'.jsonl.gz')
        if p.sha(path)!=index[item['video_id']]:raise ValueError('Validation feature archive SHA changed')
        r=p.lines(path)[0]
        if r['media_sha256']!=item['declared_media_sha256'] or r['role']!='validation' or r['source']!=item['source'] or r['feature_producer_sha256']!=originals['src/kaggle_multimodal.py']:raise ValueError('Validation lineage differs')
        bind_background(r,item,[a for a in background['records'] if a['video_id']==item['video_id']],index[item['video_id']]);records[item['video_id']]=r
    if len(items)!=134 or sum(i['status']=='accepted_point' for i in items)!=124:raise ValueError('Validation GT population changed')
    predictions=predict_records(records,checkpoints,1);parity=[]
    for producer in collected:
        for path in Path(producer['root']).glob('cpu*/validation_predictions.jsonl.gz'):
            for row in p.lines(path):
                observed=predictions[(row['condition'],row['seed'])][row['video_id']]['probabilities'];z=np.asarray(row['logits'],dtype=np.float64);expected=1/(1+np.exp(-z));delta=float(np.max(np.abs(expected-observed)));parity.append(dict(condition=row['condition'],seed=row['seed'],video_id=row['video_id'],probability_delta=delta))
    if len(parity)!=15*134 or any(r['probability_delta']>1e-5 for r in parity):raise ValueError('VAL batch32/batch1 probability guard failed; no tolerance change')
    p.new_json(args.out/'batch_probability_parity.json',dict(tolerance=1e-5,comparisons=parity))
    bank,definitions=score_bank(predictions,records,config['seeds']);selection,profiles,grid,probes=choose(items,records,bank,definitions,background)
    validation=args.out/'validation';validation.mkdir();p.new_json(validation/'validation_grid.json',grid);p.new_json(validation/'background_confidence_probes.json',probes)
    lock=dict(status='LOCKED_BEFORE_FINAL_MEDIA_READ',locked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),test_feature_reads_for_selection=0,**selection,profiles=profiles,ensemble_definitions=definitions,config_sha256=p.sha(args.config),source_manifest_sha256=p.sha(args.development),background_sha256=p.sha(args.background),training_sources=specs,pipeline_sha256=p.sha(Path(__file__)))
    lock_path=validation/'locked_configuration.json';p.new_json(lock_path,lock);p.new_json(validation/'profile_metrics.json',{k:v['metrics'] for k,v in p.score_profiles(items,records,bank,profiles).items()});print('V101_VALIDATION_LOCKED',json.dumps(selection),flush=True)
    del records,predictions,bank
    final=json.loads(args.final_manifest.read_text());archives={}
    for path in (source/'final_features').glob('final_shard*_summary.json'):
        for r in json.loads(path.read_text())['records']:archives[r['video_id']]=r['sha256']
    if set(archives)!={i['video_id'] for i in final['records']}:raise ValueError('Reference333 SHA index incomplete')
    records={}
    for item in final['records']:
        path=source/'final_features/features'/(item['video_id']+'.jsonl.gz')
        if p.sha(path)!=archives[item['video_id']]:raise ValueError('Reference archive changed')
        r=p.lines(path)[0]
        if r['role']!='protected_final' or r['media_sha256']!=item['declared_media_sha256'] or r['feature_producer_sha256']!=originals['src/kaggle_multimodal.py']:raise ValueError('Reference cache lineage changed')
        records[item['video_id']]=r
    predictions=predict_records(records,checkpoints,1);bank,_=score_bank(predictions,records,config['seeds'])
    provenance=dict(status='PROSPECTIVE_GENERIC_SPARSE_BG_FIXED_CAPACITY_STUDY',training_platform='Kaggle CPU',feature_extraction_platform='Original immutable Kaggle T4 COCO/MC3 prefix only',new_cnn_extraction=False,known_camera_case='bg41 excluded; no B0 pretrained/derivative/gate input',global_camera_pretraining_independence='PROVISIONAL, not certified',label_scope='48 TRAIN/30 VAL exact assistant-reviewed BG observations, not human gold or normal intervals',recipe_scope='2x2 feature/BG factors share commonarchitecture/sampler/seeds/checkpoint; differences fromv096 include clock/aux/sampler, not single-factor attribution',nonvisual='Diagnostic only; excluded all operators from both P/S',all_cohorts='Consumed reference, not pristine independent tests; original GT/nativewindow/exposure/caps unchanged')
    provenance['limitations_override']='Author event points/normals and48TRAIN/30VAL assistant-reviewed exact BG observations are not uniform human gold. Generic COCO/MC3 encoders only, no project-finetuned B0 teacher/gate; known camera-exposed bg41 removed but global physical camera/pretraining independence remains provisional. All reference cohorts already consumed and influence research direction; not an untouched independent test. Sparse BG observations add no certified negative intervals or exposure. Whole recipe differs fromv096 in clock/positiveaux/sampler; paired2x2 factors alone isolate feature/BG changes. No guarantee target met.'
    report=evaluate_locked_final(args,final,records,checkpoints,config,profiles,selection,lock_path,args.out,provenance,bank_override=bank)
    p.new_json(args.out/'execution_complete.json',dict(status='V101_ALL15_FITS_VALIDATED_VAL_LOCKED_REFERENCE_FINAL_COMPLETE',target_met=report['target_met'],training_platform='Kaggle CPU',local_heavy_computation=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['input','source','config','training-sources','development','protected','background','final-manifest','legacy','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
