"""Validation-only causal offset contrast/clean-appearance gate; frozen GPU heads."""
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
    from src.window_study_inference import predict_device,mean_signals,select_rate_secondary,parse_profile
    from src.causal_score_contrast import contrast_bank
    from src.cloud_scene_evaluation import choose_validation
    from src.cloud_locked_finalization import evaluate_locked_final
    torch.set_num_threads(2);out=args.out
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    source=args.input/'notebooks/laqun0211/dacn-e4-output-republish-v087/results/full'
    if not source.exists():source=args.input/'dacn-e4-output-republish-v087/results/full'
    old_lock=json.loads((source/'validation/locked_configuration.json').read_text());inputs=json.loads((source.parent/'input_hashes.json').read_text())
    if old_lock['status']!='LOCKED_BEFORE_FINAL_MEDIA_READ' or old_lock['test_feature_reads_for_selection']!=0:raise ValueError('Original lock invalid')
    for name,path in [('development_manifest.json',args.development),('final_manifest.json',args.final_manifest),('legacy_metrics.json',args.legacy)]:
        if p.sha(path)!=inputs[name]:raise ValueError('Original metadata changed')
    for name in ['src/multimodal_temporal_heads.py','src/cloud_scene_evaluation.py','src/expanded_event_evaluator.py','src/scene_visual_model.py']:
        if p.sha(Path(name))!=inputs[name]:raise ValueError('Frozen feature/head/event math changed')
    units=subprocess.run([sys.executable,'-m','unittest','tests.test_causal_score_contrast','tests.test_multimodal_final_continuation','tests.test_window_study_inference','-v'],capture_output=True,text=True);(out/'unit_tests.log').write_text(units.stdout+units.stderr)
    if units.returncode:raise ValueError('Causal contrast unit tests failed before real data replay')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_causal_contrast_study;assert 'torch' not in sys.modules;print('ISOLATED_CONTRAST_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True);(out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise ValueError('Isolated contrast import failed')
    checkpoints=p.get_checkpoints(source/'training');config=json.loads(args.config.read_text());members=old_lock['ensemble_members'][old_lock['primary']['ensemble']]
    wanted={tuple(m) for m in members}|{('clock_gru',seed) for seed in config['seeds']};selected=[c for c in checkpoints if (c['mode'],c['seed']) in wanted]
    for name,digest in old_lock['checkpoints_sha256'].items():
        if p.sha(source/'training'/name)!=digest:raise ValueError('Frozen checkpoint archive changed')
    index=json.loads((source/'development/feature_index.json').read_text());items=[r for r in json.loads(args.development.read_text())['records'] if r['role']=='validation'];records={}
    for item in items:
        path=source/'development/features'/(item['video_id']+'.jsonl.gz')
        if p.sha(path)!=index[item['video_id']]:raise ValueError('Frozen validation cache SHA changed')
        records[item['video_id']]=p.lines(path)[0]
    predictions=predict_device(records,selected,'cpu');raw=mean_signals([predictions[tuple(m)] for m in members]);original_profile={**old_lock['primary'],'ensemble':'raw_reference'}
    replay=p.score_profiles(items,records,{'raw_reference':raw},{'control':original_profile})['control']['metrics']
    if replay!=old_lock['primary_metrics']:raise ValueError('Original CUDA validation event replay differs; no postprocess calibration allowed')
    parity=[]
    for path in (source/'training').glob('gpu*/validation_predictions.jsonl.gz'):
        for row in p.lines(path):
            key=(row['mode'],row['seed'])
            if key not in wanted:continue
            current=predictions[key][row['video_id']];old=1/(1+np.exp(-np.asarray(row['logits'],np.float64)))
            delta=float(np.max(np.abs(old-np.asarray(current['probabilities']))));phase_delta=float(np.max(np.abs(np.asarray(row['phase_s'])-np.asarray(current['phase_s'])))) if row['phase_s'] is not None else 0.
            parity.append(dict(mode=key[0],seed=key[1],video_id=row['video_id'],probability_delta=delta,phase_delta_s=phase_delta))
    if any(max(r['probability_delta'],r['phase_delta_s'])>1e-5 for r in parity):raise ValueError('Unchanged CPU/CUDA validation tolerance exceeded')
    bank,definitions=contrast_bank(predictions,members,records);bank['clock_gru']=mean_signals([predictions[('clock_gru',s)] for s in config['seeds']])
    selection=choose_validation(items,records,bank);grid=selection.pop('grid');selection=select_rate_secondary(selection,grid,.4)
    groups={'Raw':lambda d:d['tau_s'] is None and d['dense_clean_b0_f16_gate']==0.,'ContrastOnly':lambda d:d['tau_s'] is not None and d['dense_clean_b0_f16_gate']==0.,'GateOnly':lambda d:d['tau_s'] is None and d['dense_clean_b0_f16_gate']>0.,'Combined':lambda d:d['tau_s'] is not None and d['dense_clean_b0_f16_gate']>0.}
    profiles={'Primary':selection['primary'],'Secondary':selection['secondary']}
    for group,predicate in groups.items():
        names={name for name,d in definitions.items() if predicate(d)};keys=[k for k in grid if k.split('/')[0] in names];key=max(keys,key=lambda k:(grid[k]['f1'] or 0.,-(grid[k]['false_alerts_per_hour'] or 0.),grid[k]['recall'] or 0.));profiles[group]=parse_profile(key)
        profiles['MatchedLevel_'+group]={**profiles[group],'high':.5,'cooldown_s':1.5,'decision':'level','phase_gate':False};profiles['MatchedPeak_'+group]={**profiles[group],'high':.5,'cooldown_s':1.5,'decision':'causal_peak','phase_gate':False}
    profiles['Original_Primary']={**old_lock['primary'],'ensemble':'raw__b0gate0.0'}
    if old_lock['secondary']['ensemble']==old_lock['primary']['ensemble']:profiles['Original_Secondary']={**old_lock['secondary'],'ensemble':'raw__b0gate0.0'}
    validation=out/'validation';validation.mkdir();p.new_json(validation/'validation_grid.json',grid);p.new_json(validation/'cpu_cuda_validation_parity.json',dict(tolerance=1e-5,comparisons=parity,original_primary_event_metrics_equal=True))
    lock={**selection,'status':'LOCKED_BEFORE_FINAL_MEDIA_READ','locked_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'test_feature_reads_for_selection':0,'original_lock_sha256':p.sha(source/'validation/locked_configuration.json'),'profiles':profiles,'operator_definitions':definitions,'frozen_model_members':members,'frozen_checkpoints_sha256':old_lock['checkpoints_sha256'],'backend':'Kaggle CPU FP32 on immutable cached T4 features','no_new_training':True,'no_new_negative_labels':True,'no_GT_window_or_metric_change':True,'pipeline_source_sha256':p.sha(Path(__file__))}
    lock_path=validation/'locked_configuration.json';p.new_json(lock_path,lock);p.new_json(validation/'profile_metrics.json',{k:v['metrics'] for k,v in p.score_profiles(items,records,bank,profiles).items()})
    print('CONTRAST_VALIDATION_LOCKED',json.dumps(dict(primary=selection['primary'],primary_metrics=selection['primary_metrics'],secondary=selection['secondary'],secondary_metrics=selection['secondary_metrics'])),flush=True)
    del predictions,records,bank
    final=json.loads(args.final_manifest.read_text());records={};expected_sha={}
    for path in (source/'final_features').glob('final_shard*_summary.json'):
        for row in json.loads(path.read_text())['records']:expected_sha[row['video_id']]=row['sha256']
    for item in final['records']:
        path=source/'final_features/features'/(item['video_id']+'.jsonl.gz')
        if item['video_id'] in expected_sha and p.sha(path)!=expected_sha[item['video_id']]:raise ValueError('Final cache byte SHA changed')
        r=p.lines(path)[0]
        if r['role']!='protected_final' or r['media_sha256']!=item['declared_media_sha256']:raise ValueError('Protected feature lineage changed')
        records[item['video_id']]=r
    predictions=predict_device(records,selected,'cpu');bank,_=contrast_bank(predictions,members,records);bank['clock_gru']=mean_signals([predictions[('clock_gru',s)] for s in config['seeds']])
    provenance=dict(status='VALIDATION_LOCKED_CAUSAL_CONTRAST_AND_APPEARANCE_GATE',training_platform='Original frozen Kaggle T4 heads; unchanged historical local cleanB0 expert',inference_platform='Kaggle CPU FP32',new_training=False,new_feature_extraction=False,new_labels=False,operator='Lagged EMA logit contrast and cached clean-B0 peak gate, all coefficients chosen validation-only; no camera/dataset-specific rules or future/full-video normalization.',causal_unit_tests=True,old_validation_control_matches_CUDA=True,scope='Adaptive research on already consumed reference cohorts; no pristine/generalization claim. Same GT/window/uncapped events. No post-test best-profile selection.')
    return evaluate_locked_final(args,final,records,[],config,profiles,selection,lock_path,out,provenance,bank_override=bank)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=Path('/kaggle/input'));p.add_argument('--out',type=Path,required=True)
    for name in ['config','development','final-manifest','legacy']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
