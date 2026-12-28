"""Kaggle CPU only: guarded frozen-head reference replay, distinct from CUDA final."""
from __future__ import annotations
import argparse
import base64
import datetime
import gzip
import json
from pathlib import Path


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    import torch
    import scripts.maintenance.kaggle_multimodal_pipeline as p
    from src.multimodal_temporal_heads import features,make_head,unpack_state
    from src.window_study_inference import mean_signals,select_rate_secondary
    torch.set_num_threads(2);out=args.out
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    source=args.input/'notebooks/laqun0211/dacn-e4-output-republish-v087/results/full'
    if not source.exists():source=args.input/'dacn-e4-output-republish-v087/results/full'
    lock=json.loads((source/'validation/locked_configuration.json').read_text());inputs=json.loads((source.parent/'input_hashes.json').read_text());index=json.loads((source/'development/feature_index.json').read_text())
    if lock['status']!='LOCKED_BEFORE_FINAL_MEDIA_READ' or lock['test_feature_reads_for_selection']!=0:raise ValueError('Original lock invalid')
    for name,path in [('development_manifest.json',args.development),('final_manifest.json',args.final_manifest)]:
        if p.sha(path)!=inputs[name]:raise ValueError('Frozen manifest bytes changed')
    for name,digest in lock['checkpoints_sha256'].items():
        if p.sha(source/'training'/name)!=digest:raise ValueError('Original checkpoint archive changed')
    grid=json.loads((source/'validation/validation_grid.json').read_text());primary_ensemble=lock['primary']['ensemble'];restricted={k:v for k,v in grid.items() if k.startswith(primary_ensemble+'/')}
    rate=select_rate_secondary({},restricted,.4)
    configs={'Original_Primary':lock['primary'],'Original_Secondary':lock['secondary'],'Rate_Candidate':rate['secondary']}
    wanted=set(tuple(m) for c in configs.values() for m in lock['ensemble_members'][c['ensemble']]);checkpoints=[c for c in p.get_checkpoints(source/'training') if (c['mode'],c['seed']) in wanted]
    def predict(records):
        output={}
        for c in checkpoints:
            key=(c['mode'],c['seed']);model=make_head(c['mode'],c['hidden']).float().cpu().eval();model.load_state_dict(unpack_state(c['state']));bank={}
            mean=np.frombuffer(base64.b64decode(c['scaler_mean_b64']),dtype='<f8');scale=np.frombuffer(base64.b64decode(c['scaler_scale_b64']),dtype='<f8')
            with torch.inference_mode():
                for vid,r in records.items():
                    x=torch.from_numpy(np.clip((features(r)-mean)/scale,-10,10).astype(np.float32))[None];logits,phase=model(x)
                    bank[vid]=dict(probabilities=torch.sigmoid(logits[0]).tolist(),phase_s=phase[0].tolist() if phase is not None else None)
            output[key]=bank;del model
        return output
    def ensemble(predictions):return {name:mean_signals([predictions[tuple(m)] for m in lock['ensemble_members'][name]]) for name in {c['ensemble'] for c in configs.values()}}
    items=[r for r in json.loads(args.development.read_text())['records'] if r['role']=='validation'];records={}
    for item in items:
        path=source/'development/features'/(item['video_id']+'.jsonl.gz')
        if p.sha(path)!=index[item['video_id']]:raise ValueError('Original validation cache changed')
        records[item['video_id']]=p.lines(path)[0]
    predictions=predict(records);parity=[];logged={}
    for path in (source/'training').glob('gpu*/validation_predictions.jsonl.gz'):
        for row in p.lines(path):
            key=(row['mode'],row['seed'])
            if key not in wanted:continue
            prob=1/(1+np.exp(-np.asarray(row['logits'],np.float64)));current=predictions[key][row['video_id']]
            delta=float(np.max(np.abs(prob-np.asarray(current['probabilities']))));phase_delta=float(np.max(np.abs(np.asarray(row['phase_s'])-np.asarray(current['phase_s'])))) if row['phase_s'] is not None else 0.
            parity.append(dict(mode=key[0],seed=key[1],video_id=row['video_id'],probability_delta=delta,phase_delta_s=phase_delta));logged.setdefault(key,{})[row['video_id']]=dict(probabilities=prob.tolist(),phase_s=row['phase_s'])
    proof=dict(scope='Byte-identical cached CUDA-produced inputs/weights, CPU FP32 head replay versus original logged CUDA batch32; no decoder/encoder run or local inference.',tolerance=1e-5,comparisons=parity,models=len(wanted))
    if any(max(r['probability_delta'],r['phase_delta_s'])>1e-5 for r in parity):
        proof['status']='VALIDATION_NUMERICAL_PARITY_BLOCKED_NO_TEST_READ';p.new_json(out/'validation_parity.json',proof);print(proof['status'],flush=True);return
    bank=ensemble(predictions);old_bank=ensemble(logged);scored=p.score_profiles(items,records,bank,configs);prior=p.score_profiles(items,records,old_bank,configs)
    reference={'Original_Primary':lock['primary_metrics'],'Original_Secondary':lock['secondary_metrics'],'Rate_Candidate':rate['secondary_metrics']}
    for name in configs:
        if scored[name]['metrics']!=reference[name]:raise ValueError('CPU canonical validation event metrics differ: '+name)
        for vid,prediction in scored[name]['predictions'].items():
            signature=lambda r:([{k:v for k,v in e.items() if k!='score'} for e in r['events']],r['active_flags'])
            if signature(prediction)!=signature(prior[name]['predictions'][vid]):raise ValueError('CPU validation gate/event timeline differs: '+name+'/'+vid)
    proof['status']='VALIDATION_PROBABILITY_AND_EVENT_PARITY_PASSED';p.new_json(out/'validation_parity.json',proof)
    cpu_lock=dict(status='LOCKED_BEFORE_CPU_REFERENCE_FEATURE_READ',locked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),original_cuda_lock_sha256=p.sha(source/'validation/locked_configuration.json'),original_controls_unchanged=True,rate_candidate_policy='Preregistered validation-only min normalFP/hour subjectRecall>=.40, restricted to original Primary model ensemble',profiles=configs,validation_metrics=reference,model_checkpoints_sha256=lock['checkpoints_sha256'],test_feature_reads_for_selection=0,backend='Kaggle CPU FP32 diagnostic replay; distinct from original canonical CUDA final')
    p.new_json(out/'cpu_reference_lock.json',cpu_lock);print('CPU_VALIDATION_PARITY_LOCKED',json.dumps(reference),flush=True)
    del records,predictions,bank,logged,old_bank
    # No current test feature was read until this diagnostic lock/parity passed.
    final=json.loads(args.final_manifest.read_text());records={};archive_sha={}
    for path in (source/'final_features').glob('final_shard*_summary.json'):
        for r in json.loads(path.read_text())['records']:archive_sha[r['video_id']]=r['sha256']
    for item in final['records']:
        path=source/'final_features/features'/(item['video_id']+'.jsonl.gz')
        if item['video_id'] in archive_sha and p.sha(path)!=archive_sha[item['video_id']]:raise ValueError('Original final cache archive SHA changed')
        r=p.lines(path)[0]
        if r['role']!='protected_final' or r['media_sha256']!=item['declared_media_sha256']:raise ValueError('Protected feature lineage differs')
        records[item['video_id']]=r
    predictions=predict(records);bank=ensemble(predictions);cohorts={}
    for cohort,ids in final['cohorts'].items():
        values=p.score_profiles([r for r in final['records'] if r['video_id'] in set(ids)],records,bank,configs);cohorts[cohort]={k:v['metrics'] for k,v in values.items()}
        expected={'v033_cohort_c_strict':(26,76,3662.0535278874136),'e4_new_test_full':(217,9,237.24),'e4_new_test_temporal_clean':(217,3,None)}[cohort]
        for result in values.values():
            m=result['metrics']
            p.new_json(out/(cohort+'_'+str(len(list(out.glob(cohort+'*_scope_check.json'))))+'_scope_check.json'),dict(expected=expected,observed_evaluable_events=m['evaluable_events'],observed_negative_videos=m['negative_videos'],observed_negative_seconds=m['labeled_negative_seconds'],censored_events=m['censored'],scope='Scoring metadata audit only; no accepted final score if any check fails'))
            if (m['evaluable_events'],m['negative_videos'])!=expected[:2] or expected[2] is not None and abs(m['labeled_negative_seconds']-expected[2])>1e-6:raise ValueError('Frozen reference GT/exposure scope changed')
        with gzip.open(out/(cohort+'_scored.jsonl.gz'),'xt',encoding='utf-8') as handle:
            for name,result in values.items():
                for row in result['scored']:handle.write(json.dumps(dict(profile=name,**row))+'\n')
    report=dict(status='CPU_REFERENCE_DIAGNOSTIC_COMPLETE_CANONICAL_CUDA_PENDING',training_platform='Original33heads fitted on Kaggle T4; unchanged historical local B0 expert',inference_platform='Kaggle CPU FP32',canonical_cuda_result=False,cohorts=cohorts,target_observed={name:all((cohorts[c][name]['f1'] or 0.)>.5 for c in ['v033_cohort_c_strict','e4_new_test_full']) for name in configs},cpu_reference_lock_sha256=p.sha(out/'cpu_reference_lock.json'),scope='Existing consumed reference cohorts, not untouched tests. CPU replay passed unchanged1e-5 validation probability/phase and identical control/candidate gate/event checks; original CUDA lock/model/GT/thresholds are preserved. Rate candidate is a separate validation-only decision-selection factor, not a post-test choice.')
    p.new_json(out/'cpu_reference_report.json',report);print('CPU_REFERENCE_COMPLETE',json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=Path('/kaggle/input'));p.add_argument('--out',type=Path,required=True);p.add_argument('--development',type=Path,required=True);p.add_argument('--final-manifest',type=Path,required=True);run(p.parse_args())
