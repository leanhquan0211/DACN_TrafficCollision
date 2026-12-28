"""Continue locked v079 final on Kaggle; never fit, reselect, or overwrite old caches."""
from __future__ import annotations
import argparse
import ast
import datetime
import gzip
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
import tokenize


def source_root(input_root):
    slug='dacn-e4-multimodal-full-v079'
    roots=[input_root/'notebooks/laqun0211'/slug/'results/full',input_root/slug/'results/full']
    found=[p for p in roots if (p/'validation/locked_configuration.json').is_file()]
    if len(found)!=1:raise ValueError('Expected one attached original notebook output with a validation lock: '+repr(found))
    return found[0]


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':raise RuntimeError('Preserve original CUBLAS determinism before importing torch')
    import numpy as np
    import torch
    import scripts.maintenance.kaggle_multimodal_pipeline as pipeline
    from src.cloud_locked_finalization import evaluate_locked_final,ORIGINAL_PIPELINE_SHA256
    from src.multimodal_temporal_heads import features
    sha=pipeline.sha;new_json=pipeline.new_json;lines=pipeline.lines
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if torch.cuda.device_count()<1:raise RuntimeError('Free Kaggle GPU required; no CPU/laptop fallback')
    source=source_root(args.input);old_lock=source/'validation/locked_configuration.json';lock=json.loads(old_lock.read_text());inputs=json.loads((source.parent/'input_hashes.json').read_text())
    if lock['status']!='LOCKED_BEFORE_FINAL_MEDIA_READ' or lock['test_feature_reads_for_selection']!=0 or lock['pipeline_source_sha256']!=ORIGINAL_PIPELINE_SHA256:raise ValueError('Not the original frozen v079 decision')
    if sha(args.config)!=lock['config_sha256'] or sha(args.development)!=lock['development_manifest_sha256']:raise ValueError('Fitting metadata changed; do not resume')
    for name,path in [('final_manifest.json',args.final_manifest),('pilot_manifest.json',args.pilot),('legacy_metrics.json',args.legacy)]:
        if path is not None and sha(path)!=inputs[name]:raise ValueError('Original input metadata changed '+name)
    critical=['src/kaggle_multimodal.py','src/scene_visual_features.py','src/multimodal_temporal_heads.py','src/scene_visual_model.py','src/cloud_scene_evaluation.py','src/expanded_event_evaluator.py','src/explicit_video_decoder.py','scripts/maintenance/ffmpeg_pixel_contract.py']
    if any(sha(Path(name))!=inputs[name] for name in critical):raise ValueError('Feature/scoring math module changed')
    contract=json.loads(args.function_contract.read_text())
    if contract['original_pipeline_sha256']!=ORIGINAL_PIPELINE_SHA256:raise ValueError('Wrong function contract')
    for name,expected in contract['function_token_sha256'].items():
        text=textwrap.dedent(inspect.getsource(getattr(pipeline,name)))
        ignored={tokenize.COMMENT,tokenize.NL,tokenize.NEWLINE,tokenize.INDENT,tokenize.DEDENT,tokenize.ENDMARKER}
        tokens=[t.string for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type not in ignored]
        actual=hashlib.sha256(json.dumps(tokens,separators=(',',':')).encode()).hexdigest()
        if actual!=expected:raise ValueError('Locked numerical/scoring function changed '+name)
    if len(lock['checkpoints_sha256'])!=33:raise ValueError('Continuation requires all33 completed heads, not an incomplete training resume')
    actual_checkpoints={p.relative_to(source/'training').as_posix() for p in (source/'training').glob('gpu*/*_seed*.jsonl.gz')}
    if actual_checkpoints!=set(lock['checkpoints_sha256']):raise ValueError('Unlisted or missing checkpoint file')
    for name,expected in lock['checkpoints_sha256'].items():
        if sha(source/'training'/name)!=expected:raise ValueError('Checkpoint gzip bytes differ '+name)
    out=args.out
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    new_json(out/'continuation_intent.json',dict(original_kernel='laqun0211/dacn-e4-multimodal-full-v079/1',original_lock_sha256=sha(old_lock),new_fitting=False,threshold_reselection=False,source=str(source)))
    # Same real development videos: exact pixels, clocks, and stored features.
    subprocess.run([sys.executable,'scripts/maintenance/kaggle_multimodal_pilot.py','--manifest',str(args.pilot),'--out',str(out/'preflight'),'--clean-expert'],check=True)
    pilot=json.loads((out/'preflight/summary.json').read_text());old_pilot=json.loads((source/'preflight/summary.json').read_text())
    if any(pilot[k]!=old_pilot[k] for k in ['torch','torchvision','ultralytics','opencv','ffmpeg']):raise ValueError('Canonical library/decoder versions changed')
    if set(pilot['devices'])!=set(old_pilot['devices']):raise ValueError('Canonical GPU model changed')
    if pilot['video_weight_sha256']!=old_pilot['video_weight_sha256'] or pilot['public_source_check']['status']!='HASH_VERIFIED':raise ValueError('Upstream model/source changed')
    pixel_keys=['features_f16_b64','frame_indices','native_pts_s','timestamps_s','resized_bgr_concat_sha256','media_sha256','feature_shape']
    for item in json.loads(args.pilot.read_text())['records']:
        name=item['video_id']+'.jsonl.gz';fresh=lines(out/'preflight'/name)[0];old=lines(source/'preflight'/name)[0]
        if any(fresh[k]!=old[k] for k in pixel_keys):raise ValueError('Exact development pixel/tensor/clock parity failed '+name)
    config=json.loads(args.config.read_text());checkpoints=pipeline.get_checkpoints(source/'training')
    items=[r for r in json.loads(args.development.read_text())['records'] if r['role']=='validation']
    records={r['video_id']:lines(source/'development/features'/(r['video_id']+'.jsonl.gz'))[0] for r in items}
    index=json.loads((source/'development/feature_index.json').read_text())
    for item in items:
        name=item['video_id']
        if sha(source/'development/features'/(name+'.jsonl.gz'))!=index[name]:raise ValueError('Validation cache archive changed '+name)
    predictions=pipeline.predict(records,checkpoints);logged={};parity=[]
    for path in (source/'training').glob('gpu*/validation_predictions.jsonl.gz'):
        for row in lines(path):
            key=(row['mode'],row['seed']);prob=1/(1+np.exp(-np.asarray(row['logits'],np.float64)));current=predictions[key][row['video_id']]
            delta=float(np.max(np.abs(prob-np.asarray(current['probabilities']))));phase_delta=float(np.max(np.abs(np.asarray(row['phase_s'])-np.asarray(current['phase_s'])))) if row['phase_s'] is not None else 0.
            parity.append(dict(mode=key[0],seed=key[1],video_id=row['video_id'],probability_delta=delta,phase_delta_s=phase_delta))
            logged.setdefault(key,{})[row['video_id']]=dict(probabilities=prob.tolist(),phase_s=row['phase_s'])
    if len(parity)!=33*len(items) or any(max(r['probability_delta'],r['phase_delta_s'])>1e-5 for r in parity):raise ValueError('Locked validation probability/phase tolerance failed')
    bank,_=pipeline.ensembles(predictions,config['modes'],config['seeds']);old_bank,_=pipeline.ensembles(logged,config['modes'],config['seeds'])
    profiles={'Primary':lock['primary'],'Secondary':lock['secondary'],**lock['per_architecture_profiles']}
    profiles.update({'matched/'+mode:dict(ensemble=mode,high=.5,cooldown_s=1.5,phase_gate=False,decision='causal_peak') for mode in config['modes']})
    fresh=pipeline.score_profiles(items,records,bank,profiles);old=pipeline.score_profiles(items,records,old_bank,profiles);metrics=json.loads((source/'validation/profile_metrics.json').read_text())
    for name in profiles:
        if fresh[name]['metrics']!=metrics[name]:raise ValueError('Original canonical validation event metrics changed '+name)
        for vid,prediction in fresh[name]['predictions'].items():
            prior=old[name]['predictions'][vid]
            signature=lambda p:([{k:v for k,v in e.items() if k!='score'} for e in p['events']],p['active_flags'])
            if signature(prediction)!=signature(prior):raise ValueError('Logged-vs-new validation gate/event parity failed '+name+'/'+vid)
    # Copy the ORIGINAL lock bytes; never repeat validation threshold selection.
    shutil.copytree(source/'training',out/'training');shutil.copytree(source/'validation',out/'validation')
    new_json(out/'validation/continuation_parity.json',dict(status='PIXEL_TENSOR_PROBABILITY_GATE_EVENT_PARITY_PASSED',pixel_tensor_development_videos=4,probability_tolerance=1e-5,comparisons=parity,all_original_profile_metrics_equal=True,all_logged_event_decisions_equal=True,original_lock_sha256=sha(old_lock)))
    (out/'development').mkdir();shutil.copyfile(source/'development/feature_index.json',out/'development/feature_index.json')
    new_json(out/'development/feature_source.json',dict(kernel='laqun0211/dacn-e4-multimodal-full-v079/1',path='results/full/development/features'))
    shutil.copyfile(source.parent/'input_hashes.json',out.parent/'original_fitting_input_hashes.json')
    print('CONTINUATION_PARITY_PASSED_NO_RESELECTION',sha(old_lock),flush=True)
    del predictions,logged,bank,old_bank,records,fresh,old;torch.cuda.empty_cache()
    # First final-cache read in this session is after all development parity gates.
    final=json.loads(args.final_manifest.read_text());final_records={};sources={};missing=[];truncated=[];archived_final_hashes={}
    for summary_path in (source/'final_features').glob('final_shard*_summary.json'):
        for row in json.loads(summary_path.read_text())['records']:archived_final_hashes[row['video_id']]=row['sha256']
    for item in final['records']:
        name=item['video_id'];path=source/'final_features/features'/(name+'.jsonl.gz')
        if not path.exists():missing.append(item);continue
        if name in archived_final_hashes and sha(path)!=archived_final_hashes[name]:raise ValueError('Completed historical final cache SHA changed '+name)
        try:
            loaded=lines(path)
            if len(loaded)>1:raise ValueError('Unexpected multiple records in one cache '+name)
            record=loaded[0]
        except (EOFError,gzip.BadGzipFile,json.JSONDecodeError,IndexError) as exc:
            truncated.append(dict(video_id=name,exception=type(exc).__name__,old_partial_sha256=sha(path)));missing.append(item);continue
        if (record['video_id']!=name or record['source']!=item['source'] or record['media_sha256']!=item['declared_media_sha256'] or record['role']!='protected_final'
                or record['schema']!='kaggle_multimodal_cleanexpert_f16_v3' or record['feature_producer_sha256']!=inputs['src/kaggle_multimodal.py']
                or record['clean_expert_sha256']!='7caf2c19bb75c2d36e78d4de8886fc33e76af3819d8c488728c25e2e722c9929'
                or not record['runtime_device'].startswith('cuda') or record['native_frames']!=item['declared_frames'] or len(record['native_pts_s'])!=item['declared_frames']):raise ValueError('Complete old final cache has conflicting lineage '+name)
        features(record)  # Kaggle-only shape/finite/causal-time validation.
        final_records[name]=record;sources[name]=dict(kernel='laqun0211/dacn-e4-multimodal-full-v079/1',file='results/full/final_features/features/'+path.name,sha256=sha(path),matched_original_shard_SHA=name in archived_final_hashes)
    new_json(out/'interrupted_cache_recovery.json',dict(preserved_valid=len(final_records),missing=len(missing),truncated_preserved_in_original_output=truncated))
    print('CONTINUATION_CACHE_SCOPE',len(final_records),len(missing),flush=True)
    if missing:
        scratch=Path('/tmp/continuation_missing_final_manifest.json');scratch.write_text(json.dumps(dict(records=missing)))
        final_out=out/'final_features';final_out.mkdir();devices=min(2,torch.cuda.device_count());commands=[]
        for shard in range(devices):commands.append([sys.executable,'-u','scripts/maintenance/kaggle_multimodal_pipeline.py','--stage','extract','--phase','final','--manifest',str(scratch),'--lock',str(out/'validation/locked_configuration.json'),'--out',str(final_out/'features'),'--shard',str(shard),'--shards',str(devices)])
        pipeline.spawn_and_wait(commands,final_out)
        for item in missing:
            name=item['video_id'];path=final_out/'features'/(name+'.jsonl.gz');final_records[name]=lines(path)[0];sources[name]=dict(kernel=args.current_kernel,file='results/full/final_features/features/'+path.name,sha256=sha(path))
    if len(final_records)!=333:raise ValueError('Frozen final source scope incomplete')
    new_json(out/'final_feature_sources.json',sources)
    selection={k:lock[k] for k in ['primary','secondary','primary_key','secondary_key','primary_metrics','secondary_metrics','clock_only_best','clock_key','selection','per_architecture_profiles']}
    provenance=dict(status='LOCKED_FINAL_CONTINUATION_NO_NEW_FIT',original_kernel='laqun0211/dacn-e4-multimodal-full-v079/1',continuation_kernel=args.current_kernel,original_lock_sha256=sha(old_lock),original_lock_bytes_retained=True,threshold_reselection=False,old_final_caches_reused=len(final_records)-len(missing),new_final_caches=len(missing),development_parity='Exact4video pixels/f16/PTS; <=1e-5 validation probability/phase and identical gate/events; original canonical profile metrics unchanged',new_training=False,scope='Same33 frozen heads, recipe and final GT. Resource continuation only; no best-test configuration selection.')
    report=evaluate_locked_final(args,final,final_records,checkpoints,config,profiles,selection,out/'validation/locked_configuration.json',out,provenance)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=Path('/kaggle/input'));p.add_argument('--out',type=Path,required=True);p.add_argument('--current-kernel',required=True)
    for name in ['config','development','final-manifest','pilot','legacy','function-contract']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
