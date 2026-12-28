"""Zero-fit cache continuation; unchanged v118 models/recipe, staged free-quota admission."""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys
import time


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    import torch
    from src.local_spatial_training import prepare_feature_bank,file_sha,normalize_map,group_weights,weighted_mil_loss
    from src.linear_spatial_probe import make_head
    from src.spatial_scene_probe import roi_mask
    from src.research_state_codec import decode,encode
    from scripts.maintenance.train_linear_spatial_head import load_bank
    from scripts.maintenance.select_linear_spatial_profiles import choose
    from src.cloud_locked_finalization import evaluate_locked_final
    from src.cloud_gpu_launch import run_cuda_workers
    import scripts.maintenance.kaggle_multimodal_pipeline as p
    if not torch.cuda.is_available() or torch.cuda.device_count()!=2:raise RuntimeError('Registered run requires actual2freeKaggleT4 devices, never silent fallback')
    if torch.__version__!='2.11.0+cu130' or np.__version__!='2.1.3' or any('T4' not in torch.cuda.get_device_name(i) for i in range(2)):raise RuntimeError('Pinned v109 CUDA/T4 runtime differs')
    torch.cuda.set_device(0);torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True);started=time.time();deadline=started+args.budget_seconds-120;config=json.loads(args.config.read_text())
    previous=Path('/kaggle/working/results/study');stop=json.loads((previous/'budget_stop.json').read_text())
    if stop['status']!='FULL_FIT_NOT_STARTED_FREE_BUDGET_INSUFFICIENT' or stop['new_experiment_fits']!=0 or (previous/'training').exists():raise ValueError('Only zero-fit cache continuation allowed; never rerun/resume trainedmodels here')
    meta_path=Path('/tmp/linear_spatial_v118/full_data/point_cache_metadata.json');meta=json.loads(meta_path.read_text())
    if file_sha(Path(meta['cache_path']))!=meta['cache_sha256']:raise ValueError('RawF16pointcache changed; never alterhash')
    expected={'development':args.development,'background':args.background,'regions':args.regions}
    if any(meta['source_release_hashes'][name]!=file_sha(path) for name,path in expected.items()):raise ValueError('Source release changed')
    original=json.loads((args.source.parent/'input_hashes.json').read_text())
    for name in ['src/scene_visual_model.py','src/cloud_scene_evaluation.py','src/expanded_event_evaluator.py']:
        if file_sha(Path(name))!=original[name]:raise ValueError('Frozen nativeevent evaluator changed')
    p.new_json(args.out/'point_cache_provenance.json',{k:v for k,v in meta.items() if k!='cache_path'})
    measured=json.loads((previous/'framepack_gpu_preflight.json').read_text());upper=measured['maximum_steady_batch_step_s']*89*config['epochs']*2+120
    p.new_json(args.out/'cache_continuation_binding.json',dict(status='SAME_R1_RAW_F16_CACHE_AND_RELEASE_SHA_VERIFIED_ZERO_PRIOR_FITS',raw_cache_sha256=meta['cache_sha256'],source_release_hashes=meta['source_release_hashes'],original_budget_stop=stop,training_upper_seconds=upper,admission='Staged checkpointadmission: enoughforfresh3fits+completeVAL; FinalonlyafterVALlockandwithinactualfreequota. Numericalrecipe/grid/floorunchanged.',original_training_workers_unchanged=True))
    if deadline-time.time()<upper+700:
        p.new_json(args.out/'budget_stop.json',dict(status='NOT_ENOUGH_FOR_TRAIN_AND_COMPLETE_VAL',new_experiment_fits=0));return
    training=args.out/'training';training.mkdir();commands=[]
    for shard in range(2):commands.append([sys.executable,'-u','scripts/maintenance/train_linear_spatial_head.py','--metadata',str(meta_path),'--config',str(args.config),'--out',str(training/('cuda'+str(shard))),'--device','cuda:0','--deadline',str(deadline),'--shard',str(shard),'--shards','2'])
    run_cuda_workers(commands,training)
    if list(training.glob('*/budget_stop.json')):p.new_json(args.out/'budget_stop.json',dict(status='HEAD_TRAINING_INTERRUPTED_CHECKPOINTS_PRESERVED'));return
    paths=sorted(training.glob('*/linear960_seed*.jsonl.gz'));checkpoints=[p.lines(path)[0] for path in paths]
    if len(checkpoints)!=3 or {c['seed'] for c in checkpoints}!={42,123,2026} or any(c['epochs']<21 or c['point_cache_sha256']!=meta['cache_sha256'] for c in checkpoints):raise ValueError('Three complete same-data seeded models required')
    p.new_json(args.out/'training_complete.json',dict(status='ALL3_LINEAR_SPATIAL_SEEDS_COMPLETE',checkpoints_sha256={str(path.relative_to(training)):file_sha(path) for path in paths},runs=[dict(seed=c['seed'],epochs=c['epochs'],best_epoch=c['best_epoch']) for c in checkpoints],source_release_hashes=meta['source_release_hashes'],point_cache_sha256=meta['cache_sha256'],training_platform='Kaggle CUDA Tesla T4',protected_reads=0))
    # Actual best-model point probabilities: batch16 vs canonical batch1 before full VAL.
    valbank,valrows=load_bank(meta,'cuda:0','validation');parity=[];lookup={c['seed']:c for c in checkpoints}
    for path in training.glob('*/validation_point_predictions.jsonl.gz'):
        for row in p.lines(path):
            c=lookup[row['seed']];m=make_head('local').cuda().eval();m.load_state_dict(decode(c['state']));observed=[]
            with torch.inference_mode():
                for x in valbank:observed.append(float(torch.sigmoid(m(x[None]).flatten().amax())))
            expected=row['predictions']
            if [r['example_id'] for r in expected]!=[r['id'] for r in valrows]:raise ValueError('VAL point prediction identities differ')
            difference=max(abs(a-r['global_probability']) for a,r in zip(observed,expected));parity.append(dict(seed=c['seed'],points=len(observed),max_probability_delta=difference))
            if difference>1e-5:raise ValueError('Trained spatial point batch confidence exceeds unchanged tolerance')
            del m
    p.new_json(args.out/'trained_point_probability_parity.json',dict(tolerance=1e-5,comparisons=parity));del valbank;torch.cuda.empty_cache()
    development=json.loads(args.development.read_text())['records'];validation_items=[r for r in development if r['role']=='validation'];val_manifest=work/'validation_manifest.json';p.new_json(val_manifest,dict(records=validation_items));index_path=args.source/'development/feature_index.json'
    def infer(phase,manifest_path,features,index,lock=None):
        destination=args.out/('inference_'+phase);destination.mkdir();commands=[]
        for shard in range(2):
            command=[sys.executable,'-u','scripts/maintenance/infer_linear_spatial_scene.py','--input',str(args.input),'--device','cuda:0','--phase',phase,'--deadline',str(deadline),'--shard',str(shard),'--shards','2','--checkpoints',*[str(p) for p in paths],'--manifest',str(manifest_path),'--features',str(features),'--feature-index',str(index),'--out',str(destination/('cuda'+str(shard)))]
            if lock is not None:command+=['--lock',str(lock)]
            commands.append(command)
        run_cuda_workers(commands,destination)
        if list(destination.glob('*/budget_stop.json')):return None
        found={};records={}
        for summary_path in destination.glob('*/summary.json'):
            summary=json.loads(summary_path.read_text())
            if summary['status']!='LINEAR_SPATIAL_INFERENCE_SHARD_COMPLETE':raise ValueError('Noncomplete inference producer')
            for row in summary['records']:
                vid=row['video_id'];path=summary_path.parent/row['relative_path']
                if vid in found or file_sha(path)!=row['sha256']:raise ValueError('Duplicate/changed canonical score archive')
                data=p.lines(path);values=data[1:];found[vid]=dict(probabilities=[r['mean_probability'] for r in values],phase_s=None)
                source_path=features/(vid+'.jsonl.gz')
                if file_sha(source_path)!=data[0]['source_canonical_archive_sha256']:raise ValueError('Score/native metadata archive differs')
                records[vid]=p.lines(source_path)[0]
        expected={i['video_id'] for i in json.loads(manifest_path.read_text())['records']}
        if set(found)!=expected:raise ValueError('Inference source population incomplete')
        return found,records
    result=infer('validation',val_manifest,args.source/'development/features',index_path)
    if result is None:p.new_json(args.out/'budget_stop.json',dict(status='VALIDATION_INFERENCE_INTERRUPTED_NO_FINAL_LOCK'));return
    signals,records=result;bank={'linear960_3seed':signals,'constant_reference':{vid:dict(probabilities=[.5]*len(r['timestamps_s']),phase_s=None) for vid,r in records.items()}};definitions={name:dict(operator='raw',mature_observations=None,eligible_primary=name=='linear960_3seed',eligible_secondary=name=='linear960_3seed',scope='Trained3seed ensemble' if name=='linear960_3seed' else 'Untrained content-free constant diagnostic, never eligible') for name in bank};
    try:selection,profiles,grid,probes=choose(validation_items,records,bank,definitions,json.loads(args.background.read_text()),config['thresholds'],args.out)
    except ValueError as exc:
        if 'No registered Secondary satisfies VAL Recall>=0.40' not in str(exc):raise
        p.new_json(args.out/'validation_stop.json',dict(status='VALIDATION_SECONDARY_FLOOR_NOT_MET_NO_FINAL_READ',reason=str(exc),protected_feature_or_media_reads=0,training_complete=True));return
    validation=args.out/'validation';validation.mkdir();p.new_json(validation/'validation_grid.json',grid);p.new_json(validation/'background_probes.json',probes)
    lock=dict(status='LOCKED_BEFORE_FINAL_MEDIA_READ',locked_at=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),test_feature_reads_for_selection=0,**selection,profiles=profiles,ensemble_definitions=definitions,config_sha256=file_sha(args.config),checkpoints_sha256={str(path.relative_to(training)):file_sha(path) for path in paths},source_release_hashes=meta['source_release_hashes'],point_cache_sha256=meta['cache_sha256']);lock_path=validation/'locked_configuration.json';p.new_json(lock_path,lock);p.new_json(validation/'profile_metrics.json',{k:v['metrics'] for k,v in p.score_profiles(validation_items,records,bank,profiles).items()});print('LINEAR_SPATIAL_VALIDATION_LOCKED',json.dumps(selection),flush=True)
    del records,bank,signals
    if time.time()>deadline-120:p.new_json(args.out/'budget_stop.json',dict(status='VALIDATION_LOCKED_FINAL_NOT_STARTED'));return
    final=json.loads(args.final_manifest.read_text());archives={}
    for path in (args.source/'final_features').glob('final_shard*_summary.json'):
        for row in json.loads(path.read_text())['records']:archives[row['video_id']]=row['sha256']
    if set(archives)!={r['video_id'] for r in final['records']}:raise ValueError('Frozen333 native metadata index incomplete')
    final_index=work/'final_feature_index.json';p.new_json(final_index,archives);result=infer('final',args.final_manifest,args.source/'final_features/features',final_index,lock_path)
    if result is None:p.new_json(args.out/'budget_stop.json',dict(status='FINAL_INFERENCE_INTERRUPTED_LOCK_PRESERVED_NO_PARTIAL_QUALITY_SCORE'));return
    signals,records=result;bank={'linear960_3seed':signals,'constant_reference':{vid:dict(probabilities=[.5]*len(r['timestamps_s']),phase_s=None) for vid,r in records.items()}};provenance=dict(status='FRESH_LINEAR_SPATIAL_TEMPORAL_MIL',training_platform='Kaggle CUDA Tesla T4',data_preparation='FourfreeKaggleCPU lossless shared framepack producers',encoder='Frozen genericCOCOf59P3 at960, no projectB0, no2track prerequisite, noGTcrop atdeployment',model='3freshseeds/129parameterlinearhead, sharedlinear1x1, A+D andsourcebalancedregionMIL',labels='830publicpointregions and3correctedeventpoints retainedasweakscene-only; original709/17TRAIN and124/10VAL; same48/30BGexactpoints. No negativeunknownpositiveframes orhumangoldpromotion.',engineering_controls='v1092x2/resolution controls remainengineering only; firstfullstudysinglelinear960method, noqualityablationclaim',limitations_override='Author point/region and author-normal/assistant BG labels are not uniformly firstcontact/pixel Gold.3usercorrectedpoints preserved, associated publicbboxnot transferred to anotherframe.17authornormalTRAINvideos+9BGsites limitnormaldiversity. Knownbg41removed/allB0inputs excluded, globalcamera/pretraining independenceprovisional. C/new already consumed, not freshunbiased test. Wholepipeline changesrepresentation/spatialsupervision/loss; no one-factor E3/E4 attribution. OriginalGT/native+.50/fullnormalexposure/uncappedFSM retained. No target guarantee.')
    report=evaluate_locked_final(args,final,records,checkpoints,config,profiles,selection,lock_path,args.out,provenance,bank_override=bank);p.new_json(args.out/'execution_complete.json',dict(status='LINEAR_SPATIAL_3SEEDS_VAL_LOCKED_REFERENCE_FINAL_COMPLETE',target_met=report['target_met'],training_platform='Kaggle CUDA Tesla T4',local_heavy_computation=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('/kaggle/input'));p.add_argument('--budget-seconds',type=int,required=True);p.add_argument('--preflight-only',action='store_true')
    for name in ['source','development','regions','background','protected','config','sources','final-manifest','legacy','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
