"""GPU-gated local spatial MIL: fresh heads, complete VAL lock, unchanged reference final."""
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
    args.out.mkdir(parents=True);started=time.time();deadline=started+args.budget_seconds-180;config=json.loads(args.config.read_text());sources=json.loads(args.sources.read_text());original=json.loads((args.source.parent/'input_hashes.json').read_text())
    for name in ['src/scene_visual_model.py','src/cloud_scene_evaluation.py','src/expanded_event_evaluator.py']:
        if file_sha(Path(name))!=original[name]:raise ValueError('Frozen event evaluator or nativeFSM differs')
    modules=['tests.test_linear_spatial_probe','tests.test_cloud_gpu_launch','tests.test_spatial_scene_probe','tests.test_local_spatial_training','tests.test_spatial_framepack','tests.test_scene_visual_model','tests.test_window_event_loss']
    units=subprocess.run([sys.executable,'-m','unittest',*modules,'-v'],capture_output=True,text=True);(args.out/'unit_tests.log').write_text(units.stdout+units.stderr)
    if units.returncode:raise RuntimeError('Local spatial full-bundle units failed before data/fits')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_linear_spatial_study;import scripts.maintenance.train_linear_spatial_head;import scripts.maintenance.infer_linear_spatial_scene;assert 'torch' not in sys.modules;print('ISOLATED_LINEAR_SPATIAL_BUNDLE_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True);(args.out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise RuntimeError('Isolated local spatial full bundle failed')
    work=Path('/tmp/linear_spatial_v118');work.mkdir();pilot_dir=work/'pilot';pilot_dir.mkdir();pilot_meta_path=prepare_feature_bank(args,sources['pilot_sources'],pilot_dir,True);pilot=json.loads(pilot_meta_path.read_text());pilot_bank,rows=load_bank(pilot,'cuda:0','training');labels=torch.tensor([r['group']=='positive' for r in rows],device='cuda:0');masks=torch.stack([roi_mask(r['roi_norm_canvas'],120,120,'cuda:0') if r['roi_norm_canvas'] is not None else torch.ones(120,120,dtype=torch.bool,device='cuda:0') for r in rows]);groups={g:[i for i,r in enumerate(rows) if r['group']==g] for g in ['positive','author_normal','reviewed_background']};ids=[groups['positive'][i%len(groups['positive'])] for i in range(8)]+[groups['author_normal'][i%len(groups['author_normal'])] for i in range(4)]+[groups['reviewed_background'][i%len(groups['reviewed_background'])] for i in range(4)];indices=torch.tensor(ids,device='cuda:0');weights=torch.tensor([.5/8]*8+[.25/4]*8,device='cuda:0');torch.manual_seed(42);model=make_head('local').cuda().train();optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001);times=[]
    for step in range(8):
        torch.cuda.synchronize();begin=time.monotonic();optimizer.zero_grad();z=model(pilot_bank[indices]);loss=weighted_mil_loss(z,labels[indices],masks[indices],weights);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step();torch.cuda.synchronize();elapsed=time.monotonic()-begin
        if not torch.isfinite(loss):raise ValueError('Actual framepack batch16 pilot nonfinite')
        if step>=3:times.append(elapsed)
    model.eval()
    with torch.inference_mode():
        batch=torch.sigmoid(model(pilot_bank).flatten(1).amax(1));single=torch.cat([torch.sigmoid(model(x[None]).flatten(1).amax(1)) for x in pilot_bank]);delta=float((batch-single).abs().max())
    if delta>1e-5:raise ValueError('Actual framepack confidence batch tolerance exceeded')
    state=decode(encode(dict(model=model.state_dict(),optimizer=optimizer.state_dict())))
    if any(not torch.equal(v.detach().cpu(),state['model'][k]) for k,v in model.state_dict().items()):raise ValueError('Actual spatial optimizer/model serialization differs')
    bank_bytes=1127*128*120*120*4;memory=[dict(device=i,free_bytes=torch.cuda.mem_get_info(i)[0],total_bytes=torch.cuda.mem_get_info(i)[1]) for i in range(2)]
    if any(m['free_bytes']<bank_bytes+1_500_000_000 for m in memory):raise RuntimeError('GPU-resident full point bank lacks measured VRAM margin')
    p.new_json(args.out/'framepack_gpu_preflight.json',dict(status='REAL4TRAIN_FRAMEPACK_FP16_NORMALIZE_BATCH16_BACKWARD_STATE_PASS',videos=4,supervised_current_points=len(rows),parameter_count=sum(p.numel() for p in model.parameters()),engineering_optimizer_steps=8,timed_steady_steps=times,maximum_steady_batch_step_s=max(times),median_steady_batch_step_s=float(np.median(times)),max_probability_delta=delta,tolerance=1e-5,full_fp32_point_bank_bytes=bank_bytes,actual_memory=memory,new_experiment_fits=0,held_reads=0,scope='LosslessPNG/native/pixel upstream bound; P3+pairF16+TRAINscaler+head engineering only, not quality. Entire rawpoint bank remains/tmp.'))
    del model,optimizer,pilot_bank,masks,labels,indices;torch.cuda.empty_cache()
    # Same one-resolution 3-head worker and two actual T4devices, TRAIN scenes only.
    benchmark=args.out/'dual_device_benchmark';benchmark.mkdir();engineering_paths=[]
    for seed in [42,123,2026]:
        torch.manual_seed(seed);m=make_head('local');checkpoint=dict(schema='engineering_linear_spatial_head_v1',seed=seed,resolution=960,spatial_policy='local',epochs=0,state=encode(m.state_dict()),mean_fp32=pilot['mean_fp32'],scale_fp32=pilot['scale_fp32'],source_release_hashes=pilot['source_release_hashes'],scope='Fresh untrained head for engineering throughput only; NOT experimental weights or quality result');path=benchmark/f'engineering_seed{seed}.jsonl.gz'
        with gzip.open(path,'xt') as f:f.write(json.dumps(checkpoint,separators=(',',':'))+'\n')
        engineering_paths.append(path)
    ids={r['video_id'] for r in pilot['rows']};items=[i for i in json.loads(args.development.read_text())['records'] if i['video_id'] in ids];manifest_path=work/'benchmark_manifest.json';p.new_json(manifest_path,dict(records=items));commands=[];start=time.monotonic()
    for shard in range(2):commands.append([sys.executable,'-u','scripts/maintenance/infer_linear_spatial_scene.py','--input',str(args.input),'--device','cuda:0','--phase','benchmark','--deadline',str(deadline),'--shard',str(shard),'--shards','2','--checkpoints',*[str(p) for p in engineering_paths],'--manifest',str(manifest_path),'--features',str(args.source/'development/features'),'--feature-index',str(args.source/'development/feature_index.json'),'--out',str(benchmark/('cuda'+str(shard)))])
    run_cuda_workers(commands,benchmark);elapsed=time.monotonic()-start;bench_summaries=[json.loads(p.read_text()) for p in benchmark.glob('*/summary.json')]
    if len(bench_summaries)!=2 or any(s['status']!='LINEAR_SPATIAL_INFERENCE_SHARD_COMPLETE' for s in bench_summaries):raise RuntimeError('Actual dual-device budget benchmark incomplete')
    observations=sum(r['observations'] for s in bench_summaries for r in s['records']);p.new_json(benchmark/'benchmark_summary.json',dict(status='DUAL_T4_CANONICAL_LOCAL960_3_HEAD_ENGINEERING_COMPLETE',selected_observations=observations,wall_elapsed_s=elapsed,aggregate_selected_observations_per_s=observations/elapsed,records=[r for s in bench_summaries for r in s['records']],new_experiment_fits=0,held_reads=0,scope='Same4TRAIN scenes partitioned2workers. Wholeprefixdecode+P3+A/D+F16normalization+3untrainedheads+scorefileSHA. Startup included in wall. Does NOT prove performance on other codecs or quality.'))
    if args.preflight_only:
        p.new_json(args.out/'preflight_complete.json',dict(status='LINEAR_SPATIAL_FULL_EXECUTION_PREFLIGHT_PASS',new_experiment_fits=0,protected_reads=0,training_platform='Kaggle CUDA Tesla T4',runtime=dict(torch=torch.__version__,numpy=np.__version__,cuda_devices=2)));print('LINEAR_SPATIAL_EXECUTION_PREFLIGHT_PASS',flush=True);return
    if not sources['full_sources']:raise ValueError('Four completed full framepack sources required')
    cache_dir=work/'full_data';cache_dir.mkdir();meta_path=prepare_feature_bank(args,sources['full_sources'],cache_dir,False);meta=json.loads(meta_path.read_text());p.new_json(args.out/'point_cache_provenance.json',{k:v for k,v in meta.items() if k not in ['cache_path']});train_budget=max(times)*89*config['epochs']*2+120
    # Training max2seeds on one device, and a conservative reserved budget for complete VAL/final.
    if time.time()+train_budget+config['inference_reserve_seconds']>deadline:
        p.new_json(args.out/'budget_stop.json',dict(status='FULL_FIT_NOT_STARTED_FREE_BUDGET_INSUFFICIENT',actual_seconds_remaining=deadline-time.time(),worst_case_two_seed_training_seconds=train_budget,inference_reserve_seconds=config['inference_reserve_seconds'],source_cache_complete=True,new_experiment_fits=0));return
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
