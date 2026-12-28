"""GPU-gated local spatial MIL: fresh heads, complete VAL lock, unchanged reference final."""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys
import time


def replay_smoke(args, paths, work, deadline):
    from src.cloud_gpu_launch import run_cuda_workers
    from src.scene_visual_model import episodes_on_native_clock
    import scripts.maintenance.kaggle_multimodal_pipeline as p
    development = json.loads(args.development.read_text())['records']
    positive = [i for i in development if i['role'] == 'validation' and i['status'] == 'accepted_point'][:3]
    normal = [i for i in development if i['role'] == 'validation' and i['status'] == 'accepted_author_normal_clip'][:1]
    items = positive + normal
    if len(items) != 4:
        raise ValueError('Four real validation sources required before larger inference')
    # Each isolated GPU receives the SAME four sources, with distinct scratch shard IDs.
    manifest = work / 'actual_smoke_manifest.json'
    p.new_json(manifest, dict(records=[r for item in items for r in [item, item]]))
    destination = args.out / 'actual_val_replay'
    destination.mkdir()
    commands = []
    for shard in range(2):
        commands.append([sys.executable, '-u', 'scripts/maintenance/infer_linear_spatial_scene_clock6.py', '--input', str(args.input), '--device', 'cuda:0', '--phase', 'validation', '--deadline', str(deadline), '--shard', str(shard), '--shards', '2', '--checkpoints', *map(str, paths), '--manifest', str(manifest), '--features', str(args.source / 'development/features'), '--feature-index', str(args.source / 'development/feature_index.json'), '--out', str(destination / ('cuda' + str(shard)))])
    run_cuda_workers(commands, destination)
    streams = {}
    for path in destination.glob('*/summary.json'):
        summary = json.loads(path.read_text())
        if summary['status'] != 'LINEAR_SPATIAL_INFERENCE_SHARD_COMPLETE' or len(summary['records']) != 4:
            raise ValueError('Actual smoke source incomplete')
        for row in summary['records']:
            file = path.parent / row['relative_path']
            if p.sha(file) != row['sha256'] or not row['pixel_binding_exact']:
                raise ValueError('Actual smoke file/pixel binding differs')
            streams[(summary['shard'], row['video_id'])] = p.lines(file)[1:]
    comparisons = []
    for item in items:
        vid = item['video_id']
        a, b = streams[(0, vid)], streams[(1, vid)]
        if [(r['frame_index'], r['timestamp_s']) for r in a] != [(r['frame_index'], r['timestamp_s']) for r in b]:
            raise ValueError('Cross-device native observations differ')
        delta = max(abs(x['mean_probability'] - y['mean_probability']) for x, y in zip(a, b))
        if delta > 1e-5:
            raise ValueError('Actual GPU confidence guard exceeded; never widen')
        record = p.lines(args.source / 'development/features' / (vid + '.jsonl.gz'))[0]
        for high in [.01, .03] + [round(i * .05, 2) for i in range(1, 20)] + [.97]:
            for cooldown in [0., 1.5, 3.]:
                for decision in ['level', 'causal_peak']:
                    first = episodes_on_native_clock(record, [r['mean_probability'] for r in a], record['native_pts_s'], high, cooldown, decision)
                    second = episodes_on_native_clock(record, [r['mean_probability'] for r in b], record['native_pts_s'], high, cooldown, decision)
                    if first != second:
                        raise ValueError('Actual native gates/events differ across GPU replay')
        comparisons.append(dict(video_id=vid, observations=len(a), max_probability_delta=delta, exact_native_gate_event_profiles=132))
    p.new_json(args.out / 'actual_video_preflight.json', dict(status='FOUR_REAL_VAL_MP4_PIXEL_SCORE_NATIVE_GATE_EVENT_PASS', comparisons=comparisons, tolerance=1e-5, new_fits=0, held_reads=0))
    print('FROZEN_LINEAR_ACTUAL_VIDEO_PREFLIGHT_PASS', flush=True)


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
    args.out.mkdir(parents=True);work=Path('/tmp/feature_clock_evaluation_v126');work.mkdir();started=time.time();deadline=started+args.budget_seconds-120;config=json.loads(args.config.read_text())
    model_root=args.models;training=model_root/'training';trained=json.loads((model_root/'training_complete.json').read_text())
    if trained['status']!='ALL3_LINEAR_SPATIAL_SEEDS_COMPLETE' or {r['seed'] for r in trained['runs']}!={42,123,2026}:raise ValueError('Exactcompleted3models required')
    paths=[training/name for name in trained['checkpoints_sha256']]
    if any(file_sha(path)!=trained['checkpoints_sha256'][str(path.relative_to(training))] for path in paths):raise ValueError('Trainedweights changed')
    checkpoints=[p.lines(path)[0] for path in paths];meta=json.loads((model_root/'point_cache_provenance.json').read_text())
    if any(c['epochs']<21 or c['parameter_count']!=129 or c['point_cache_sha256']!=meta['cache_sha256'] or c['config']!=config for c in checkpoints):raise ValueError('Model/data/recipe boundary changed')
    original=json.loads((args.source.parent/'input_hashes.json').read_text())
    for name in ['src/scene_visual_model.py','src/cloud_scene_evaluation.py','src/expanded_event_evaluator.py']:
        if file_sha(Path(name))!=original[name]:raise ValueError('Frozen nativeevent implementation changed')
    p.new_json(args.out/'model_source_verification.json',dict(status='SAME3_T4_MODELS_NO_NEW_FITS',runs=trained['runs'],checkpoints_sha256=trained['checkpoints_sha256'],source_release_hashes=trained['source_release_hashes'],point_cache_sha256=meta['cache_sha256'],new_fits=0,held_reads=0))
    tests = subprocess.run([sys.executable, '-m', 'unittest', 'tests.test_feature_clock_policy', 'tests.test_cloud_phase_scratch', 'tests.test_linear_temporal_calibration', 'tests.test_linear_spatial_probe', 'tests.test_cloud_gpu_launch', 'tests.test_scene_visual_model', '-v'], capture_output=True, text=True)
    (args.out / 'unit_tests.log').write_text(tests.stdout + tests.stderr)
    if tests.returncode:
        raise RuntimeError('Frozen evaluation bundle unit gates failed')
    probe = subprocess.run([sys.executable, '-I', '-c', "import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_feature_clock_evaluation;assert 'torch' not in sys.modules;print('ISOLATED_EVALUATION_ONLY_IMPORT_PASS')", str(Path.cwd())], capture_output=True, text=True)
    (args.out / 'isolated_import.log').write_text(probe.stdout + probe.stderr)
    if probe.returncode:
        raise RuntimeError('Evaluation-only isolated bundle import failed')
    from src.feature_clock_diagnostic import diagnose
    diagnose(args,model_root,checkpoints,work)
    replay_smoke(args, paths, work, deadline)
    from src.cloud_phase_scratch import preserve_smoke_scratch
    preserved = preserve_smoke_scratch('/tmp/linear_spatial_inference', '/tmp/linear_spatial_inference_smoke_preserved')
    p.new_json(args.out / 'scratch_phase_preservation.json', preserved)
    development=json.loads(args.development.read_text())['records'];validation_items=[r for r in development if r['role']=='validation'];val_manifest=work/'validation_manifest.json';p.new_json(val_manifest,dict(records=validation_items));index_path=args.source/'development/feature_index.json'
    def infer(phase,manifest_path,features,index,lock=None):
        destination=args.out/('inference_'+phase);destination.mkdir();commands=[]
        for shard in range(2):
            command=[sys.executable,'-u','scripts/maintenance/infer_linear_spatial_scene_clock6.py','--input',str(args.input),'--device','cuda:0','--phase',phase,'--deadline',str(deadline),'--shard',str(shard),'--shards','2','--checkpoints',*[str(p) for p in paths],'--manifest',str(manifest_path),'--features',str(features),'--feature-index',str(index),'--out',str(destination/('cuda'+str(shard)))]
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
    signals,records=result
    parity=[];point_streams={}
    for summary_path in (args.out/'inference_validation').glob('*/summary.json'):
        for row in json.loads(summary_path.read_text())['records']:
            data=p.lines(summary_path.parent/row['relative_path']);point_streams[row['video_id']]={r['frame_index']:r for r in data[1:]}
    for path in training.glob('*/validation_point_predictions.jsonl.gz'):
        for row in p.lines(path):
            seed=row['seed'];points=row['predictions'];metadata_rows=[r for r in meta['rows'] if r['role']=='validation']
            if [p['example_id'] for p in points]!=[r['id'] for r in metadata_rows]:raise ValueError('OriginalVALpoint identities differ')
            position=[42,123,2026].index(seed)
            difference=max(abs(point['global_probability']-point_streams[item['video_id']][item['native_frame_index']]['seed_probabilities'][position]) for point,item in zip(points,metadata_rows))
            if difference>1e-5:raise ValueError('Originaltraining-point/fullstream probability guard failed; no tolerance widening')
            parity.append(dict(seed=seed,points=len(points),max_probability_delta=difference,source='OriginalT4trainingbatch16 vsnewwholeprefixGPUstream',tolerance=1e-5))
    if len(parity)!=3 or sum(p['points'] for p in parity)!=702:raise ValueError('All702 original point comparisons required')
    p.new_json(args.out/'original_point_prediction_sources.json',parity)
    from src.linear_temporal_calibration import temporal_bank
    bank,definitions,roundtrip=temporal_bank(records,{vid:[rows[frame] for frame in records[vid]['frame_indices']] for vid,rows in point_streams.items()});p.new_json(args.out/'validation_inverse_probability_guard.json',roundtrip)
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
    signals,records=result
    final_streams={}
    for summary_path in (args.out/'inference_final').glob('*/summary.json'):
        for row in json.loads(summary_path.read_text())['records']:final_streams[row['video_id']]=p.lines(summary_path.parent/row['relative_path'])[1:]
    bank,_,roundtrip=temporal_bank(records,final_streams);p.new_json(args.out/'final_inverse_probability_guard.json',roundtrip)
    provenance=dict(new_fits_in_evaluation=0,trained_model_source='v122/88epochs',status='FEATURE_CLOCK_MATCHED_FROZEN_LINEAR_CAUSAL_EVALUATION',feature_clock_policy='round(nativePTS,6) matchestrainingcache; nativeGT/eventsunchanged',clock_repaired_inference_worker_sha256=file_sha(Path('scripts/maintenance/infer_linear_spatial_scene_clock6.py')),calibration_operator_sha256=file_sha(Path('src/linear_temporal_calibration.py')),training_platform='Kaggle CUDA Tesla T4',data_preparation='FourfreeKaggleCPU lossless shared framepack producers',encoder='Frozen genericCOCOf59P3 at960, no projectB0, no2track prerequisite, noGTcrop atdeployment',model='3freshseeds/129parameterlinearhead, sharedlinear1x1, A+D andsourcebalancedregionMIL',labels='830publicpointregions and3correctedeventpoints retainedasweakscene-only; original709/17TRAIN and124/10VAL; same48/30BGexactpoints. No negativeunknownpositiveframes orhumangoldpromotion.',engineering_controls='v1092x2/resolution controls remainengineering only; firstfullstudysinglelinear960method, noqualityablationclaim',limitations_override='Author point/region and author-normal/assistant BG labels are not uniformly firstcontact/pixel Gold.3usercorrectedpoints preserved, associated publicbboxnot transferred to anotherframe.17authornormalTRAINvideos+9BGsites limitnormaldiversity. Knownbg41removed/allB0inputs excluded, globalcamera/pretraining independenceprovisional. C/new already consumed, not freshunbiased test. Wholepipeline changesrepresentation/spatialsupervision/loss; no one-factor E3/E4 attribution. OriginalGT/native+.50/fullnormalexposure/uncappedFSM retained. No target guarantee.')
    report=evaluate_locked_final(args,final,records,checkpoints,config,profiles,selection,lock_path,args.out,provenance,bank_override=bank);p.new_json(args.out/'execution_complete.json',dict(status='LINEAR_SPATIAL_3SEEDS_VAL_LOCKED_REFERENCE_FINAL_COMPLETE',target_met=report['target_met'],training_platform='Kaggle CUDA Tesla T4',local_heavy_computation=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('/kaggle/input'));p.add_argument('--budget-seconds',type=int,required=True);p.add_argument('--preflight-only',action='store_true');p.add_argument('--models',type=Path,required=True)
    for name in ['source','development','regions','background','protected','config','sources','final-manifest','legacy','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
