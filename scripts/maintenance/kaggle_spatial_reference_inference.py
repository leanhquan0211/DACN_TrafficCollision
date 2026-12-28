"""Same three frozen T4 heads: actual VAL replay gate, then locked reference inference."""
from __future__ import annotations
import argparse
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
    from src.cloud_gpu_launch import run_cuda_workers
    from src.scene_visual_model import episodes_on_native_clock
    import scripts.maintenance.kaggle_multimodal_pipeline as p
    if torch.__version__ != '2.11.0+cu130' or np.__version__ != '2.1.3' or torch.cuda.device_count() != 2 or any('T4' not in torch.cuda.get_device_name(i) for i in range(2)):
        raise RuntimeError('Original two-T4 runtime required; no CPU/local numerical fallback')
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    deadline = time.time() + args.budget_seconds - 180
    lock = json.loads(args.lock.read_text())
    if lock['status'] != 'LOCKED_BEFORE_FINAL_MEDIA_READ' or lock['test_feature_reads_for_selection'] != 0:
        raise ValueError('Prospective fusion VAL lock required before reference inference')
    training = json.loads((args.spatial / 'training_complete.json').read_text())
    weights = {Path(name).name: digest for name, digest in training['checkpoints_sha256'].items()}
    if weights != lock['spatial_model_hashes']:
        raise ValueError('Fusion-locked spatial weights differ')
    paths = [args.spatial / 'training' / name for name in training['checkpoints_sha256']]
    if any(p.sha(path) != weights[path.name] for path in paths):
        raise ValueError('Frozen weight bytes differ')
    tests = subprocess.run([sys.executable, '-m', 'unittest', 'tests.test_cloud_gpu_launch', 'tests.test_spatial_scene_probe', 'tests.test_scene_visual_model', '-v'], capture_output=True, text=True)
    (args.out / 'unit_tests.log').write_text(tests.stdout + tests.stderr)
    if tests.returncode:
        raise RuntimeError('Inference bundle units failed')
    isolated = subprocess.run([sys.executable, '-I', '-c', "import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_spatial_reference_inference;import scripts.maintenance.infer_local_spatial_scene;assert 'torch' not in sys.modules;print('ISOLATED_REFERENCE_INFERENCE_IMPORT_PASS')", str(Path.cwd())], capture_output=True, text=True)
    (args.out / 'isolated_import.log').write_text(isolated.stdout + isolated.stderr)
    if isolated.returncode:
        raise RuntimeError('Isolated inference import failed')
    work = Path('/tmp/spatial_reference_inference_v117')
    work.mkdir()
    index = args.source / 'development/feature_index.json'
    development = json.loads(args.development.read_text())['records']
    positives = [i for i in development if i['role'] == 'validation' and i['status'] == 'accepted_point']
    normals = [i for i in development if i['role'] == 'validation' and i['status'] == 'accepted_author_normal_clip']
    smoke = positives[:3] + normals[:1]
    if len(smoke) != 4:
        raise ValueError('Four actual VAL source smoke clips required')
    manifest = work / 'smoke_manifest.json'
    p.new_json(manifest, dict(records=smoke))

    def infer(phase, manifest, features, feature_index, destination):
        destination.mkdir()
        commands = []
        for shard in range(2):
            command = [sys.executable, '-u', 'scripts/maintenance/infer_local_spatial_scene.py', '--input', str(args.input), '--device', 'cuda:0', '--phase', phase, '--deadline', str(deadline), '--shard', str(shard), '--shards', '2', '--checkpoints', *map(str, paths), '--manifest', str(manifest), '--features', str(features), '--feature-index', str(feature_index), '--out', str(destination / ('cuda' + str(shard)))]
            if phase == 'final':
                command += ['--lock', str(args.lock)]
            commands.append(command)
        run_cuda_workers(commands, destination)
        if list(destination.glob('*/budget_stop.json')):
            p.new_json(args.out / 'budget_stop.json', dict(status='RESOURCE_STOP_COMPLETED_SCORES_AND_LOCK_PRESERVED', phase=phase, no_partial_quality_report=True))
            return False
        return True

    smoke_out = args.out / 'actual_val_smoke'
    if not infer('validation', manifest, args.source / 'development/features', index, smoke_out):
        return
    expected_paths = {}
    for summary_path in (args.spatial / 'inference_validation').glob('*/summary.json'):
        for row in json.loads(summary_path.read_text())['records']:
            expected_paths[row['video_id']] = (summary_path.parent / row['relative_path'], row['sha256'])
    comparisons = []
    for summary_path in smoke_out.glob('*/summary.json'):
        for row in json.loads(summary_path.read_text())['records']:
            path = summary_path.parent / row['relative_path']
            previous, digest = expected_paths[row['video_id']]
            if p.sha(previous) != digest or p.sha(path) != row['sha256']:
                raise ValueError('VAL replay score archive changed')
            old = p.lines(previous)[1:]
            new = p.lines(path)[1:]
            if [(r['frame_index'], r['timestamp_s']) for r in old] != [(r['frame_index'], r['timestamp_s']) for r in new]:
                raise ValueError('VAL replay native observations differ')
            delta = max(abs(a['mean_probability'] - b['mean_probability']) for a, b in zip(old, new))
            if delta > 1e-5:
                raise ValueError('VAL replay probability tolerance exceeded; investigate, never widen')
            record = p.lines(args.source / 'development/features' / (row['video_id'] + '.jsonl.gz'))[0]
            for high in [.01, .03] + [round(i * .05, 2) for i in range(1, 20)] + [.97]:
                for cooldown in [0., 1.5, 3.]:
                    for decision in ['level', 'causal_peak']:
                        a = episodes_on_native_clock(record, [r['mean_probability'] for r in old], record['native_pts_s'], high, cooldown, decision)
                        b = episodes_on_native_clock(record, [r['mean_probability'] for r in new], record['native_pts_s'], high, cooldown, decision)
                        if a != b:
                            raise ValueError('VAL replay native gates/events differ; no tolerance widening')
            comparisons.append(dict(video_id=row['video_id'], observations=len(new), max_probability_delta=delta, native_gate_and_event_profiles_exact=132, pixel_binding_exact=row['pixel_binding_exact']))
    if len(comparisons) != 4:
        raise ValueError('Four complete real-MP4 replay checks required')
    p.new_json(args.out / 'actual_val_replay_preflight.json', dict(status='REAL4VAL_SAME_WEIGHTS_PIXEL_SCORE_NATIVE_GATE_EVENT_PASS', comparisons=comparisons, tolerance=1e-5, new_fits=0, held_reads=0, lock_sha256=p.sha(args.lock)))
    print('REFERENCE_INFERENCE_REAL_VAL_PREFLIGHT_PASS', flush=True)
    final = json.loads(args.final_manifest.read_text())
    archives = {}
    for path in (args.source / 'final_features').glob('final_shard*_summary.json'):
        for row in json.loads(path.read_text())['records']:
            archives[row['video_id']] = row['sha256']
    if set(archives) != {i['video_id'] for i in final['records']} or len(archives) != 333:
        raise ValueError('Complete frozen333 index required')
    final_index = work / 'final_index.json'
    p.new_json(final_index, archives)
    if not infer('final', args.final_manifest, args.source / 'final_features/features', final_index, args.out / 'inference_final'):
        return
    seen = set()
    for path in (args.out / 'inference_final').glob('*/summary.json'):
        summary = json.loads(path.read_text())
        if summary['status'] != 'LOCAL_SPATIAL_INFERENCE_SHARD_COMPLETE' or summary['checkpoints_sha256'] != weights:
            raise ValueError('Noncomplete or mismatched inference producer')
        for row in summary['records']:
            if row['video_id'] in seen or p.sha(path.parent / row['relative_path']) != row['sha256'] or not row['pixel_binding_exact']:
                raise ValueError('Duplicate/changed/unbound reference scores')
            seen.add(row['video_id'])
    if seen != set(archives):
        raise ValueError('Reference inference population incomplete')
    p.new_json(args.out / 'execution_complete.json', dict(status='ALL333_SAME3FROZEN_T4_HEADS_REFERENCE_SCORES_COMPLETE', videos=333, checkpoints_sha256=weights, lock_sha256=p.sha(args.lock), new_fits=0, new_labels=0, local_heavy_computation=False, quality_scoring='Deferred unchanged-protocol CPUfusion afterfixedVALlock; no partialqualityclaim'))
    print('ALL333_SPATIAL_REFERENCE_SCORES_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ['input', 'source', 'spatial', 'development', 'final-manifest', 'lock', 'out']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--budget-seconds', type=int, required=True)
    run(parser.parse_args())
