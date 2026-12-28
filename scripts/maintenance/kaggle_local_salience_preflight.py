"""Kaggle-only units/import/four real training-cache salience integration smoke."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import torch
    import scripts.maintenance.kaggle_multimodal_pipeline as p
    from src.window_study_inference import predict_device
    from src.causal_local_salience import local_salience
    from src.scene_visual_model import episodes_on_native_clock
    torch.set_num_threads(2);out=args.out
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    modules=['tests.test_causal_local_salience','tests.test_window_event_loss','tests.test_multimodal_final_continuation','tests.test_multimodal_temporal_heads','tests.test_scene_visual_model','tests.test_window_study_inference','tests.test_generic_study_guard']
    tests=subprocess.run([sys.executable,'-m','unittest',*modules,'-v'],capture_output=True,text=True);(out/'unit_tests.log').write_text(tests.stdout+tests.stderr)
    if tests.returncode:raise RuntimeError('Salience unit tests failed before real cache smoke')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_local_salience_preflight;assert 'torch' not in sys.modules;print('ISOLATED_SALIENCE_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True);(out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise RuntimeError('Isolated salience import failed')
    source=args.input/'notebooks/laqun0211/dacn-e4-output-republish-v087/results/full'
    if not source.exists():source=args.input/'dacn-e4-output-republish-v087/results/full'
    training={r['video_id'] for r in json.loads(args.development.read_text())['records'] if r['role']=='training'};pilot=json.loads(args.pilot.read_text())['records'];records={}
    for item in pilot:
        path=source/'preflight'/(item['video_id']+'.jsonl.gz');r=p.lines(path)[0]
        if r['video_id'] not in training or r['role']!='training' or r['media_sha256']!=item['declared_media_sha256']:raise ValueError('Smoke source must remain corrected project training only')
        records[r['video_id']]=r
    checkpoint=next(c for c in p.get_checkpoints(source/'training') if c['mode']=='generic_gru' and c['seed']==42);predictions=predict_device(records,[checkpoint],'cpu')[('generic_gru',42)];rows=[]
    for vid,r in records.items():
        z=predictions[vid]['logits'];times=r['timestamps_s']
        for window in [1.,2.,4.,8.]:
            for mature in [0,18]:
                scores=local_salience(z,times,window,mature);k=max(1,len(z)//2);prefix=local_salience(z[:k],times[:k],window,mature)
                if prefix!=scores[:k]:raise ValueError('Real cached-video salience used future context')
                events=episodes_on_native_clock(r,scores,r['native_pts_s'],.3,1.5,'causal_peak')
                rows.append(dict(video_id=vid,window_s=window,mature_observations=mature,observations=len(z),score_min=min(scores),score_max=max(scores),prefix_exact=True,emitted_events=len(events['events'])))
    p.new_json(out/'preflight_complete.json',dict(status='SALIENCE_UNITS_IMPORT_4_REAL_TRAIN_CACHE_SMOKE_PASS',videos=len(records),comparisons=rows,new_experiment_fits=0,new_labels=0,protected_feature_reads=0,platform='Kaggle CPU',model_scope='Original frozen generic seed42 used for engineering smoke only, not a clean final candidate. New study will use corrected newv096 models only after all18complete andVALlock.',score_semantics='Conditional relative temporal salience over finite past/current window, no null term/calibrated accident probability claim, no hard event cap.'))
    print('SALIENCE_PREFLIGHT_COMPLETE',len(records),len(rows),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path('/kaggle/input'));parser.add_argument('--out',type=Path,required=True);parser.add_argument('--development',type=Path,required=True);parser.add_argument('--pilot',type=Path,required=True);run(parser.parse_args())
