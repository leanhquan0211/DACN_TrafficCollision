"""Verify Kaggle point-retrieval runs, replay CPU inference, summarize controls."""
from __future__ import annotations
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha,log
from src.scene_point_probe import make_model,FEATURE_NAMES


def load_lines(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8') as handle:return [json.loads(line) for line in handle]


def main(download):
    import numpy as np
    import torch
    torch.set_num_threads(2)
    out=ROOT/'outputs/shared_evaluations/v064_scene_point_localization_probe'
    if (out/'verification.json').exists():raise FileExistsError('Already verified; no overwrite')
    candidates=list(download.rglob('summary.json'))
    if len(candidates)!=1:raise ValueError('Missing or ambiguous completed summary')
    parent=candidates[0].parent;summary=json.loads(candidates[0].read_text())
    if summary['status']!='KAGGLE_CONDITIONAL_POINT_PROBE_COMPLETE':raise ValueError('Incomplete result')
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/scene_point_v064';config=json.loads((stage/'bundle_attempt2/config.json').read_text())
    if summary['data_sha256']!=config['data_sha256'] or summary['config_sha256']!=sha(stage/'bundle_attempt2/config.json'):raise ValueError('Input hash mismatch')
    epochs=load_lines(parent/'epochs.jsonl');checkpoints=load_lines(parent/'checkpoints.jsonl.gz');predictions=load_lines(parent/'validation_predictions.jsonl.gz')
    expected={(mode,seed) for mode in config['modes'] for seed in config['seeds']}
    if {(r['mode'],r['seed']) for r in summary['runs']}!=expected or len(summary['runs'])!=9 or len(checkpoints)!=9:raise ValueError('Expected9 paired runs')
    for run in summary['runs']:
        lines=[r for r in epochs if (r['mode'],r['seed'])==(run['mode'],run['seed'])]
        if [r['epoch'] for r in lines]!=list(range(1,run['epochs']+1)) or run['epochs']<21:raise ValueError('Invalid actual epochs')
        if run['validation_videos']!=124:raise ValueError('Validation scope differs')
    records=load_lines(stage/'bundle_attempt2/scene_sequences.jsonl');val=[r for r in records if r['role']=='validation' and r['target_index'] is not None]
    # Local inference only; optimizer/backward/fitting are never imported or run.
    parity=[]
    for checkpoint in checkpoints:
        key=(checkpoint['mode'],checkpoint['seed']);model=make_model(key[0],len(FEATURE_NAMES));model.load_state_dict({k:torch.tensor(v) for k,v in checkpoint['model_state'].items()});model.eval()
        mean=np.asarray(checkpoint['scaler_mean']);scale=np.asarray(checkpoint['scaler_scale']);max_delta=0.;mismatches=[]
        remote={r['video_id']:r for r in predictions if (r['mode'],r['seed'])==key}
        if set(remote)!={r['video_id'] for r in val}:raise ValueError('Prediction identity differs')
        for start in range(0,len(val),32):
            batch=val[start:start+32];x=torch.zeros(len(batch),max(len(r['features']) for r in batch),len(FEATURE_NAMES))
            for j,r in enumerate(batch):x[j,:len(r['features'])]=torch.tensor(np.clip((np.asarray(r['features'])-mean)/scale,-10,10),dtype=torch.float32)
            with torch.inference_mode():scores=model(x).numpy()
            for j,r in enumerate(batch):
                local=scores[j,:len(r['features'])];other=np.array(remote[r['video_id']]['scores']);max_delta=max(max_delta,float(np.max(np.abs(local-other))))
                if int(local.argmax())!=int(other.argmax()):mismatches.append(r['video_id'])
        parity.append(dict(mode=key[0],seed=key[1],max_abs_score_delta=max_delta,argmax_mismatches=mismatches,passed=max_delta<=1e-5 and not mismatches))
    aggregated={}
    for mode in config['modes']:
        runs=[r for r in summary['runs'] if r['mode']==mode];hits=[r['strict_post_window_retrieval'] for r in runs]
        aggregated[mode]=dict(hits_by_seed=hits,total_per_seed=124,mean_hits=statistics.mean(hits),sample_sd_hits=statistics.stdev(hits),mean_hit_rate=statistics.mean(hits)/124,
            mean_val_point_ce=statistics.mean(r['val_point_ce'] for r in runs),mean_mae_s=statistics.mean(r['mean_absolute_error_s'] for r in runs))
    lookup={r['video_id']:r for r in json.loads((ROOT/'outputs/data_audits/v060_scene_point_supervision_contract/point_scope_records.json').read_text(encoding='utf-8'))['records']}
    groups=defaultdict(list)
    for r in val:groups[tuple(r['source'])].append(r['video_id'])
    per_clip={mode:{r['video_id']:statistics.mean([float(p['within_strict_post_window']) for p in predictions if p['mode']==mode and p['video_id']==r['video_id']]) for r in val} for mode in config['modes']}
    paired={}
    for comparator in ['scene_frame_mlp','causal_clock_gru']:
        differences={vid:per_clip['scene_causal_gru'][vid]-per_clip[comparator][vid] for vid in per_clip[comparator]};rng=random.Random(20261207);keys=list(groups);samples=[]
        for _ in range(2000):
            vids=[vid for key in rng.choices(keys,k=len(keys)) for vid in groups[key]];samples.append(statistics.mean(differences[v] for v in vids))
        paired[comparator]=dict(mean_hit_rate_difference=statistics.mean(differences.values()),source_groups=len(groups),bootstrap95_percentile=np.percentile(samples,[2.5,97.5]).tolist(),draws=2000,scope='Repeatedly used development validation; exploratory paired uncertainty, not pristine test claim')
    slices={}
    for present in [False,True]:
        vids=[r['video_id'] for r in val if lookup[r['video_id']].get('any_B2_candidate_at_anchor') is present]
        slices[str(present)]=dict(videos=len(vids),mean_hits_over_seeds={mode:sum(per_clip[mode][v] for v in vids) for mode in config['modes']})
    destination=out/'kaggle_outputs';destination.mkdir()
    for path in download.rglob('*'):
        if path.is_file() and path.name.endswith(('.json','.jsonl','.jsonl.gz','.log')):
            target=destination/path.relative_to(download);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    for baseline,modes in [('T0',['scene_frame_mlp']),('B3',['scene_causal_gru','causal_clock_gru'])]:
        # Paths were reserved before training; use the central storage resolver.
        from src.storage_paths import output_path
        target=output_path(ROOT,'baseline','v064_scene_point_localization_probe',baseline=baseline)
        with gzip.open(target/'checkpoints.jsonl.gz','xt',encoding='utf-8') as handle:
            for r in checkpoints:
                if r['mode'] in modes:handle.write(json.dumps(r)+'\n')
        write_new(target/'training_summary.json',dict(platform='Kaggle CPU',data_sha256=summary['data_sha256'],runs=[r for r in summary['runs'] if r['mode'] in modes],scope=summary['scope']))
    result=dict(status='KAGGLE_POINT_RETRIEVAL_PROBE_VERIFIED' if all(r['passed'] for r in parity) else 'KAGGLE_PROBE_COMPLETE_REPLAY_DIFFERENCES_RETAINED',
        actual_training_platform='Kaggle CPU',local_training=False,training_videos=709,validation_videos=124,normal_videos_not_fitted=20,
        actual_epoch_rows=len(epochs),models=9,aggregated=aggregated,fixed_baselines=summary['fixed_baselines'],paired=paired,candidate_at_anchor_slices=slices,
        cpu_checkpoint_replay=parity,input_data_sha256=summary['data_sha256'],scope=summary['scope'],limitations=summary['limitations'])
    write_new(out/'verification.json',result)
    log(ROOT,'v064 KaggleCPU đã hoàn tất9lượttrain cóđối chứng,709train/124val,20normal khôngfit, '+str(len(epochs))+'epoch thực. Mean sốclip retrieval trong[impact,impact+0.5s]/124: '+str({k:round(v['mean_hits'],3) for k,v in aggregated.items()})+'. Replaycheckpointlocal chỉinference: '+str(all(r['passed'] for r in parity))+'. Đây là offline annotated-point retrieval, KHÔNG phải StrictF1 hay onlineevent; khôngđọc test. Kếtquả/giới hạn: outputs/shared_evaluations/v064_scene_point_localization_probe/verification.json.')
    print(json.dumps({k:v for k,v in result.items() if k not in ['cpu_checkpoint_replay','scope','limitations']},indent=2),flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--download',type=Path,required=True);main(parser.parse_args().download)
