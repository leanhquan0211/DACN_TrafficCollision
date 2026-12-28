"""Overlap CPU locked-model scoring of C with independent GPU extraction of new test."""
from pathlib import Path
import json
import sys
import argparse
import os
import time
import psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_active_scope import FINAL,VALIDATION,CONTROL_VERSION,E4A_VERSION,PLAN,EXTRACT,CONTEXT_CACHE
from src.e4_artifacts import reserve,write_new,sha,log
from scripts.evaluate_e4_factors import adapters,score_cached
from scripts.build_e4_temporal_release import cache_index

def verified_shared_ready(index,video_id,new_test=False):
    path=index.get(video_id)
    return path is not None and path.is_relative_to(CONTEXT_CACHE/'batches') and path.parent.name.startswith('e4_new_test_' if new_test else 'e4_cohort_c_')

def main(new_test=False):
    import torch
    torch.set_num_threads(1)
    lock=json.loads((VALIDATION/'selection_lock.json').read_text(encoding='utf-8'))
    assert lock['status']=='LOCKED_BEFORE_FINAL_TEST_REPLAY' and lock['test_feature_reads_for_selection']==0
    for tag,digest in lock['checkpoint_sha256'].items():
        family,mode=tag.split('_',1)
        version={'E3':'v003_hardneg_nearmiss','E3Control':CONTROL_VERSION,'E4a':E4A_VERSION}[family]
        folder=ROOT/'outputs/baselines'/('04_t0_mlp' if mode.startswith('t0') else '05_b3_gru')/version
        if sha(folder/(mode+'_best.pt'))!=digest or sha(folder/(mode+'_scaler.json'))!=lock['scaler_sha256'][tag]:raise ValueError('Locked model/scaler changed')
    if not FINAL.exists():reserve(ROOT,'shared_evaluation',FINAL.name,source='Locked selectors '+VALIDATION.relative_to(ROOT).as_posix()+'; historical runtime context restored, immutable C/new test scoring')
    snapshot=FINAL/'validation_lock_snapshot.json'
    if not snapshot.exists():write_new(snapshot,lock)
    elif json.loads(snapshot.read_text(encoding='utf-8'))!=lock:raise ValueError('Selection snapshot changed')
    if new_test:items=json.loads((PLAN/'new_test.json').read_text(encoding='utf-8'))['videos']
    else:
        base=ROOT/'outputs/final_evaluation/v033_locked_final_results/locked_manifests'
        cohort=json.loads((base/'cohort_c_independent_car_to_car.json').read_text(encoding='utf-8'))
        ids={x['video_id'] for x in cohort['positives_video_level']+cohort['negatives']}
        items=[x for x in json.loads((base/'unique_eval_videos_manifest.json').read_text(encoding='utf-8'))['videos'] if x['video_id'] in ids]
    index=cache_index()
    if not new_test and (len(items)!=107 or any(x['video_id'] not in index for x in items)):raise ValueError('C caches incomplete')
    models=adapters()
    for n,item in enumerate(items,1):
        while not verified_shared_ready(index,item['video_id'],new_test):
            state=json.loads((Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/pipeline_status.json').read_text(encoding='utf-8'))
            if state['phase']=='BLOCKED':raise RuntimeError('Extraction pipeline blocked; retain completed score caches')
            time.sleep(10);index=cache_index()
        score_cached(item,index,models,FINAL/'final_scores')
        if n%5==0:print(f'LOCKED_{"NEW_TEST" if new_test else "C"}_SCORE_CACHE {n}/{len(items)}',flush=True)
    write_new(FINAL/('new_test_score_cache_ready.json' if new_test else 'cohort_c_score_cache_ready.json'),dict(status='LOCKED_SCORE_CACHE_READY_NOT_FINAL_METRICS',videos=len(items),
        validation_lock_sha256=sha(VALIDATION/'selection_lock.json'),test_tuning_performed=False))
    log(ROOT,'Đã tính trước CPU logits khóa '+str(len(items))+(' new test' if new_test else ' Cohort C')+' song song GPU cache; chỉ tối ưu thời gian chạy, không đổi model/scaler/config/threshold. Final tái dùng score cache SHA, chưa coi là metric Final/B0 hoàn tất.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--new-test',action='store_true');args=parser.parse_args()
    runtime=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/cohort_c_precompute.lock'
    if runtime.exists():
        old=json.loads(runtime.read_text(encoding='utf-8'))
        try:
            proc=psutil.Process(old['pid']);live=proc.is_running() and abs(proc.create_time()-old['created'])<1
        except psutil.NoSuchProcess:live=False
        if live:raise RuntimeError('A locked score precompute is already active')
    runtime.write_text(json.dumps(dict(pid=os.getpid(),created=psutil.Process().create_time())),encoding='utf-8')
    try:main(args.new_test)
    finally:
        if runtime.exists() and json.loads(runtime.read_text())['pid']==os.getpid():runtime.unlink()
