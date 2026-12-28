"""Read-only historical/core-source/cache drift audit; never changes locked results."""
from pathlib import Path
import csv,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_active_scope import FINAL
from src.e4_artifacts import sha,write_new,log
from src.e4_replay import score_rows,replay
from scripts.evaluate_e4_factors import adapters
from scripts.build_e4_temporal_release import cache_index,read_cache

def main():
    import torch
    torch.set_num_threads(1)
    base=ROOT/'outputs/final_evaluation/v033_locked_final_results';snapshot=base/'kaggle_outputs/b3/repo'
    modules=['src/learned_verifier_inference.py','src/motion_features.py','src/pair_event_decision.py',
        'src/time_aware_windows.py','src/temporal_verifiers.py','src/fusion_verifier.py','configs/b2_motion_v2.json']
    core={name:dict(original_sha256=sha(snapshot/name),current_sha256=sha(ROOT/name),identical=sha(snapshot/name)==sha(ROOT/name)) for name in modules}
    cohort=json.loads((base/'locked_manifests/cohort_c_independent_car_to_car.json').read_text(encoding='utf-8'))
    ids={x['video_id'] for x in cohort['positives_video_level']+cohort['negatives']};normal={x['video_id'] for x in cohort['negatives']}
    old_caches={}
    for path in (base/'kaggle_outputs').rglob('*.jsonl'):
        if path.stem in ids:old_caches.setdefault(path.stem,path)
    with (base/'per_video_predictions_summary.csv').open(encoding='utf-8-sig') as f:old={r['video_id']:r for r in csv.DictReader(f)}
    current={r['video_id']:r for r in map(json.loads,(FINAL/'per_video_predictions.jsonl').read_text(encoding='utf-8').splitlines())}
    changes=[]
    for vid in sorted(normal):
        a=int(old[vid]['Primary_F0_AND_B3_GRU_thr0.60_events']);b=current[vid]['metrics']['E3/Primary_F0']['fp']
        if a!=b:changes.append(dict(video_id=vid,original=a,replay=b,delta=b-a))
    vid='MVI_40162';prior=read_cache(old_caches[vid]);now=read_cache(cache_index()[vid])
    if len(prior)!=len(now):raise ValueError('Diagnostic source frame count differs')
    def pairs(row):return {tuple(x['track_ids']) for x in row['b2_details']['candidates']}
    shared=dict(video_id=vid,frames=len(now),old_cache_path=old_caches[vid].relative_to(ROOT).as_posix(),old_cache_sha256=sha(old_caches[vid]),
        current_cache_sha256=sha(cache_index()[vid]),
        identical_B1_active_frames=sum(a['B1']['kofn_on']==b['B1']['kofn_on'] for a,b in zip(prior,now)),
        identical_candidate_pair_set_frames=sum(pairs(a)==pairs(b) for a,b in zip(prior,now)),
        identical_b2_details_frames=sum(a['b2_details']=={k:v for k,v in b['b2_details'].items() if not k.startswith('pair_rejection')} for a,b in zip(prior,now)))
    scores=score_rows(vid,prior,adapters(False))
    prediction=replay(scores,'E3_b3_gru',fusion='F0',high=.6)
    shared.update(original_recorded_events=int(old[vid]['Primary_F0_AND_B3_GRU_thr0.60_events']),
        current_algorithm_on_original_cache_events=len(prediction['events']),current_algorithm_on_new_cache_events=current[vid]['metrics']['E3/Primary_F0']['events'])
    result=dict(status='READ_ONLY_UPSTREAM_CACHE_DRIFT_DIAGNOSTIC',core_source_checks=core,
        available_original_C_caches=len(old_caches),total_C_videos=len(ids),negative_video_deltas=changes,net_FP_delta=sum(x['delta'] for x in changes),
        sampled_replay=shared,
        interpretation='Core inference/tracking/decision source and B2 config match the historical snapshot. Raw B2 cache values already differ upstream. This sample checks whether current replay reproduces original events when given the original cache. It does not isolate every environment/decoder/kernel contributor across all videos. Historical and current result files remain unchanged; no model/threshold selection is performed.')
    write_new(FINAL/'e3_chain_replay_drift_audit.json',result)
    log(ROOT,'Read-only E3 drift audit: '+str(len(changes))+' normal video có chênh event, net FP delta '+str(result['net_FP_delta'])+'; core source/config '+str(sum(v['identical'] for v in core.values()))+'/'+str(len(core))+' SHA khớp snapshot. Sample '+vid+': '+json.dumps(shared)+'. Không sửa lịch sử/model/threshold; report giữ reference v033 và common-cache replay riêng.')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
