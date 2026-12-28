"""Validation-only E4b/c/d selection, then locked final replay on both requested cohorts."""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import itertools
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import reserve,write_new,sha,log
from src.e4_replay import score_rows,replay,score_video,metrics
from src.learned_verifier_inference import LearnedVerifierAdapter
from scripts.build_e4_temporal_release import cache_index,read_cache
from scripts.kaggle_b0_b1_parity_worker import compute_b0_b1_episodes
from scripts.aggregate_v033_final_results import eval_video_level

from src.e4_active_scope import PLAN,VALIDATION,FINAL,CONTROL_VERSION,E4A_VERSION,CONTEXT_CACHE
MODES=['t0_last','t0_agg','b3_gru','b3_gru_time_aware']


def adapters(include_e4=True):
    result={}
    for family,version in [('E3','v003_hardneg_nearmiss')]+([('E3Control',CONTROL_VERSION),('E4a',E4A_VERSION)] if include_e4 else []):
        for mode in MODES:
            folder=ROOT/'outputs/baselines'/('04_t0_mlp' if mode.startswith('t0') else '05_b3_gru')/version
            result[family+'_'+mode]=LearnedVerifierAdapter(mode,folder/(mode+'_best.pt'),folder/(mode+'_scaler.json'))
    return result


def score_manifest(ads):
    return {tag:dict(mode=ad.mode,scaler=ad.scaler_meta,
        weights={k:list(v.shape) for k,v in ad.model.state_dict().items()}) for tag,ad in ads.items()}


def score_cached(item,index,ads,folder):
    vid=item['video_id'];dest=folder/(vid+'.jsonl.gz');receipt=folder/(vid+'_score_summary.json')
    if not index[vid].is_relative_to(CONTEXT_CACHE/'batches'):raise ValueError('Locked runtime context cache is not ready for '+vid)
    if receipt.exists():
        info=json.loads(receipt.read_text(encoding='utf-8'))
        if sha(index[vid])!=info['input_sha256'] or sha(dest)!=info['scores_sha256']:raise ValueError('Changed score cache')
        return read_cache(dest)
    rows=read_cache(index[vid]);scores=score_rows(vid,rows,ads)
    folder.mkdir(parents=True,exist_ok=True)
    with gzip.open(dest,'xt',encoding='utf-8') as f:
        for row in scores:f.write(json.dumps(row,separators=(',',':'))+'\n')
    write_new(receipt,dict(video_id=vid,frames=len(rows),input_sha256=sha(index[vid]),scores_sha256=sha(dest)))
    return scores


def specifications(family,candidate=None,decision=None):
    common=dict(candidate=candidate,decision=decision)
    specs={mode:dict(tag=family+'_'+mode,high=.5,**common) for mode in MODES}
    specs['Primary_F0']=dict(tag=family+'_b3_gru',fusion='F0',high=.60,**common)
    specs['Secondary_F3']=dict(tag=family+'_t0_last',fusion='F3',high=.70,**common)
    return specs


def validation_items():
    items=json.loads((PLAN/'validation.json').read_text(encoding='utf-8'))['videos']
    gold=json.loads((ROOT/'outputs/data_audits/v026_hardneg_release/temporal_data.json').read_text(encoding='utf-8'))['records']
    by_id={}
    for r in gold:
        if r['label']==1 and r.get('label_provenance') in ['human_verified_gold','ground_truth','manually_verified']:
            onset=int(r['label_frame_interval'][0]);by_id[r['video_id']]=min(by_id.get(r['video_id'],onset),onset)
    for item in items:
        if item['video_id'] in by_id:item['gt_events']=[dict(corrected_impact_frame=by_id[item['video_id']])]
    return items


def grid_metrics(items,index,ads,configs,folder):
    scored={name:[] for name in configs}
    for i,item in enumerate(items,1):
        rows=score_cached(item,index,ads,folder)
        for name,spec in configs.items():scored[name].append(score_video(item,rows,replay(rows,**spec)))
        if i%10==0:print(f'VALIDATION {i}/{len(items)} configs={len(configs)}',flush=True)
    return {name:metrics(values) for name,values in scored.items()}


def rank(metric):
    return (metric['f1'] if metric['f1'] is not None else -1,
        -(metric['false_alerts_per_hour'] or 0),metric['recall'] if metric['recall'] is not None else -1)


def select():
    import torch
    torch.set_num_threads(1)
    if (VALIDATION/'selection_lock.json').exists():print('ALREADY_SELECTED');return
    out=reserve(ROOT,'shared_evaluation',VALIDATION.name,source='E4 factor selection exclusively on v046 camera-safe validation; test feature caches forbidden until selection lock') if not VALIDATION.exists() else VALIDATION
    items=validation_items();index=cache_index();ads=adapters()
    checkpoints={};scalers={}
    for family,version in [('E3','v003_hardneg_nearmiss'),('E3Control',CONTROL_VERSION),('E4a',E4A_VERSION)]:
        for mode in MODES:
            p=ROOT/'outputs/baselines'/('04_t0_mlp' if mode.startswith('t0') else '05_b3_gru')/version/(mode+'_best.pt')
            checkpoints[family+'_'+mode]=sha(p)
            scalers[family+'_'+mode]=sha(p.with_name(mode+'_scaler.json'))
    cp=[]
    for persist,age,distance,approach in itertools.product([1,2,3,5],[2,4],[.08,.12],[0.,.02]):
        cp.append(dict(enabled=True,min_pair_frames=persist,min_track_age=age,max_distance=distance,min_iou=.01,min_approach_s=approach))
    cp.insert(0,dict(enabled=False))
    dp=[dict(confirm_frames=c,dedup_window_s=w,max_center_dist_norm=.22,scene_cooldown_s=s)
        for c,w,s in itertools.product([2,3],[1.5,3.,5.],[0.,.75,1.5])]
    protocol=dict(candidate_grid=cp,event_grid=dp,checkpoint_sha256=checkpoints,scaler_sha256=scalers,validation_manifest_sha256=sha(PLAN/'validation.json'),
        matching='closed [impact, impact+0.50s], early/late unknown, duplicates count FP, negative-only FP/hour',
        selection='max strict F1, then min FP/hour, then Recall; deterministic grid order breaks exact ties',
        history_policy='retain frozen B2 causal feature history, filter current scoring routes; cached logits are a stateless replay optimization',
        test_feature_reads_for_selection=0,effective_context_coco_ids=[1,2,3,5,7],parity_correction='Restore locked v033 runtime class scope; same model weights/GT/predeclared grids. Original 4-class training-feature recipe retained.',ua_validation_fp_per_hour=None,ua_validation_limitation='All UA development excluded because camera independence against protected scenes cannot be certified; select with TAD negatives only.',recipe='E3 architectures/scalers; E4a weights only change training data')
    if not(out/'validation_protocol.json').exists():write_new(out/'validation_protocol.json',protocol)
    else:
        if json.loads((out/'validation_protocol.json').read_text(encoding='utf-8'))!=protocol:raise ValueError('Changed validation protocol')
    base={f'{family}/{name}':spec for family in ['E3','E3Control','E4a'] for name,spec in specifications(family).items()}
    candidate_configs={f'candidate_{i:02d}':dict(tag='E4a_b3_gru',fusion='F0',high=.6,candidate=p) for i,p in enumerate(cp)}
    event_configs={f'event_{i:02d}':dict(tag='E4a_b3_gru',fusion='F0',high=.6,decision=p) for i,p in enumerate(dp)}
    first=grid_metrics(items,index,ads,{**base,**candidate_configs,**event_configs},out/'validation_scores')
    best_c=max(candidate_configs,key=lambda name:rank(first[name]));best_d=max(event_configs,key=lambda name:rank(first[name]))
    c=candidate_configs[best_c]['candidate'];d=event_configs[best_d]['decision']
    factors={}
    for stage,cs,ds in [('E4b',c,None),('E4c',None,d),('E4d',c,d)]:
        factors.update({stage+'/'+name:spec for name,spec in specifications('E4a',cs,ds).items()})
    calibrated={}
    for threshold in [.4,.5,.6,.7,.8,.9]:
        calibrated[f'F0_{threshold:.2f}']=dict(tag='E4a_b3_gru',fusion='F0',high=threshold,candidate=c,decision=d)
        calibrated[f'F3_{threshold:.2f}']=dict(tag='E4a_t0_last',fusion='F3',high=threshold,candidate=c,decision=d)
    second=grid_metrics(items,index,ads,{**factors,**calibrated},out/'validation_scores')
    primary=max((k for k in calibrated if k.startswith('F0')),key=lambda k:rank(second[k]))
    secondary=max((k for k in calibrated if k.startswith('F3')),key=lambda k:rank(second[k]))
    lock=dict(status='LOCKED_BEFORE_FINAL_TEST_REPLAY',candidate=c,event=d,primary=calibrated[primary],secondary=calibrated[secondary],
        primary_validation_metrics=second[primary],secondary_validation_metrics=second[secondary],
        selected_candidate_grid_key=best_c,selected_event_grid_key=best_d,
        validation_protocol_sha256=sha(out/'validation_protocol.json'),checkpoint_sha256=checkpoints,scaler_sha256=scalers,test_feature_reads_for_selection=0,
        note='E4d fixed-threshold combination and final calibrated Fusion are reported as separate rows, so threshold changes receive no false factor attribution.')
    write_new(out/'validation_metrics.json',{**first,**second});write_new(out/'selection_lock.json',lock)
    log(ROOT,'Đã chạy/khóa E4b candidate và E4c event riêng, E4d kết hợp trên camera-safe validation; primary '+primary+', secondary '+secondary+'. Không đọc feature test để chọn. UA validation FP/giờ=NA (0 UA dev); số liệu tại '+VALIDATION.relative_to(ROOT).as_posix()+'/validation_metrics.json.')


def baseline_predictions(rows,kind):
    frame_rows=[dict(frame_index=r['frame_index'],timestamp_s=r['timestamp_s'],
        b0_max_conf=r['B0']['max_confidence'],b0_active=r['B0']['active'],
        b1_kofn_on=r['B1']['kofn_on'],b1_ema=r['B1']['ema_score']) for r in rows]
    episodes=compute_b0_b1_episodes(frame_rows,quiet_frames=30)[kind+'_scene_quiet30']
    return dict(events=episodes,active_flags=[bool(r['B0']['active']) if kind=='B0' else bool(r['B1']['kofn_on']) for r in rows])


def final():
    import torch
    import os,time,psutil
    torch.set_num_threads(1)
    lock=json.loads((VALIDATION/'selection_lock.json').read_text(encoding='utf-8'))
    if lock['status']!='LOCKED_BEFORE_FINAL_TEST_REPLAY':raise ValueError('No validation lock')
    protocol=json.loads((VALIDATION/'validation_protocol.json').read_text(encoding='utf-8'))
    if sha(VALIDATION/'validation_protocol.json')!=lock['validation_protocol_sha256'] or protocol['effective_context_coco_ids']!=[1,2,3,5,7]:raise ValueError('Locked historical runtime context/protocol changed')
    if (FINAL/'temporal_final_metrics.json').exists():print('TEMPORAL_FINAL_ALREADY_SCORED');return
    precompute_lock=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/cohort_c_precompute.lock'
    while precompute_lock.exists():
        info=json.loads(precompute_lock.read_text(encoding='utf-8'))
        try:
            proc=psutil.Process(info['pid'])
            live=proc.is_running() and abs(proc.create_time()-info['created'])<1
        except psutil.NoSuchProcess:live=False
        if not live:break
        print('WAITING_EXISTING_LOCKED_C_SCORE_CACHE',flush=True);time.sleep(10)
    out=reserve(ROOT,'shared_evaluation',FINAL.name,source='Locked selectors '+VALIDATION.relative_to(ROOT).as_posix()+'; restored historical runtime context, v033/new holdout with frozen B0 exposure disclosed') if not FINAL.exists() else FINAL
    snapshot=out/'validation_lock_snapshot.json'
    if snapshot.exists():
        if json.loads(snapshot.read_text(encoding='utf-8'))!=lock:raise ValueError('Final validation lock changed')
    else:write_new(snapshot,lock)
    for tag,digest in lock['checkpoint_sha256'].items():
        family,mode=tag.split('_',1);version={'E3':'v003_hardneg_nearmiss','E3Control':CONTROL_VERSION,'E4a':E4A_VERSION}[family]
        p=ROOT/'outputs/baselines'/('04_t0_mlp' if mode.startswith('t0') else '05_b3_gru')/version/(mode+'_best.pt')
        if sha(p)!=digest:raise ValueError('Checkpoint changed after validation lock')
        if sha(p.with_name(mode+'_scaler.json'))!=lock['scaler_sha256'][tag]:raise ValueError('Scaler changed after validation lock')
    ads=adapters();index=cache_index()
    cc=json.loads((ROOT/'outputs/final_evaluation/v033_locked_final_results/locked_manifests/cohort_c_independent_car_to_car.json').read_text(encoding='utf-8'))
    unique=json.loads((ROOT/'outputs/final_evaluation/v033_locked_final_results/locked_manifests/unique_eval_videos_manifest.json').read_text(encoding='utf-8'))['videos']
    cids={x['video_id'] for x in cc['positives_video_level']+cc['negatives']}
    cvideo=[x for x in unique if x['video_id'] in cids]
    citems=[x for x in unique if x['video_id'] in cids and (x['scope_class']!='car_to_car_collision' or x.get('strict_event_eligible'))]
    test=json.loads((PLAN/'new_test.json').read_text(encoding='utf-8'))['videos']
    clean=[x for x in test if x['strict_temporal_independent_eligible']]
    cohorts=dict(v033_cohort_c_strict=citems,e4_new_test_full=test,e4_new_test_temporal_clean=clean)
    specs={}
    for stage,family,c,d in [('E3','E3',None,None),('E3_repaired_control','E3Control',None,None),('E4a','E4a',None,None),('E4b','E4a',lock['candidate'],None),
            ('E4c','E4a',None,lock['event']),('E4d','E4a',lock['candidate'],lock['event'])]:
        specs.update({stage+'/'+name:value for name,value in specifications(family,c,d).items()})
    specs['Final_Primary']=lock['primary'];specs['Final_Secondary']=lock['secondary']
    specs['B2_motion_rules']=dict(tag='B2_rule',high=.5)
    scored={name:{spec:[] for spec in [*specs,'B0_uncapped','B1_uncapped']} for name in cohorts}
    memberships={vid:{name for name,items in cohorts.items() if any(x['video_id']==vid for x in items)} for vid in {x['video_id'] for items in cohorts.values() for x in items}}
    allitems={x['video_id']:x for items in [*cohorts.values(),cvideo] for x in items};summary=[];video_predictions={}
    for i,item in enumerate(allitems.values(),1):
        rows=score_cached(item,index,ads,out/'final_scores')
        row=dict(video_id=item['video_id'],metrics={})
        video_predictions[item['video_id']]=dict(configs={})
        membership=memberships.get(item['video_id'],set())
        for name,spec in specs.items():
            pred=replay(rows,**spec)
            video_predictions[item['video_id']]['configs'][name]=dict(events=pred['events'])
            if not membership:continue
            value=score_video(item,rows,pred)
            for cohort in membership:scored[cohort][name].append(value)
            row['metrics'][name]=dict(tp=len(value['methods']['m']['matches']),fn=len(value['methods']['m']['missed']),
                fp=sum(a['classification'] in ['fp','duplicate'] for a in value['methods']['m']['alerts']),
                censored=len(value['methods']['m']['censored']),events=len(pred['events']),scene_suppressed=pred['scene_suppressed'])
        for baseline in ['B0','B1']:
            pred=baseline_predictions(rows,baseline)
            video_predictions[item['video_id']]['configs'][baseline+'_uncapped']=dict(events=pred['events'])
            if membership:
                value=score_video(item,rows,pred)
                for cohort in membership:scored[cohort][baseline+'_uncapped'].append(value)
        summary.append(row)
        if i%10==0:print(f'LOCKED_FINAL {i}/{len(allitems)}',flush=True)
    results={cohort:{name:metrics(values) for name,values in models.items()} for cohort,models in scored.items()}
    per_video_text=''.join(json.dumps(row)+'\n' for row in summary)
    per_video=out/'per_video_predictions.jsonl'
    if per_video.exists():
        if per_video.read_text(encoding='utf-8')!=per_video_text:raise ValueError('Final predictions changed on resume')
    else:
        with per_video.open('x',encoding='utf-8') as f:f.write(per_video_text)
    write_new(out/'temporal_final_metrics.json',dict(status='TEMPORAL_FACTORS_EVALUATED_B0_RETRAIN_SEPARATE_PENDING',
        cohorts=results,cohort_sizes={name:len(items) for name,items in cohorts.items()},validation_lock_sha256=sha(VALIDATION/'selection_lock.json'),
        cohort_c_video_level_107={name:eval_video_level(cvideo,video_predictions,name) for name in [*specs,'B0_uncapped','B1_uncapped']},
        limitations=['217 ACCIDENT are unseen by E4 temporal training but historically present in frozen B0 data roles.',
            'Full requested test includes six E3-exposed TAD; temporal-clean primary excludes them.',
            'One Cohort C source overlaps frozen E3 history; v033 original artifacts remain unchanged.',
            'All UA development data excluded by v045/v046 camera governance. Frozen E3 also has inherited UA camera overlap with C; new source-repaired control/E4a have no UA training or validation. UA validation FP/hour is unavailable, not zero.',
            'UA-DETRAC test sequences 39371/40701 may share camera sites with protected Cohort C sequences. They remain outside training/validation; new sequences do not prove entirely new cameras relative to both evaluation cohorts. Other online-source camera identities remain provisional.',
            'New UA-DETRAC labels are sampled visible-roadway screening, not exhaustive hidden-contact certification.']))
    lines=['Temporal E4 final đã chạy; B0 retrain tách biệt còn chờ. Bảng Primary F0 ở ngưỡng cố định 0,60 (E4d calibrated ghi riêng):',
        '\n| Cohort | Stage | TP | FP | FN | Precision | Recall | F1 | FP/giờ |','| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for cohort in results:
        for stage in ['E3','E3_repaired_control','E4a','E4b','E4c','E4d']:
            x=results[cohort][stage+'/Primary_F0']
            def fmt(v):return 'NA' if v is None else f'{v:.4f}'
            lines.append(f'| {cohort} | {stage} | {x["tp"]} | {x["fp"]} | {x["fn"]} | {fmt(x["precision"])} | {fmt(x["recall"])} | {fmt(x["f1"])} | {fmt(x["false_alerts_per_hour"])} |')
    log(ROOT,'\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['select','final']);a=p.parse_args()
    select() if a.action=='select' else final()
