"""Merge safe E3 curated labels with E4 caches using locked v039 source roles."""
from __future__ import annotations
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import reserve,write_new,sha,log
from src.e4_governance import source_key
from src.pair_temporal_dataset import extract_pair_windows,aggregate_window_features,_select_hard_negatives_for_video,T0_AGG_FEATURE_NAMES
from src.pseudo_label_pairs import pseudo_label_event
from src.same_source_negatives import mine_same_source_negatives
from src.temporal_diagnostics import rebalance_windows_by_event,run_shortcut_diagnostic
from src.temporal_training import validate_records
from src.temporal_verifiers import FEATURE_NAMES

from src.e4_active_scope import PLAN,EXTRACT,TEMPORAL_VERSION,CONTEXT_CACHE
RELEASE=TEMPORAL_VERSION


def cache_index():
    index={k:ROOT/v for k,v in json.loads((PLAN/'cache_sources.json').read_text()).items()}
    # New finalized shared caches take precedence; never use staging/partial output.
    for folder in sorted((EXTRACT/'batches').glob('*')):
        if folder.name=='pilot' or not(folder/'verified_summary.json').is_file():continue
        for p in folder.rglob('*.jsonl.gz'):index[p.name[:-9]]=p
    for folder in sorted((CONTEXT_CACHE/'batches').glob('*')):
        if not(folder/'verified_summary.json').is_file():continue
        for p in folder.glob('*.jsonl.gz'):index[p.name[:-9]]=p
    return index


def read_cache(path):
    if path.name.endswith('.gz'):
        with gzip.open(path,'rt',encoding='utf-8') as f:return [json.loads(line) for line in f]
    with path.open(encoding='utf-8') as f:return [json.loads(line) for line in f if line.strip()]


def make_record(item,win,label,provenance,source,scenario):
    key=source_key(item);group=':'.join(key)
    return dict(split='train' if item['role']=='training' else 'val',label=label,label_status='verified',
        e4_reused_curated_record=False,
        label_provenance=provenance,label_source=source,group_id=group,video_id=item['video_id'],
        camera_id=item.get('camera_group') or group,source_event_id=item['video_id'] if label else None,
        source_dataset=item['dataset'],track_ids=win['track_ids'],scenario=scenario,frame=win['frame'],
        label_frame_interval=[win['frame'],win['frame']],
        window_frame_indices=win['window_frame_indices'],window_pts_s=win.get('window_pts_s'),
        observation_mask=win['observation_mask'],features=win['features'],
        t0_aggregate_features=aggregate_window_features(win['features'],win['observation_mask'],win.get('window_pts_s')),
        time_aware_features=win.get('time_aware_features'),time_aware_mask=win.get('time_aware_mask'),
        physical_duration_s=win.get('physical_duration_s'))


def build():
    # Training can start after train+validation extraction, without opening test feature caches.
    items=[x for role in ['training','validation'] for x in json.loads((PLAN/f'{role}.json').read_text())['videos']]
    index=cache_index();missing=[x['video_id'] for x in items if x['video_id'] not in index]
    if missing:raise RuntimeError(f'Train/val caches incomplete ({len(missing)}): {missing[:5]}')
    allowed={x['video_id']:x for x in items};testkeys={source_key(x) for x in json.loads((PLAN/'new_test.json').read_text())['videos']}
    protected={source_key(x) for x in json.loads((ROOT/'outputs/final_evaluation/v033_locked_final_results/locked_manifests/unique_eval_videos_manifest.json').read_text())['videos']}
    if any(source_key(x) in testkeys|protected for x in items):raise ValueError('Protected source in release')
    test_items=json.loads((PLAN/'new_test.json').read_text(encoding='utf-8'))['videos']
    source_roles={};camera_roles={}
    for item in [*items,*test_items]:
        key=source_key(item);role=item['role']
        if key in source_roles and source_roles[key]!=role:raise ValueError('Source crosses E4 roles')
        source_roles[key]=role
        if item['dataset']=='UA-DETRAC':
            camera=item.get('camera_group') or 'legacy_200xx_corridor_conservative_group'
            if camera in camera_roles and camera_roles[camera]!=role:raise ValueError('UA-DETRAC camera crosses E4 roles')
            camera_roles[camera]=role
    old=json.loads((ROOT/'outputs/data_audits/v026_hardneg_release/temporal_data.json').read_text())['records']
    records=[];old_ids=set();quality=[];provenance=[]
    for original in old:
        if original['video_id'] not in allowed:continue
        item=allowed[original['video_id']];r=dict(original);group=':'.join(source_key(item))
        r.update(split='train' if item['role']=='training' else 'val',group_id=group,camera_id=item.get('camera_group') or group,e4_reused_curated_record=True)
        records.append(r);old_ids.add(item['video_id'])
    for i,original in enumerate(items,1):
        item=dict(original);vid=item['video_id'];path=index[vid]
        provenance.append(dict(video_id=vid,cache_path=path.relative_to(ROOT).as_posix(),cache_sha256=sha(path),media_sha256=item['media_sha256']))
        if vid in old_ids:continue
        rows=read_cache(path);item['decoded_frames']=len(rows)
        if item['dataset']=='ACCIDENT':
            onset=item['accident_frame']
            if onset>=len(rows):quality.append(dict(video_id=vid,status='invalid_author_frame'));continue
            pseudo=pseudo_label_event(dict(id=vid,onset=onset,author_bbox_norm=item['author_bbox_norm']),rows)
            quality.append(dict(video_id=vid,status=pseudo['status'],reason=pseudo['reason']))
            tids=pseudo.get('track_ids') if pseudo['status']=='pseudo_label' else None
            if tids:
                for win in extract_pair_windows(vid,rows,tids,{onset},8):
                    records.append(make_record(item,win,1,'pseudo_label','public_author_bbox_impact_4_gate','pseudo_labeled_collision'))
            for sample in mine_same_source_negatives(vid,rows,onset,item['author_bbox_norm'],tids,max_per_video=2):
                for win in extract_pair_windows(vid,rows,sample['track_ids'],{sample['frame']},8):
                    records.append(make_record(item,win,0,'weak_same_source_negative','same_source_trajectory_safe_AND_guards',sample['scenario']))
            # E3 near-miss recipe, applied only when pseudo-labeler identifies an impact pair.
            picked=0
            if tids:
                for frame in range(8,max(8,onset-44)):
                    row=rows[frame];tracks={t['track_id']:t for t in row['b2_details']['tracks']}
                    for c in row['b2_details']['candidates']:
                        ids=c['track_ids']
                        if set(ids)&set(tids) or any(k not in tracks or tracks[k]['track_age']<6 for k in ids):continue
                        if not(float(c.get('iou') or 0)>0 or float(c.get('approach_per_frame') or 0)>=.015):continue
                        for win in extract_pair_windows(vid,rows,ids,{frame},8):
                            if sum(win['observation_mask'])>=6:
                                records.append(make_record(item,win,0,'near_miss_negative','E3_pre_event_45frame_nonparticipant_recipe','near_miss_overlap_or_fast_approach'));picked+=1
                        break
                    if picked>=2:break
        else:
            samples=_select_hard_negatives_for_video(dict(id=vid,dataset=item['dataset'],count=len(rows)),rows,{},set(),max_per_video=10)
            for sample in samples:
                for win in extract_pair_windows(vid,rows,sample['track_ids'],{sample['frame']},8):
                    records.append(make_record(item,win,0,'screened_sample_negative' if item['dataset']=='UA-DETRAC' else 'sampled_negative',
                        'sampled_visual_no_collision_observed' if item['dataset']=='UA-DETRAC' else 'TAD_public_normal_clip',sample['scenario']))
        if i%40==0:print(f'RELEASE {i}/{len(items)} records={len(records)}',flush=True)
    unique={}
    for r in records:
        key=(r['video_id'],r['frame'],tuple(r['track_ids']),r['label'])
        if key not in unique:unique[key]=r
    balanced,rebalance=rebalance_windows_by_event(list(unique.values()),max_pos_per_event=3,min_obs_preferred=4)
    counts=validate_records(balanced,8)
    out=reserve(ROOT,'data_release',RELEASE,source='v046 camera-safe source roles; all UA development excluded; v026 curated labels and v020/legacy caches reused')
    write_new(out/'temporal_data.json',dict(window_frames=8,feature_names=list(FEATURE_NAMES),t0_aggregate_feature_names=list(T0_AGG_FEATURE_NAMES),records=balanced))
    write_new(out/'label_quality.json',dict(new_positive_decisions=quality,counts=dict(Counter(x['status'] for x in quality)),
        limitations='Pseudo labels and sampled/weak negatives retain provenance; no claim of human verification for new pseudo labels. Historical v026 corrections override obsolete v020 labels.'))
    write_new(out/'cache_provenance.json',provenance)
    summary=dict(status='READY_FOR_E4A_TRAINING',counts=counts,records=len(balanced),
        label_counts=dict(Counter(r['label'] for r in balanced)),provenance_counts=dict(Counter(r['label_provenance'] for r in balanced)),
        videos=len({r['video_id'] for r in balanced}),rebalance=rebalance,source_plan_sha256=sha(PLAN/'plan_summary.json'),
        data_sha256=sha(out/'temporal_data.json'),test_features_consumed=False)
    summary['scope_verification']=dict(cross_role_source_overlaps=0,train_val_protected_source_overlaps=0,
        ua_detrac_cross_role_camera_overlaps=0,ua_detrac_camera_roles=camera_roles,
        camera_limit='UA-DETRAC known scenes grouped conservatively; legacy 200xx grouped together. ACCIDENT online camera identities remain provisional by source, so this is not a claim of globally resolved camera identity for every dataset.')
    write_new(out/'release.json',summary);write_new(out/'shortcut_diagnostic.json',run_shortcut_diagnostic(balanced))
    log(ROOT,'Release E4 chính thức tại '+out.relative_to(ROOT).as_posix()+': '+json.dumps(summary,ensure_ascii=False)+'.')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':build()
