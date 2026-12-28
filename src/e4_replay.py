"""Causal E4 pair routing, event ablations, and shared feature/logit replay."""
from __future__ import annotations
from collections import deque
import math
import torch
from src.pair_event_decision import PairEpisodeDedupTracker
from src.expanded_event_evaluator import score_episode_window,aggregate


def score_rows(video_id,rows,adapters,batch_pairs=1024):
    """Build each causal pair window once; batching never joins time axes/windows."""
    for adapter in adapters.values():adapter.reset()
    base=next(a for a in adapters.values() if a.mode=='b3_gru_time_aware')
    for adapter in adapters.values():adapter.frame_ring=base.frame_ring
    outputs=[];locations=[];banks={name:[] for name in adapters}
    def flush():
        if not locations:return
        for name,adapter in adapters.items():
            with torch.no_grad():probs=torch.sigmoid(adapter.model(torch.stack(banks[name]))).view(-1).tolist()
            for (fi,pair),p in zip(locations,probs):outputs[fi]['model_scores'][name].append(dict(track_ids=pair,score=float(p)))
            banks[name].clear()
        locations.clear()
    for row in rows:
        fi=row['frame_index'];details=row['b2_details'];obs={int(t['track_id']):t for t in details['tracks'] if t.get('observed',True)}
        base.frame_ring.append(dict(frame=fi,pts_s=row['timestamp_s'],obs_map=obs,cand_map={},raw_row={'b2_details':details}))
        compact={k:v for k,v in details.items() if not k.startswith('pair_rejection')}
        outputs.append(dict(frame_index=fi,timestamp_s=row['timestamp_s'],B0=row.get('B0',{}),B1=row.get('B1',{}),
            b2_details=compact,model_scores={name:[] for name in adapters}))
        for cand in details['candidates']:
            pair=sorted(int(x) for x in cand['track_ids'])
            if any(k not in obs for k in pair):continue
            win,ta=base._build_causal_window_for_pair(video_id,pair)
            if win is None:continue
            for name,adapter in adapters.items():banks[name].append(adapter._window_to_tensor(win,ta))
            locations.append((fi,pair))
        if len(locations)>=batch_pairs:flush()
    flush();return outputs


class CandidateGate:
    """Filter current scoring routes while retaining frozen causal B2 feature history."""
    def __init__(self,params=None):self.params=params or {};self.states={};self.previous_s=None;self.reasons={}
    def step(self,row):
        p=self.params
        if not p.get('enabled',False):return {tuple(c['track_ids']) for c in row['b2_details']['candidates']}
        t=row['timestamp_s'];frame=row['frame_index'];dt=t-self.previous_s if self.previous_s is not None else 1/25
        self.previous_s=t;tracks={x['track_id']:x for x in row['b2_details']['tracks']};accepted=set()
        for c in row['b2_details']['candidates']:
            ids=tuple(c['track_ids']);st=self.states.get(ids)
            if st is None or st['last']!=frame-1:st=dict(first=t,hits=0,last=frame-1,approach=deque())
            st['last']=frame;st['hits']+=1;st['approach'].append((t,float(c.get('approach_per_frame') or 0)/max(dt,1e-8)))
            while st['approach'] and t-st['approach'][0][0]>.20:st['approach'].popleft()
            self.states[ids]=st;reason=None
            if st['hits']<p.get('min_pair_frames',1):reason='persistence'
            elif min(tracks.get(i,{}).get('track_age',0) for i in ids)<p.get('min_track_age',2):reason='track_age'
            elif float(c.get('distance_norm',9))>p.get('max_distance',.12) and float(c.get('iou') or 0)<p.get('min_iou',.01):reason='proximity'
            elif p.get('min_approach_s',0)>0 and max(v for _,v in st['approach'])<p['min_approach_s'] and float(c.get('iou') or 0)<.05:reason='approach_rate'
            if reason:self.reasons[reason]=self.reasons.get(reason,0)+1
            else:accepted.add(ids)
        self.states={k:v for k,v in self.states.items() if frame-v['last']<=1}
        return accepted


def replay(rows,tag,*,fusion=None,high=.5,candidate=None,decision=None,f3_weights=(.4163,2.2085,-.9647)):
    d=decision or {};gate=CandidateGate(candidate)
    tracker=PairEpisodeDedupTracker(high=high,low=.25,confirm_frames=d.get('confirm_frames',2),time_normalized=True,
        min_confirm_s=d.get('min_confirm_s',.04),require_confirm_elapsed=d.get('require_confirm_elapsed',False),
        dedup_window_s=d.get('dedup_window_s',1.5),max_center_dist_norm=d.get('max_center_dist_norm',.22))
    events=[];last=-float('inf');suppressed=0
    for row in rows:
        eligible=gate.step(row)
        raw=[dict(track_ids=c['track_ids'],score=float(c.get('rule_score') or 0)) for c in row['b2_details']['candidates']] if tag=='B2_rule' else row['model_scores'][tag]
        scores=[dict(p) for p in raw if tuple(p['track_ids']) in eligible]
        b0=float(row['B0'].get('max_confidence',0));b1=bool(row['B1'].get('kofn_on',False))
        if fusion=='F0':
            # Matches the locked F0_AND implementation's per-frame appearance gate.
            scores=[{**p,'score':p['score'] if b1 else 0.} for p in scores]
        elif fusion=='F3':
            app=max(float(row['B1'].get('ema_score',0)),.55 if b1 else b0*.8);wm,wa,bias=f3_weights
            scores=[{**p,'score':1/(1+math.exp(-(wm*p['score']+wa*app+bias)))} for p in scores]
        emitted=tracker.step_with_tracks(row['frame_index'],row['timestamp_s'],scores,row['b2_details']['tracks'])
        for event in emitted:
            if event['timestamp_s']-last<d.get('scene_cooldown_s',0):suppressed+=1;continue
            last=event['timestamp_s'];events.append({k:v for k,v in event.items() if k not in ['track_ids_union','associated_pairs']})
    return dict(events=events,active_flags=tracker.active_flags,gate_rejections=gate.reasons,
        scene_suppressed=suppressed,pair_dedup_suppressed=len(tracker.suppressed_duplicates))


def score_video(item,rows,prediction):
    positive=item['dataset'] in ['ACCIDENT','CADP']
    if item.get('scope_class'):positive=item['scope_class']=='car_to_car_collision'
    pts=[r['timestamp_s'] for r in rows]
    spec=dict(id=item['video_id'],dataset=item['dataset'],label='point' if positive else 'negative',duration_seconds=item.get('duration_s',pts[-1]+(pts[-1]-pts[-2] if len(pts)>1 else .04)),verified_fps=True)
    if positive:
        if item.get('gt_events'):onset=int(item['gt_events'][0]['corrected_impact_frame'])
        else:onset=int(item['accident_frame'])
        if not 0<=onset<len(rows):raise ValueError('GT impact outside decoded cache')
        spec.update(onset=onset,event_id=item['video_id']+'_impact')
    result=score_episode_window(spec,pts,prediction['active_flags'],prediction['events'],
        dict(impact_detection_post_s=.5,interval_post_grace_s=0.,early_window_s=0.))
    return {**spec,'methods':{'m':result}}


def metrics(scored):
    result=aggregate(scored,'m');by_dataset={}
    for dataset in ['TAD','UA-DETRAC']:
        negative=[v for v in scored if v['label']=='negative' and v.get('dataset')==dataset]
        seconds=sum(v['duration_seconds'] for v in negative)
        fp=sum(a['classification']=='fp' for v in negative for a in v['methods']['m']['alerts'])
        by_dataset[dataset]=dict(negative_videos=len(negative),negative_seconds=seconds,false_alerts=fp,fp_per_hour=fp*3600/seconds if seconds else None)
    result['negative_exposure_by_dataset']=by_dataset
    return result
