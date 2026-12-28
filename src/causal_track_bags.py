"""Symmetric image-plane pair bags from observed generic tracks, never B0 or GT."""
from __future__ import annotations
from collections import deque
import itertools
import math

FEATURE_NAMES=['gap_x_in_vehicle_widths','gap_y_in_vehicle_heights','distance_in_vehicle_diagonals','iou','intersection_over_smaller_box','absolute_log_area_ratio','absolute_log_aspect_ratio','relative_vx_abs_per_s','relative_vy_abs_per_s','relative_speed_per_s','approach_per_s','lateral_relative_speed_per_s','velocity_heading_cosine','minimum_speed_per_s','maximum_speed_per_s','minimum_acceleration_per_s2','maximum_acceleration_per_s2','minimum_direction_change_over_pi','maximum_direction_change_over_pi','minimum_observed_age_capped_2s','maximum_observed_age_capped_2s','pair_observed_age_capped_2s','both_velocity_valid','both_acceleration_valid','previous_pair_observed','normalized_gap_approach_per_s','iou_change_per_s','minimum_detector_confidence','maximum_detector_confidence']


def overlap(a,b):
    inter=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]));aa=(a[2]-a[0])*(a[3]-a[1]);ba=(b[2]-b[0])*(b[3]-b[1]);return inter/max(aa+ba-inter,1e-12),inter/max(min(aa,ba),1e-12)


class CausalTrackBags:
    def __init__(self,max_tracks=32,max_pairs=128,history_context_frames=18,max_gap_s=.5):
        if history_context_frames!=18 or max_tracks<2 or max_pairs<1:raise ValueError('Invalid preregistered bag limits')
        self.max_tracks=max_tracks;self.max_pairs=max_pairs;self.context=history_context_frames;self.max_gap=max_gap_s;self.history={};self.pairs={};self.previous_frame=None;self.previous_time=None;self.step_index=0

    def step(self,frame_index,timestamp_s,tracks):
        from src.training_platform_guard import require_kaggle_compute
        require_kaggle_compute()
        frame_index=int(frame_index);t=float(timestamp_s)
        if not math.isfinite(t) or self.previous_frame is not None and (frame_index<=self.previous_frame or t<=self.previous_time):raise ValueError('Noncausal native frame/clock')
        if self.previous_time is not None and t-self.previous_time>self.max_gap:self.history={};self.pairs={}
        self.step_index+=1;objects=[];seen=set();new_history={}
        for item in tracks:
            if not item.get('observed',True):continue
            ident=int(item['track_id']);box=tuple(float(v) for v in item['bbox_norm']);confidence=float(item['confidence'])
            if ident in seen or len(box)!=4 or any(not math.isfinite(v) or not 0<=v<=1 for v in box) or box[0]>=box[2] or box[1]>=box[3] or not 0<=confidence<=1:raise ValueError('Invalid/duplicate observed track')
            seen.add(ident);width=box[2]-box[0];height=box[3]-box[1];diag=math.hypot(width,height);center=((box[0]+box[2])/2,(box[1]+box[3])/2);old=self.history.get(ident);valid=bool(old and old['step']==self.step_index-1);history=deque(old['history'],maxlen=self.context) if valid else deque(maxlen=self.context);velocity=(0.,0.);acceleration=0.;turn=0.;acc_valid=False
            if valid:
                dt=t-old['time'];velocity=((center[0]-old['center'][0])/dt,(center[1]-old['center'][1])/dt);acc_valid=old['velocity_valid']
                if acc_valid:
                    effective_dt=.5*(dt+old['dt']);acceleration=math.hypot(velocity[0]-old['velocity'][0],velocity[1]-old['velocity'][1])/effective_dt/diag
                    a=math.hypot(*velocity);b=math.hypot(*old['velocity'])
                    if a>1e-10 and b>1e-10:turn=math.acos(max(-1.,min(1.,sum(x*y for x,y in zip(velocity,old['velocity']))/(a*b))))/math.pi
            else:dt=0.
            history.append((t,center));obj=dict(id=ident,box=box,confidence=confidence,width=width,height=height,diag=diag,area=width*height,aspect=width/height,center=center,velocity=velocity,velocity_valid=valid,acceleration_valid=acc_valid,speed=math.hypot(*velocity)/diag,acceleration=acceleration,turn=turn,age=min(2.,t-history[0][0])/2)
            objects.append(obj);new_history[ident]=dict(step=self.step_index,time=t,center=center,velocity=velocity,velocity_valid=valid,dt=dt,history=history)
        objects.sort(key=lambda o:(-o['confidence'],o['box'],o['velocity'],o['speed'],o['id']));dropped_tracks=[dict(track_id=o['id'],reason='track_cap') for o in objects[self.max_tracks:]];objects=objects[:self.max_tracks];candidates=[];new_pairs={}
        for a,b in itertools.combinations(objects,2):
            dx=b['center'][0]-a['center'][0];dy=b['center'][1]-a['center'][1];distance=math.hypot(dx,dy);diag=.5*(a['diag']+b['diag']);gap=distance/diag;iou,iom=overlap(a['box'],b['box']);valid=a['velocity_valid'] and b['velocity_valid'];acc_valid=a['acceleration_valid'] and b['acceleration_valid'];rvx=(b['velocity'][0]-a['velocity'][0])/diag if valid else 0.;rvy=(b['velocity'][1]-a['velocity'][1])/diag if valid else 0.;approach=-(dx*rvx+dy*rvy)/distance if valid and distance>1e-10 else 0.;lateral=abs(dx*rvy-dy*rvx)/distance if valid and distance>1e-10 else 0.;heading=0.;sa=math.hypot(*a['velocity']);sb=math.hypot(*b['velocity'])
            if valid and sa>1e-10 and sb>1e-10:heading=max(-1.,min(1.,sum(x*y for x,y in zip(a['velocity'],b['velocity']))/(sa*sb)))
            key=tuple(sorted([a['id'],b['id']]));old=self.pairs.get(key);previous=bool(old and old['step']==self.step_index-1);first=old['first'] if previous else t;dt=t-old['time'] if previous else 1.;gap_rate=(old['gap']-gap)/dt if previous else 0.;iou_rate=(iou-old['iou'])/dt if previous else 0.
            vector=[abs(dx)/(.5*(a['width']+b['width'])),abs(dy)/(.5*(a['height']+b['height'])),gap,iou,iom,abs(math.log(a['area']/b['area'])),abs(math.log(a['aspect']/b['aspect'])),abs(rvx),abs(rvy),math.hypot(rvx,rvy),approach,lateral,heading,min(a['speed'],b['speed']),max(a['speed'],b['speed']),min(a['acceleration'],b['acceleration']),max(a['acceleration'],b['acceleration']),min(a['turn'],b['turn']),max(a['turn'],b['turn']),min(a['age'],b['age']),max(a['age'],b['age']),min(2.,t-first)/2,float(valid),float(acc_valid),float(previous),gap_rate,iou_rate,min(a['confidence'],b['confidence']),max(a['confidence'],b['confidence'])]
            if len(vector)!=len(FEATURE_NAMES) or any(not math.isfinite(v) for v in vector):raise ValueError('Nonfinite pair geometry')
            vector=[max(-50.,min(50.,v)) for v in vector];candidates.append(dict(track_ids=list(key),features=vector,normalized_distance=gap,bbox_union=[min(a['box'][0],b['box'][0]),min(a['box'][1],b['box'][1]),max(a['box'][2],b['box'][2]),max(a['box'][3],b['box'][3])]))
            new_pairs[key]=dict(step=self.step_index,time=t,first=max(first,t-2.),gap=gap,iou=iou)
        candidates.sort(key=lambda c:(c['normalized_distance'],tuple(c['features']),tuple(c['bbox_union']),c['track_ids']));rejected=[dict(track_ids=c['track_ids'],reason='pair_cap',normalized_distance=c['normalized_distance']) for c in candidates[self.max_pairs:]]
        self.history=new_history;self.pairs=new_pairs;self.previous_frame=frame_index;self.previous_time=t
        return dict(frame_index=frame_index,timestamp_s=t,pairs=candidates[:self.max_pairs],observed_tracks_before_cap=len(seen),observed_tracks_after_cap=len(objects),candidate_count_before_cap=len(candidates),pair_rejections=rejected,track_rejections=dropped_tracks)
