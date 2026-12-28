"""Causal scene features and conditional annotated-point retrieval, not dense GT.

No B0 score, candidate gate, physical-pair target, clip duration or absolute
timestamp enters the feature vector. Historical detector caches remain frozen.
"""
from __future__ import annotations
import math

FEATURE_NAMES = ['observed_count', 'mean_confidence', 'mean_area', 'max_area',
 'mean_width', 'mean_height', 'mean_x', 'mean_y', 'std_x', 'std_y',
 'car_fraction', 'truck_fraction', 'bus_fraction', 'motorcycle_fraction',
 'velocity_fraction', 'mean_speed_s', 'max_speed_s', 'mean_acceleration_s2',
 'max_acceleration_s2', 'min_pair_distance', 'mean_pair_distance', 'max_pair_iou'] + [
 f'occupancy_{i}' for i in range(9)]


def causal_features(row, previous):
    """Return features and next state; derivatives require consecutive observations."""
    now=float(row['timestamp_s']); frame=int(row['frame_index'])
    tracks=[t for t in row['b2_details']['tracks'] if t.get('observed',True)]
    current={}; speeds=[]; accelerations=[]
    boxes=[]; xs=[]; ys=[]; areas=[]; widths=[]; heights=[]; confidences=[]; grid=[0.]*9
    counts={c:0 for c in ['car','truck','bus','motorcycle']}
    for track in tracks:
        identity=track['track_id']; x,y=map(float,track['center_norm']); box=list(map(float,track['bbox_norm']))
        width=max(0.,box[2]-box[0]);height=max(0.,box[3]-box[1]);old=previous.get(identity)
        velocity=None
        if old is not None and old['frame']==frame-1 and now>old['time']:
            dt=now-old['time'];velocity=((x-old['x'])/dt,(y-old['y'])/dt)
            speeds.append(math.hypot(*velocity))
            if old['velocity'] is not None:
                accelerations.append(math.hypot(velocity[0]-old['velocity'][0],velocity[1]-old['velocity'][1])/dt)
        current[identity]=dict(x=x,y=y,time=now,frame=frame,velocity=velocity)
        xs.append(x);ys.append(y);boxes.append(box);areas.append(width*height);widths.append(width);heights.append(height)
        confidences.append(float(track['confidence']));counts[track['class_name']]=counts.get(track['class_name'],0)+1
        grid[min(2,max(0,int(y*3)))*3+min(2,max(0,int(x*3)))]+=1
    avg=lambda values:sum(values)/len(values) if values else 0.
    std=lambda values:math.sqrt(avg([(v-avg(values))**2 for v in values]))
    distances=[];ious=[]
    for i,box in enumerate(boxes):
        for j in range(i):
            other=boxes[j];distances.append(math.hypot(xs[i]-xs[j],ys[i]-ys[j]))
            intersection=max(0.,min(box[2],other[2])-max(box[0],other[0]))*max(0.,min(box[3],other[3])-max(box[1],other[1]))
            union=areas[i]+areas[j]-intersection;ious.append(intersection/union if union>0 else 0.)
    n=max(1,len(tracks))
    values=[len(tracks)/32,avg(confidences),avg(areas),max(areas,default=0.),avg(widths),avg(heights),avg(xs),avg(ys),std(xs),std(ys)]
    values += [counts[c]/n for c in ['car','truck','bus','motorcycle']]
    values += [len(speeds)/n,avg(speeds),max(speeds,default=0.),avg(accelerations),max(accelerations,default=0.),
               min(distances,default=0.),avg(distances),max(ious,default=0.)]
    values += [v/32 for v in grid]
    if len(values)!=len(FEATURE_NAMES) or not all(math.isfinite(v) for v in values):raise ValueError('Invalid scene feature')
    return values,current


def sample_sequence(rows, interval_s=.25):
    previous={};features=[];times=[];indices=[];next_sample=None;last_time=None;last_index=None
    for row in rows:
        t=float(row['timestamp_s']);i=int(row['frame_index'])
        if last_time is not None and (t<=last_time or i<=last_index):raise ValueError('Non-increasing cache clock/index')
        values,previous=causal_features(row,previous)
        if next_sample is None:next_sample=t
        if t+1e-9>=next_sample:
            features.append(values);times.append(t);indices.append(i)
            while next_sample<=t+1e-9:next_sample+=interval_s
        last_time=t;last_index=i
    if not features:raise ValueError('Empty cache')
    # Deterministic end-of-stream flush for every clip, independent of its label.
    # This probe uses offline retrieval; no claim that EOF is known in advance.
    if indices[-1]!=last_index:
        features.append(values);times.append(last_time);indices.append(last_index)
    return dict(features=features,timestamps_s=times,frame_indices=indices)


def point_target(times, impact_s):
    """First fixed-grid sample at/after the nominated point, at most 0.5s late."""
    for i,t in enumerate(times):
        if t+1e-9>=impact_s:
            if t-impact_s>.500000001:raise ValueError('Point has no available strict-grid target')
            return i
    raise ValueError('Point lies after final fixed-grid sample')


def make_model(mode, dimensions, hidden=32):
    import torch
    from torch import nn
    class Frame(nn.Module):
        def __init__(self):
            super().__init__();self.net=nn.Sequential(nn.Linear(dimensions,hidden),nn.ReLU(),nn.Linear(hidden,1))
        def forward(self,x):return self.net(x).squeeze(-1)
    class Causal(nn.Module):
        def __init__(self,clock):
            super().__init__();self.clock=clock;self.gru=nn.GRU(1 if clock else dimensions,hidden,batch_first=True);self.head=nn.Linear(hidden,1)
        def forward(self,x):
            if self.clock:x=torch.ones_like(x[...,:1])
            return self.head(self.gru(x)[0]).squeeze(-1)
    if mode=='scene_frame_mlp':return Frame()
    if mode in ['scene_causal_gru','causal_clock_gru']:return Causal(mode=='causal_clock_gru')
    raise ValueError(mode)


def point_loss(scores, lengths, targets):
    """One nominated-point categorical target per clip, never frame-background BCE."""
    import torch
    mask=torch.arange(scores.shape[1],device=scores.device)[None,:]>=lengths[:,None]
    return torch.nn.functional.cross_entropy(scores.masked_fill(mask,float('-inf')),targets)
