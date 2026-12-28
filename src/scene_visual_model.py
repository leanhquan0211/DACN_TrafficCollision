"""Portable scene-point/null heads. No decoder or orchestration dependency."""
from __future__ import annotations
import base64

DIMENSIONS=1792


def unpack_record(record):
    import numpy as np
    n=len(record['timestamps_s']);raw=base64.b64decode(record['features_f16_b64'],validate=True)
    if len(raw)!=n*DIMENSIONS*2:raise ValueError('Visual tensor byte/shape mismatch')
    x=np.frombuffer(raw,dtype='<f2').reshape(n,DIMENSIONS).astype(np.float32)
    times=np.array(record['source_timestamps_s'],dtype=np.float64);dt=np.diff(times)
    if len(times)!=n or np.any(dt<=0) or not np.isfinite(x).all():raise ValueError('Invalid visual feature/clock')
    delta=np.zeros_like(x)
    if n>1:delta[1:]=np.diff(x,axis=0)/dt[:,None]
    return np.concatenate([x,delta],axis=1)


def target_index(record):
    if record['status']=='accepted_author_normal_clip':return -1
    point=record.get('point_timestamp_s')
    if point is None:raise ValueError('Positive point missing')
    for i,t in enumerate(record['timestamps_s']):
        if t+1e-9>=point:
            if t-point>.500000001:return None
            return i
    return None  # Retain as censored positive; never reinterpret as normal.


def make_model(mode,hidden=32):
    import torch
    from torch import nn
    if mode not in ['visual_frame','visual_gru','visual_delta_gru','clock_gru']:raise ValueError(mode)
    class SceneHead(nn.Module):
        def __init__(self):
            super().__init__();self.mode=mode
            dims=1 if mode=='clock_gru' else DIMENSIONS*(2 if mode=='visual_delta_gru' else 1)
            self.projection=nn.Linear(dims,hidden)
            if mode!='visual_frame':self.gru=nn.GRU(hidden,hidden,batch_first=True)
            self.head=nn.Linear(hidden,1)
        def forward(self,x):
            if self.mode=='clock_gru':x=torch.ones_like(x[...,:1])
            elif self.mode!='visual_delta_gru':x=x[...,:DIMENSIONS]
            x=torch.relu(self.projection(x))
            if self.mode!='visual_frame':x=self.gru(x)[0]
            return self.head(x).squeeze(-1)
    return SceneHead()


def null_point_loss(scores,lengths,targets):
    """Nominated point or fixed null category, balanced positive/normal means."""
    import torch
    mask=torch.arange(scores.shape[1],device=scores.device)[None,:]>=lengths[:,None]
    logits=torch.cat([scores.masked_fill(mask,float('-inf')),torch.zeros(len(scores),1,device=scores.device)],dim=1)
    mapped=torch.where(targets<0,scores.shape[1],targets)
    losses=torch.nn.functional.cross_entropy(logits,mapped,reduction='none')
    components=[losses[targets>=0].mean()] if torch.any(targets>=0) else []
    if torch.any(targets<0):components.append(losses[targets<0].mean())
    return torch.stack(components).mean()


class CausalSceneEpisodes:
    """Scene episodes with two observations AND elapsed confirmation, finite rearm.

    No physical track IDs, ground truth, future maxima or one-event cap.
    """
    def __init__(self,high,low=None,cooldown_s=0.,confirm_frames=2,min_confirm_s=.04,rearm_s=.15):
        self.high=float(high);self.low=float(low if low is not None else high*.5);self.cooldown_s=float(cooldown_s)
        self.confirm_frames=confirm_frames;self.min_confirm_s=min_confirm_s;self.rearm_s=rearm_s
        self.hits=0;self.first_high=None;self.low_start=None;self.low_hits=0;self.episode=None;self.events=[];self.last_emitted=-float('inf')
    def step(self,frame,t,score):
        if self.episode is not None:
            if score<=self.low:
                self.low_hits+=1
                if self.low_start is None:self.low_start=t
                if self.low_hits>=2 and t-self.low_start+1e-9>=self.rearm_s:
                    self.episode=None;self.hits=0;self.first_high=None;self.low_start=None;self.low_hits=0
            else:
                self.low_start=None;self.low_hits=0
                self.episode['last_signal_frame']=frame;self.episode['last_signal_timestamp_s']=t
            if self.episode is not None:return score>=self.high
        if score>=self.high:
            if not self.hits:self.first_high=t
            self.hits+=1
        else:self.hits=0;self.first_high=None
        if self.hits>=self.confirm_frames and t-self.first_high+1e-9>=self.min_confirm_s:
            if t-self.last_emitted+1e-9>=self.cooldown_s:
                event=dict(id=len(self.events)+1,frame_index=int(frame),timestamp_s=float(t),last_signal_frame=int(frame),last_signal_timestamp_s=float(t),score=float(score))
                self.events.append(event);self.episode=event;self.last_emitted=t;self.hits=0;self.first_high=None
                return True
        return False


class CausalPeakOnsets:
    """Confirm a point-like score peak using a later observed decline.

    Emission is stamped NOW, never at the earlier peak. Requires two distinct
    observations and elapsed time. This complements persistence for sparse point
    targets; a high plateau is not automatically an onset. Cooldown is finite.
    """
    def __init__(self,high,cooldown_s=1.5,min_confirm_s=.04,max_delay_s=.375,drop_fraction=.1):
        self.high=high;self.cooldown_s=cooldown_s;self.min_confirm_s=min_confirm_s;self.max_delay_s=max_delay_s;self.drop_fraction=drop_fraction
        self.require_confirm_elapsed=True;self.confirm_frames=2;self.pending=None;self.last=-float('inf');self.events=[];self.episode=None
    def step(self,frame,t,score):
        self.episode=None
        if t-self.last+1e-9<self.cooldown_s:return False
        if self.pending is not None:
            peak=self.pending;elapsed=t-peak['time']
            if score>peak['score']:
                self.pending=dict(frame=frame,time=t,score=score);return False
            if elapsed>self.max_delay_s+1e-9:self.pending=None
            elif elapsed+1e-9>=self.min_confirm_s and score<=peak['score']*(1-self.drop_fraction):
                event=dict(id=len(self.events)+1,frame_index=int(frame),timestamp_s=float(t),last_signal_frame=int(frame),last_signal_timestamp_s=float(t),score=float(peak['score']),
                    source_peak_frame=int(peak['frame']),source_peak_timestamp_s=float(peak['time']),confirmation_delay_s=float(elapsed),decision='causal_peak_confirmed_now')
                self.events.append(event);self.episode=event;self.pending=None;self.last=t;return True
        if self.pending is None and score>=self.high:self.pending=dict(frame=frame,time=t,score=score)
        return False


def episodes_on_native_clock(record,scores,native_pts,high,cooldown_s=0.,decision='level'):
    """Causal hold between sampled observations; native GT clock is unchanged."""
    if len(scores)!=len(record['frame_indices']):raise ValueError('Score/sample mismatch')
    indices=record['frame_indices'];times=record['timestamps_s']
    if decision not in ['level','causal_peak']:raise ValueError('Unknown decision policy')
    tracker=CausalSceneEpisodes(high,cooldown_s=cooldown_s) if decision=='level' else CausalPeakOnsets(high,cooldown_s=cooldown_s)
    active=[False]*len(native_pts);held=False;last=0
    for frame,t,score in zip(indices,times,scores):
        if not 0<=frame<len(native_pts) or abs(native_pts[frame]-t)>1e-6:raise ValueError('Visual source PTS/native clock mismatch')
        for i in range(last,frame):
            active[i]=held
            if held and tracker.episode is not None:tracker.episode['last_signal_frame']=i;tracker.episode['last_signal_timestamp_s']=native_pts[i]
        held=tracker.step(frame,t,score);active[frame]=held;last=frame+1
    for i in range(last,len(native_pts)):
        active[i]=held
        if held and tracker.episode is not None:tracker.episode['last_signal_frame']=i;tracker.episode['last_signal_timestamp_s']=native_pts[i]
    return dict(events=tracker.events,active_flags=active)
