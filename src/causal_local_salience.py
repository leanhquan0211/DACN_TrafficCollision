"""Finite past-window relative temporal salience, not an accident posterior."""
from __future__ import annotations
from collections import deque
import math


def local_salience(logits,timestamps,window_s,mature_observations=18):
    if len(logits)!=len(timestamps) or not logits or not math.isfinite(window_s) or window_s<=0:raise ValueError('Invalid salience shape/window')
    if mature_observations not in [0,18]:raise ValueError('Only preregistered maturity0/18 allowed')
    if any(not math.isfinite(v) for v in logits+timestamps) or any(timestamps[i]<=timestamps[i-1] for i in range(1,len(timestamps))):raise ValueError('Nonfinite/noncausal salience input')
    history=deque();output=[]
    for i,(z,t) in enumerate(zip(logits,timestamps)):
        history.append((float(t),float(z)))
        while history[0][0]<t-window_s-1e-9:history.popleft()
        maximum=max(v for _,v in history);denominator=math.fsum(math.exp(v-maximum) for _,v in history)
        # No fixed null term: the common per-clip logit offset cancels exactly.
        value=math.exp(float(z)-maximum)/denominator
        output.append(value if i+1>=mature_observations else 0.)
    return output


def salience_bank(predictions,arms,modes,seeds,records):
    import numpy as np
    bank={};definitions={}
    for arm in arms:
        groups={mode:[(arm,mode,s) for s in seeds] for mode in modes}
        if len(modes)>1:groups['equal_mix']=[(arm,mode,s) for mode in modes for s in seeds]
        for group,members in groups.items():
            for window in [1.,2.,4.,8.]:
                for mature in [0,18]:
                    name=arm+'__'+group+'__salience'+str(window)+'_m'+str(mature);values={}
                    for vid,r in records.items():
                        streams=[local_salience(predictions[k][vid]['logits'],r['timestamps_s'],window,mature) for k in members]
                        values[vid]=dict(probabilities=np.mean(streams,axis=0).tolist(),phase_s=None)
                    bank[name]=values;definitions[name]=dict(members=[list(k) for k in members],window_s=window,mature_observations=mature,uses_null_category=False,full_video_or_future_statistics=False,hard_event_cap=False,score_semantics='Relative salience within observed past/current window; not calibrated accident probability')
    return bank,definitions
