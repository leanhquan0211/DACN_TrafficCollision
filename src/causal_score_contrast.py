"""Causal clip-offset-invariant score contrast; no fitting or GT-dependent inputs."""
from __future__ import annotations
import math


def contrast_scores(logits,timestamps,tau_s):
    if len(logits)!=len(timestamps) or not logits or tau_s<=0:raise ValueError('Invalid contrast sequence/time constant')
    if any(not math.isfinite(z) for z in logits+timestamps) or any(timestamps[i]<=timestamps[i-1] for i in range(1,len(timestamps))):raise ValueError('Nonfinite/noncausal contrast input')
    mean=float(logits[0]);output=[0.]
    for i in range(1,len(logits)):
        z=float(logits[i]);delta=z-mean
        output.append(2/(1+math.exp(-delta))-1 if delta>0 else 0.)
        alpha=-math.expm1(-(timestamps[i]-timestamps[i-1])/tau_s)
        mean+=alpha*(z-mean)
    return output


def gated_scores(scores,dense_b0,threshold):
    if len(scores)!=len(dense_b0) or not 0<=threshold<=1:raise ValueError('Invalid gate shape/threshold')
    return [float(s) if float(b)>=threshold else 0. for s,b in zip(scores,dense_b0)]


def cached_dense_b0(record):
    import base64
    import numpy as np
    if record['schema']!='kaggle_multimodal_cleanexpert_f16_v3' or record['clean_expert_sha256']!='7caf2c19bb75c2d36e78d4de8886fc33e76af3819d8c488728c25e2e722c9929':raise ValueError('Only the frozen source-clean expert may gate')
    n=len(record['timestamps_s']);array=np.frombuffer(base64.b64decode(record['features_f16_b64']),dtype='<f2').reshape(n,3844)
    result=array[:,3840].astype(np.float32)
    if not np.isfinite(result).all() or np.any((result<0)|(result>1)):raise ValueError('Dense expert confidence outside valid range')
    return result.tolist()


def contrast_bank(predictions,members,records):
    import numpy as np
    bank={};definitions={};tau_values=[None,.5,1.,2.,4.];gate_values=[0.,.01,.03,.10,.27];dense={vid:cached_dense_b0(r) for vid,r in records.items()}
    for tau in tau_values:
        for gate in gate_values:
            name=('raw' if tau is None else 'contrast'+str(tau))+'__b0gate'+str(gate);values={}
            for vid,record in records.items():
                signals=[predictions[tuple(m)][vid] for m in members]
                arrays=[s['probabilities'] if tau is None else contrast_scores(s['logits'],record['timestamps_s'],tau) for s in signals]
                phase=[s['phase_s'] for s in signals if s.get('phase_s') is not None]
                scores=np.mean(arrays,axis=0).tolist();values[vid]=dict(probabilities=gated_scores(scores,dense[vid],gate),phase_s=np.mean(phase,axis=0).tolist() if phase else None)
            bank[name]=values;definitions[name]=dict(tau_s=tau,dense_clean_b0_f16_gate=gate,members=members,operator='Raw mean seed probability' if tau is None else 'Mean positive sigmoid of current minus lagged EMA logit; clip-offset invariant per member, past/current only')
    return bank,definitions
