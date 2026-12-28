"""Cloud-only position-blind linear probes and source-balanced absence calibration."""
from __future__ import annotations
import base64


def make_head(mask):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import torch
    from torch import nn
    if mask not in ['appearance','combined','none']:raise ValueError('Unknown linear mask')
    class Head(nn.Module):
        def __init__(self):
            super().__init__();gate=torch.ones(5632)
            if mask=='appearance':gate[2816:]=0.
            if mask=='none':gate[:]=0.
            self.register_buffer('channel_mask',gate);self.linear=nn.Linear(5632,1)
        def forward(self,x):return self.linear(x*self.channel_mask).squeeze(-1)
        def penalty(self):return (self.linear.weight*self.channel_mask).square().sum()
    return Head()


def balanced_weights(groups,video_ids,background_fraction):
    """Fixed .5 positive/.5 negative class mass, equal clip weight within each source."""
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import torch
    if not 0<=background_fraction<=1 or len(groups)!=len(video_ids):raise ValueError('Invalid group shape/mixture')
    masses={'positive':.5,'normal':.5*(1-background_fraction),'background':.5*background_fraction};weights=torch.zeros(len(groups))
    if set(groups)!=set(masses):raise ValueError('All known label groups required; unknowns never become negatives')
    for group,mass in masses.items():
        videos=sorted({v for g,v in zip(groups,video_ids) if g==group})
        for video in videos:
            indices=[i for i,(g,v) in enumerate(zip(groups,video_ids)) if g==group and v==video];weights[indices]=mass/(len(videos)*len(indices))
    return weights


def binary_objective(model,x,y,weights,l2=0.):
    import torch
    from torch.nn import functional as F
    if x.ndim!=2 or y.shape!=weights.shape or len(x)!=len(y) or torch.any((y!=0)&(y!=1)):raise ValueError('Point-label matrix shape/value differs')
    return (F.binary_cross_entropy_with_logits(model(x),y,reduction='none')*weights).sum()+.5*l2*model.penalty()


def predict(records,checkpoints):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    import torch
    from src.masked_generic_event import features
    from src.research_state_codec import decode
    output={};weights=[];biases=[];keys=[];scalers={(c['scaler_mean_b64'],c['scaler_scale_b64']) for c in checkpoints}
    if len(scalers)!=1:raise ValueError('All paired probes must share exact TRAIN-only scaler bytes')
    for c in checkpoints:
        model=make_head(c['mask']).eval();state=decode(c['state'])
        if not torch.equal(model.channel_mask,state['channel_mask']):raise ValueError('Linear mask differs from checkpoint declaration')
        model.load_state_dict(state);mean=np.frombuffer(base64.b64decode(c['scaler_mean_b64']),dtype='<f8');scale=np.frombuffer(base64.b64decode(c['scaler_scale_b64']),dtype='<f8')
        if mean.shape!=(5632,) or scale.shape!=(5632,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale<=0):raise ValueError('Invalid frozen TRAIN-only scaler')
        key=(c['condition'],c['seed'])
        if key in output:raise ValueError('Duplicate probe identity')
        output[key]={};keys.append(key);weights.append((model.linear.weight.detach()*model.channel_mask).squeeze(0));biases.append(model.linear.bias.detach().squeeze(0))
    weight=torch.stack(weights);bias=torch.stack(biases)
    with torch.inference_mode():
        for vid,r in records.items():
            x=torch.from_numpy(np.clip((features(r)-mean)/scale,-10,10).astype(np.float32));z=torch.nn.functional.linear(x,weight,bias)
            for j,key in enumerate(keys):output[key][vid]=dict(logits=z[:,j].tolist(),probabilities=torch.sigmoid(z[:,j]).tolist(),phase_s=None)
    return output


def ensembles(predictions,conditions,seeds):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    groups={c['id']:[(c['id'],s) for s in seeds] for c in conditions};groups['equal_visual_mix']=[(c['id'],s) for c in conditions if c['mask']!='none' for s in seeds];bank={};definitions={}
    for group,members in groups.items():
        bank[group]={vid:dict(probabilities=np.mean([predictions[k][vid]['probabilities'] for k in members],axis=0).tolist(),phase_s=None) for vid in predictions[members[0]]}
        eligible=group!='bias_only';definitions[group]=dict(members=[list(m) for m in members],operator='raw',mature_observations=None,eligible_primary=eligible,eligible_secondary=eligible,B0_inputs_or_gate=False)
    return bank,definitions
