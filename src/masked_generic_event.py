"""Fixed-capacity generic appearance/change heads; no B0 or explicit clock input."""
from __future__ import annotations
import base64

GENERIC_DIMS=2816
INPUT_DIMS=5632
MASKS=['appearance','combined','none']


def features(record):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    if record['schema']!='kaggle_multimodal_cleanexpert_f16_v3':raise ValueError('Unexpected frozen feature schema')
    n=len(record['timestamps_s']);raw=base64.b64decode(record['features_f16_b64'],validate=True)
    if len(raw)!=n*3844*2 or n<1:raise ValueError('Stored generic feature dimensions differ')
    a=np.frombuffer(raw,dtype='<f2').reshape(n,3844)[:,:GENERIC_DIMS].astype(np.float32);t=np.asarray(record['source_timestamps_s'],np.float64)
    if len(t)!=n or not np.isfinite(a).all() or not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError('Invalid generic values/past source clock')
    d=np.zeros_like(a);d[1:]=np.diff(a,axis=0)/np.diff(t)[:,None]
    return np.concatenate([a,d],axis=1)


def make_head(mask,hidden=64):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import torch
    from torch import nn
    if mask not in MASKS:raise ValueError('Unknown fixed feature mask')
    class Head(nn.Module):
        def __init__(self):
            super().__init__();gate=torch.ones(INPUT_DIMS)
            if mask=='appearance':gate[GENERIC_DIMS:]=0.
            if mask=='none':gate[:]=0.
            self.register_buffer('channel_mask',gate)
            self.projection=nn.Sequential(nn.Linear(INPUT_DIMS,hidden),nn.LayerNorm(hidden),nn.ReLU(),nn.Dropout(.1))
            self.gru=nn.GRU(hidden,hidden,batch_first=True);self.event=nn.Linear(hidden,1)
        def forward(self,x):return self.event(self.gru(self.projection(x*self.channel_mask))[0]).squeeze(-1)
    return Head()


def confidence_losses(logits,targets,background_mask):
    """One existing nominated positive target; only reviewed BG observations are zero."""
    import torch
    from torch.nn import functional as F
    if logits.shape!=background_mask.shape or background_mask.dtype!=torch.bool:raise ValueError('Sparse BG mask shape/type differs')
    positive=targets>=0
    pos=F.binary_cross_entropy_with_logits(logits[positive,targets[positive]],torch.ones_like(targets[positive],dtype=logits.dtype)) if torch.any(positive) else logits.sum()*0.
    rows=[F.binary_cross_entropy_with_logits(row[mask],torch.zeros_like(row[mask])) for row,mask in zip(logits,background_mask) if torch.any(mask)]
    bg=torch.stack(rows).mean() if rows else logits.sum()*0.
    return pos,bg


def bind_background(record,item,annotations,cache_sha256):
    """Bind exact sparse labels; never convert unreviewed intervals to normal."""
    result=[]
    for a in annotations:
        if (a['label']!=0 or a['label_provenance']!='assistant_visual_review_exact_observation' or a['human_gold'] is not False):raise ValueError('Unreviewed/unknown background annotation')
        if a['video_id']!=record['video_id'] or a['role']!=item['role'] or a['source']!=item['source'] or a['media_sha256']!=item['declared_media_sha256'] or a['model_cache_gzip_sha256']!=cache_sha256:raise ValueError('Background source/role/cache SHA differs')
        if record['status']!='accepted_point':raise ValueError('Sparse source-matched BG must retain its positive video label')
        i=int(a['cache_observation_index']);frame=int(a['native_frame_index'])
        if not 0<=i<len(record['frame_indices']) or record['frame_indices'][i]!=frame or abs(record['native_pts_s'][frame]-a['timestamp_s'])>1e-6:raise ValueError('Background native frame/time binding differs')
        anchor=record['native_pts_s'][int(item['point_frame'])]
        if a['timestamp_s']>anchor-2+1e-6:raise ValueError('Reviewed BG entered the protected two-second pre-impact buffer')
        result.append(i)
    if len(set(result))!=len(result):raise ValueError('Duplicate background observation')
    return sorted(result)
