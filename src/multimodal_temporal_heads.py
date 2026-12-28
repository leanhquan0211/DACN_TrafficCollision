"""Multimodal temporal heads, sparse point loss and optional signed phase task."""
from __future__ import annotations
import base64

DIMS=3844
APPEARANCE_DIMS=3841
INPUT_DIMS=DIMS+APPEARANCE_DIMS
MODES=['yolo_frame','expert_frame','yolo_gru','video_gru','generic_gru','expert_gru','fusion_frame','fusion_gru','fusion_delta_gru','fusion_phase_gru','clock_gru']


def features(record):
    import numpy as np
    n=len(record['timestamps_s']);raw=base64.b64decode(record['features_f16_b64'],validate=True)
    if len(raw)!=n*DIMS*2:raise ValueError('Multimodal stored tensor shape mismatch')
    x=np.frombuffer(raw,dtype='<f2').reshape(n,DIMS).astype(np.float32);time=np.asarray(record['source_timestamps_s'],np.float64)
    if not np.isfinite(x).all() or np.any(np.diff(time)<=0):raise ValueError('Invalid multimodal data/PTS')
    derivative=np.zeros((n,APPEARANCE_DIMS),np.float32)
    derivative[1:]=np.diff(x[:,:APPEARANCE_DIMS],axis=0)/np.diff(time)[:,None]
    return np.concatenate([x,derivative],axis=1)


def target(record):
    if record['status']=='accepted_author_normal_clip':return -1
    impact=record.get('point_timestamp_s')
    if impact is None:raise ValueError('Point label missing')
    for i,t in enumerate(record['timestamps_s']):
        if t+1e-9>=impact:return i if t-impact<=.500000001 else None
    return None


def make_head(mode,hidden=64):
    import torch
    from torch import nn
    if mode not in MODES:raise ValueError(mode)
    frame_mode=mode in ['yolo_frame','expert_frame','fusion_frame']
    indices={'yolo_frame':list(range(1792)),
             'expert_frame':list(range(2816,3841)),
             'yolo_gru':list(range(1792))+list(range(3841,3844)),
             'video_gru':list(range(1792,2816))+list(range(3841,3844)),
             'generic_gru':list(range(2816))+list(range(3841,3844)),
             'expert_gru':list(range(2816,3844)),
             'clock_gru':list(range(3841,3844))}.get(mode,list(range(INPUT_DIMS if mode=='fusion_delta_gru' else DIMS)))
    class Head(nn.Module):
        def __init__(self):
            super().__init__();self.register_buffer('indices',torch.tensor(indices,dtype=torch.long))
            self.projection=nn.Sequential(nn.Linear(len(indices),hidden),nn.LayerNorm(hidden),nn.ReLU(),nn.Dropout(.1))
            if not frame_mode:self.gru=nn.GRU(hidden,hidden,batch_first=True)
            self.event=nn.Linear(hidden,1)
            if mode=='fusion_phase_gru':self.phase=nn.Linear(hidden,1)
        def forward(self,x):
            x=self.projection(x.index_select(-1,self.indices))
            if not frame_mode:x=self.gru(x)[0]
            return self.event(x).squeeze(-1),2*torch.tanh(self.phase(x).squeeze(-1)) if mode=='fusion_phase_gru' else None
    return Head()


def losses(logits,phase,lengths,targets,relative_times):
    import torch
    from src.scene_visual_model import null_point_loss
    event=null_point_loss(logits,lengths,targets);aux=event*0.
    if phase is not None:
        mask=torch.arange(logits.shape[1],device=logits.device)[None,:]<lengths[:,None]
        positive=targets>=0
        if torch.any(positive):
            per_frame=torch.nn.functional.smooth_l1_loss(phase,relative_times.clamp(-2,2),reduction='none')
            per_video=(per_frame*mask).sum(1)/lengths
            aux=per_video[positive].mean()
    return event+.25*aux,event,aux


def pack_tensor(tensor):
    import numpy as np
    array=tensor.detach().cpu().numpy()
    if array.dtype.kind in 'iu':dtype='<i8';array=array.astype(dtype)
    else:dtype='<f4';array=array.astype(dtype)
    return dict(dtype=dtype,shape=list(array.shape),base64=base64.b64encode(array.tobytes()).decode('ascii'))


def unpack_state(state):
    import torch
    import numpy as np
    return {name:torch.from_numpy(np.frombuffer(base64.b64decode(value['base64']),dtype=value['dtype']).reshape(value['shape']).copy()) for name,value in state.items()}
