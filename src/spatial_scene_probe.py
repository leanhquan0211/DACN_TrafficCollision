"""Frozen generic P3 maps and region-supervised causal spatial MIL engineering."""
from __future__ import annotations
from collections import deque


def roi_mask(box,height,width,device='cpu'):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import math
    import torch
    if len(box)!=4 or any(not math.isfinite(v) or not 0<=v<=1 for v in box) or box[0]>=box[2] or box[1]>=box[3]:raise ValueError('Invalid normalized weak author ROI')
    x0=min(width-1,int(math.floor(box[0]*width)));y0=min(height-1,int(math.floor(box[1]*height)));x1=min(width,max(x0+1,int(math.ceil(box[2]*width))));y1=min(height,max(y0+1,int(math.ceil(box[3]*height))));mask=torch.zeros(height,width,dtype=torch.bool,device=device);mask[y0:y1,x0:x1]=True;return mask


def spatial_input(x,spatial_policy):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    from torch.nn import functional as F
    if spatial_policy=='local':return x
    if spatial_policy=='pooled2x2':return F.interpolate(F.adaptive_avg_pool2d(x,(2,2)),size=x.shape[-2:],mode='nearest')
    raise ValueError('Unknown preregistered spatial policy')


def make_head(spatial_policy):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import torch
    from torch import nn
    if spatial_policy not in ['local','pooled2x2']:raise ValueError('Unknown spatial policy')
    class PixelNorm(nn.Module):
        def __init__(self,n):super().__init__();self.norm=nn.LayerNorm(n)
        def forward(self,x):return self.norm(x.permute(0,2,3,1)).permute(0,3,1,2)
    class Head(nn.Module):
        def __init__(self):
            super().__init__();self.net=nn.Sequential(nn.Conv2d(128,32,3,padding=1),PixelNorm(32),nn.ReLU(),nn.Conv2d(32,16,3,padding=1),PixelNorm(16),nn.ReLU(),nn.Conv2d(16,1,1))
        def forward(self,x):return self.net(spatial_input(x,spatial_policy)).squeeze(1)
    return Head()


def regional_mil_loss(logits,positive,region_masks):
    import torch
    from torch.nn import functional as F
    if logits.shape!=region_masks.shape or region_masks.dtype!=torch.bool or positive.dtype!=torch.bool or positive.shape!=(len(logits),):raise ValueError('Spatial MIL label/mask shapes differ')
    if torch.any(positive&~region_masks.flatten(1).any(1)):raise ValueError('Positive spatial target cannot be empty')
    if not torch.any(positive) or not torch.any(~positive):raise ValueError('Balanced engineering batch needs both classes')
    selected=logits[positive].masked_fill(~region_masks[positive],-float('inf')).flatten(1).amax(1);negative=logits[~positive].flatten(1).amax(1)
    return .5*F.softplus(-selected).mean()+.5*F.softplus(negative).mean()


class CausalMapState:
    def __init__(self,history_context_frames=18,max_gap_s=.25):
        if history_context_frames!=18:raise ValueError('Keep18observations including derivative predecessors')
        self.history=deque(maxlen=history_context_frames);self.max_gap=max_gap_s
    def step(self,current,timestamp_s):
        from src.training_platform_guard import require_kaggle_compute
        require_kaggle_compute()
        import math
        import torch
        t=float(timestamp_s)
        if not math.isfinite(t) or self.history and t<=self.history[-1][0]:raise ValueError('Noncausal map clock')
        if self.history and t-self.history[-1][0]>self.max_gap:self.history.clear()
        derivative=(current-self.history[-1][1])/(t-self.history[-1][0]) if self.history else torch.zeros_like(current);valid=bool(self.history);self.history.append((t,current.detach()));return torch.cat([current,derivative],dim=0),valid


class FrozenP3:
    def __init__(self,weight,device):
        from src.training_platform_guard import require_kaggle_compute
        require_kaggle_compute()
        import hashlib
        from pathlib import Path
        import torch
        from ultralytics import YOLO
        with Path(weight).open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!='f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36':raise ValueError('Only generic frozen COCO allowed, never project B0')
        model=YOLO(str(weight)).model.float().to(device).eval();self.layers=torch.nn.Sequential(*list(model.model)[:5]).eval();self.layers.requires_grad_(False);self.device=torch.device(device)
    def __call__(self,raw,size):
        import numpy as np
        import torch
        from torch.nn import functional as F
        if size not in [640,960] or len(raw)!=960*960*3:raise ValueError('Unregistered P3 input')
        # Prepare a fixed FP32 RGB tensor on Kaggle CPU before transferring backend.
        array=np.frombuffer(raw,np.uint8).reshape(960,960,3).copy();x=torch.from_numpy(array).permute(2,0,1).flip(0).float().div(255.)[None]
        if size!=960:x=F.interpolate(x,size=(size,size),mode='bilinear',align_corners=False)
        if self.layers.training or any(p.requires_grad for p in self.layers.parameters()):raise ValueError('Frozen encoder accidentally switched to fitting')
        with torch.no_grad():result=self.layers(x.to(self.device))[0]
        if result.shape!=(64,size//8,size//8):raise ValueError('Unexpected frozen P3 architecture')
        return result
