"""JSON/base64 recovery-state codec; never pickle or execute checkpoint content."""
from __future__ import annotations
import base64


def encode(value):
    import numpy as np
    import torch
    if torch.is_tensor(value):
        a=value.detach().cpu().numpy();return {'tensor':dict(dtype=a.dtype.str,shape=list(a.shape),base64=base64.b64encode(a.tobytes()).decode('ascii'))}
    if isinstance(value,np.ndarray):return {'ndarray':dict(dtype=value.dtype.str,shape=list(value.shape),base64=base64.b64encode(value.tobytes()).decode('ascii'))}
    if isinstance(value,dict):return {'mapping':[[encode(k),encode(v)] for k,v in value.items()]}
    if isinstance(value,tuple):return {'tuple':[encode(v) for v in value]}
    if isinstance(value,list):return [encode(v) for v in value]
    if value is None or isinstance(value,(bool,int,float,str)):return value
    raise TypeError('Unsupported recovery value '+type(value).__name__)


def decode(value):
    import numpy as np
    import torch
    if isinstance(value,list):return [decode(v) for v in value]
    if not isinstance(value,dict):return value
    if 'tensor' in value or 'ndarray' in value:
        r=value.get('tensor',value.get('ndarray'));a=np.frombuffer(base64.b64decode(r['base64'],validate=True),dtype=r['dtype']).reshape(r['shape']).copy();return torch.from_numpy(a) if 'tensor' in value else a
    if 'mapping' in value:return {decode(k):decode(v) for k,v in value['mapping']}
    if 'tuple' in value:return tuple(decode(v) for v in value['tuple'])
    raise ValueError('Unknown recovery-state object')
