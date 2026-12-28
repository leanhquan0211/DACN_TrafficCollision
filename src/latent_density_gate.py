"""Training-only Gaussian gate on frozen causal hidden states, never source IDs."""
from __future__ import annotations


def fit_density(positives, normal_clips, shrink=.1):
    from src.training_platform_guard import require_kaggle_training
    require_kaggle_training()
    import numpy as np
    p=np.asarray(positives,np.float64);clips=[np.asarray(x,np.float64) for x in normal_clips]
    if p.ndim!=2 or len(p)<2 or not clips or not 0<shrink<=1:raise ValueError('Invalid density fit')
    if any(x.ndim!=2 or x.shape[1]!=p.shape[1] or not len(x) for x in clips):raise ValueError('Invalid normal hidden states')
    if not np.isfinite(p).all() or any(not np.isfinite(x).all() for x in clips):raise ValueError('Nonfinite density input')
    mp=p.mean(0);mn=np.mean([x.mean(0) for x in clips],axis=0)
    cp=(p-mp).T@(p-mp)/len(p);cn=np.mean([(x-mn).T@(x-mn)/len(x) for x in clips],axis=0)
    cov=.5*(cp+cn);scale=max(float(np.trace(cov)/len(mp)),1e-8)
    cov=(1-shrink)*cov+shrink*scale*np.eye(len(mp));precision=np.linalg.inv(cov)
    model=dict(positive_mean=mp.tolist(),normal_mean=mn.tolist(),precision=precision.tolist(),shrink=shrink,positive_points=len(p),normal_clips=len(clips),class_weight=.5,normal_clip_equal_weight=True)
    d,margin=density_distances(p,model)
    model['positive_distance_scale']=max(float(np.median(d)),1e-8)
    model['margin_scale']=max(float(np.std(margin)),1e-8)
    return model


def density_distances(hidden,model):
    import numpy as np
    x=np.asarray(hidden,np.float64);precision=np.asarray(model['precision'])
    if x.ndim!=2 or not np.isfinite(x).all():raise ValueError('Invalid hidden states')
    a=x-np.asarray(model['positive_mean']);b=x-np.asarray(model['normal_mean'])
    dp=np.einsum('ij,jk,ik->i',a,precision,a);dn=np.einsum('ij,jk,ik->i',b,precision,b)
    return np.maximum(dp,0.),dn-dp


def ensemble_density(hidden_by_seed,models):
    import numpy as np
    if set(hidden_by_seed)!=set(models):raise ValueError('Missing density ensemble member')
    pairs=[density_distances(hidden_by_seed[s],models[s]) for s in sorted(models)]
    distance=np.mean([pair[0]/models[s]['positive_distance_scale'] for s,pair in zip(sorted(models),pairs)],axis=0)
    margin=np.mean([pair[1]/models[s]['margin_scale'] for s,pair in zip(sorted(models),pairs)],axis=0)
    return distance,margin


def gate_scores(scores,distance,margin,maximum_distance=None,minimum_margin=None):
    import numpy as np
    p=np.asarray(scores,np.float64);d=np.asarray(distance);m=np.asarray(margin)
    if p.shape!=d.shape or p.shape!=m.shape or not np.isfinite(np.concatenate([p,d,m])).all():raise ValueError('Density gate shape/finite error')
    keep=np.ones(len(p),dtype=bool)
    if maximum_distance is not None:keep&=d<=maximum_distance
    if minimum_margin is not None:keep&=m>=minimum_margin
    return np.where(keep,p,0.).tolist()


def predict_hidden(records,checkpoints,device='cpu'):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import base64
    import numpy as np
    import torch
    from src.multimodal_temporal_heads import features,make_head,unpack_state
    output={};states={}
    for checkpoint in checkpoints:
        key=(checkpoint['mode'],checkpoint['seed']);model=make_head(key[0],checkpoint['hidden']).float().to(device).eval();model.load_state_dict(unpack_state(checkpoint['state']))
        mean=np.frombuffer(base64.b64decode(checkpoint['scaler_mean_b64']),dtype='<f8');scale=np.frombuffer(base64.b64decode(checkpoint['scaler_scale_b64']),dtype='<f8');bank={};latent={};captured=[]
        hook=model.event.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
        with torch.inference_mode():
            for vid,r in records.items():
                captured.clear();x=torch.from_numpy(np.clip((features(r)-mean)/scale,-10,10).astype(np.float32))[None].to(device);logits,phase=model(x)
                if len(captured)!=1:raise ValueError('Expected one causal event hidden-state stream')
                latent[vid]=captured[0][0].cpu().numpy().copy();bank[vid]=dict(probabilities=torch.sigmoid(logits[0]).cpu().tolist(),logits=logits[0].cpu().tolist(),phase_s=phase[0].cpu().tolist() if phase is not None else None)
        hook.remove();output[key]=bank;states[key]=latent
    return output,states
