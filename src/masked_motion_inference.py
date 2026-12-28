"""Generic-only cloud inference and preregistered causal score candidates."""
from __future__ import annotations
import base64
from src.masked_generic_event import features,make_head


def predict_records(records,checkpoints,batch_size=1):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    import torch
    from src.research_state_codec import decode
    if batch_size not in [1,32]:raise ValueError('Only registered inference batch1/validation32 allowed')
    items=list(records.items());raw={vid:features(r) for vid,r in items};output={}
    for c in checkpoints:
        if c['schema']!='masked_generic_head_v1':raise ValueError('Unexpected model schema')
        model=make_head(c['mask']).eval();state=decode(c['state'])
        if not torch.equal(model.channel_mask,state['channel_mask']):raise ValueError('Checkpoint channel mask differs from declared feature boundary')
        model.load_state_dict(state)
        mean=np.frombuffer(base64.b64decode(c['scaler_mean_b64']),dtype='<f8');scale=np.frombuffer(base64.b64decode(c['scaler_scale_b64']),dtype='<f8')
        if mean.shape!=(5632,) or scale.shape!=(5632,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale<=0):raise ValueError('Invalid training-only normalization')
        bank={}
        with torch.inference_mode():
            for offset in range(0,len(items),batch_size):
                rows=items[offset:offset+batch_size];lengths=[len(raw[v]) for v,r in rows];x=torch.zeros(len(rows),max(lengths),5632)
                for j,(vid,r) in enumerate(rows):x[j,:lengths[j]]=torch.from_numpy(np.clip((raw[vid]-mean)/scale,-10,10).astype(np.float32))
                z=model(x)
                for j,(vid,r) in enumerate(rows):bank[vid]=dict(logits=z[j,:lengths[j]].tolist(),probabilities=torch.sigmoid(z[j,:lengths[j]]).tolist(),phase_s=None)
        output[(c['condition'],c['seed'])]=bank
    return output


def score_bank(predictions,records,seeds):
    """Frozen generic-only candidates; nonvisual control marked ineligible everywhere."""
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    from src.causal_score_contrast import contrast_scores
    from src.causal_local_salience import local_salience
    groups={c:[(c,s) for s in seeds] for c in ['a_bg0','a_bg1','ad_bg0','ad_bg1','time_only']}
    groups['equal_visual_mix']=[(c,s) for c in ['a_bg0','a_bg1','ad_bg0','ad_bg1'] for s in seeds]
    bank={};definitions={}
    for group,members in groups.items():
        for operator,param in [('raw',None)]+[('contrast',t) for t in [.5,1.,2.,4.]]+[('salience',t) for t in [1.,2.,4.,8.]]:
            name=group+'__'+operator+(str(param) if param is not None else '');values={}
            for vid,r in records.items():
                streams=[]
                for member in members:
                    p=predictions[member][vid]
                    stream=p['probabilities'] if operator=='raw' else contrast_scores(p['logits'],r['timestamps_s'],param) if operator=='contrast' else local_salience(p['logits'],r['timestamps_s'],param,18)
                    streams.append(stream)
                values[vid]=dict(probabilities=np.mean(streams,axis=0).tolist(),phase_s=None)
            bank[name]=values;definitions[name]=dict(members=[list(m) for m in members],operator=operator,window_or_tau_s=param,mature_observations=18 if operator=='salience' else None,eligible_primary=group!='time_only',eligible_secondary=group!='time_only',B0_inputs_or_gate=False)
    return bank,definitions
