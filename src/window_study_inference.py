"""Named seed ensembles and validation-only rate-aware secondary selection."""
from __future__ import annotations


def predict_device(records,checkpoints,device='cpu'):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    import torch
    import base64
    from src.multimodal_temporal_heads import features,make_head,unpack_state
    output={}
    for checkpoint in checkpoints:
        key=(checkpoint['mode'],checkpoint['seed']);model=make_head(key[0],checkpoint['hidden']).float().to(device).eval();model.load_state_dict(unpack_state(checkpoint['state']))
        mean=np.frombuffer(base64.b64decode(checkpoint['scaler_mean_b64']),dtype='<f8');scale=np.frombuffer(base64.b64decode(checkpoint['scaler_scale_b64']),dtype='<f8');bank={}
        with torch.inference_mode():
            for vid,record in records.items():
                x=torch.from_numpy(np.clip((features(record)-mean)/scale,-10,10).astype(np.float32))[None].to(device);logits,phase=model(x)
                bank[vid]=dict(probabilities=torch.sigmoid(logits[0]).cpu().tolist(),logits=logits[0].cpu().tolist(),phase_s=phase[0].cpu().tolist() if phase is not None else None)
        output[key]=bank;del model
        if str(device).startswith('cuda'):torch.cuda.empty_cache()
    return output


def mean_signals(members):
    import numpy as np
    output={}
    for vid in members[0]:
        values=[member[vid] for member in members];phase=[r['phase_s'] for r in values if r.get('phase_s') is not None]
        output[vid]=dict(probabilities=np.mean([r['probabilities'] for r in values],axis=0).tolist(),phase_s=np.mean(phase,axis=0).tolist() if phase else None)
    return output


def study_ensembles(predictions,arms,modes,seeds,baseline,clock):
    output={'baseline_v079':baseline,'clock_gru':clock};definitions={}
    for arm in arms:
        for mode in modes:
            name=arm+'__'+mode;members=[(arm,mode,seed) for seed in seeds]
            output[name]=mean_signals([predictions[key] for key in members]);definitions[name]=[list(k) for k in members]
        if len(modes)>1:
            name=arm+'__equal_mix';members=[(arm,mode,seed) for mode in modes for seed in seeds]
            output[name]=mean_signals([predictions[key] for key in members]);definitions[name]=[list(k) for k in members]
    return output,definitions


def parse_profile(key):
    name,high,cooldown,phase,decision=key.split('/')
    return dict(ensemble=name,high=float(high[1:]),cooldown_s=float(cooldown[1:]),phase_gate=bool(int(phase[-1])),decision=decision)


def select_rate_secondary(selection,grid,minimum_recall=.4):
    eligible=[key for key,value in grid.items() if not key.startswith('clock_gru/') and (value['recall'] or 0.)>=minimum_recall]
    if not eligible:raise ValueError('No validation operating point satisfies the preregistered Recall floor; do not lower it on final')
    def rank(key):
        value=grid[key];profile=parse_profile(key)
        return (-(value['false_alerts_per_hour'] if value['false_alerts_per_hour'] is not None else float('inf')),value['precision'] or 0.,value['f1'] or 0.,value['recall'] or 0.,profile['high'],profile['cooldown_s'])
    key=max(eligible,key=rank)
    return {**selection,'secondary':parse_profile(key),'secondary_key':key,'secondary_metrics':grid[key],
        'selection':'Primary maximum validation StrictF1, then lower normalFP/hour, then Recall. Secondary minimum validation normalFP/hour subject Recall>=0.40, then Precision/F1/Recall, then higher threshold/cooldown. Clock-only excluded. All profiles frozen before final.',
        'secondary_policy':dict(minimum_recall=minimum_recall,reason='Necessary recall for F1>0.50 is >1/3 even at Precision1;0.40 adds a modest margin. Observed normal alarms are prioritized because current validation has high alarms/hour. This is not a low-rate confidence guarantee from107.28seconds.')}
