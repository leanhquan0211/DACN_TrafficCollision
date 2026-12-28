"""Explicit correction of known camera exposure; no global independence claim."""
from __future__ import annotations

ALLOWED_MODES=['yolo_frame','yolo_gru','video_gru','generic_gru']
BLOCKED_TRAIN_IDS={'20220620_acci-bg41'}
STUDY_ARMS=['point_common','joint_window','joint_balanced']


def training_partition(value,training_only=False):
    if value is None:return list(STUDY_ARMS)
    arms=value.split(',')
    if not training_only or not arms or len(set(arms))!=len(arms) or any(a not in STUDY_ARMS for a in arms):raise ValueError('Explicit registered training-only arm partition required')
    return arms


def validate_corrected_development(original,current):
    expected=[r for r in original if r['video_id'] not in BLOCKED_TRAIN_IDS]
    if current!=expected:raise ValueError('Corrected release must be precisely original minus camera-exposed training video')
    if any(r['video_id'] in BLOCKED_TRAIN_IDS for r in current):raise ValueError('Confirmed protected camera entered fitting')
    removed=[r for r in original if r['video_id'] in BLOCKED_TRAIN_IDS]
    if len(removed)!=1 or removed[0]['role']!='training' or removed[0]['source']!=['TAD','20220620_acci-bg41']:raise ValueError('Unexpected camera-exclusion lineage')
    return dict(removed_video_ids=sorted(BLOCKED_TRAIN_IDS),new_negative_labels=0,old_rows_unchanged=True,global_camera_independence_certified=False)


def validate_generic_modes(modes):
    if not modes or len(set(modes))!=len(modes) or any(m not in ALLOWED_MODES for m in modes):raise ValueError('Expert/fusion/unknown models forbidden in corrected generic study')


def study_bank(predictions,arms,modes,seeds,clock):
    import numpy as np
    from src.window_study_inference import mean_signals
    from src.causal_score_contrast import contrast_scores
    bank={'clock_gru':clock};definitions={}
    for arm in arms:
        groups={m:[(arm,m,s) for s in seeds] for m in modes}
        if len(modes)>1:groups['equal_mix']=[(arm,m,s) for m in modes for s in seeds]
        for group,members in groups.items():
            for tau in [None,.5,1.,2.,4.]:
                name=arm+'__'+group+('__raw' if tau is None else '__contrast'+str(tau));values={}
                for vid in clock:
                    signals=[predictions[k][vid] for k in members]
                    if tau is None:scores=np.mean([s['probabilities'] for s in signals],axis=0).tolist()
                    else:scores=np.mean([contrast_scores(s['logits'],s['timestamps_s'],tau) for s in signals],axis=0).tolist()
                    values[vid]=dict(probabilities=scores,phase_s=None)
                bank[name]=values;definitions[name]=dict(members=[list(k) for k in members],tau_s=tau,clean_B0_gate=False)
    return bank,definitions
