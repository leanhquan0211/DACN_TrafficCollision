"""Prospective confirmation-aligned event-set likelihood, not dense frame labels."""
from __future__ import annotations


def joint_window_nll(logits,valid_pairs,allowed_pairs,positive,reduction='mean'):
    """Categorical null/event-time loss on two-observation confirmation candidates.

    Masks come from development labels/native clocks and are never model inputs.
    A normal clip selects only null. A positive selects a set of allowed event
    times; an empty positive set is censored, never silently changed to normal.
    """
    import torch
    if logits.ndim!=2 or logits.shape!=valid_pairs.shape or logits.shape!=allowed_pairs.shape:raise ValueError('Joint-window tensor/mask shape mismatch')
    if valid_pairs.dtype!=torch.bool or allowed_pairs.dtype!=torch.bool or positive.dtype!=torch.bool:raise ValueError('Masks/positive indicators must be boolean')
    if positive.shape!=(logits.shape[0],) or logits.shape[1]<1:raise ValueError('Invalid event sequence dimensions')
    if torch.any(valid_pairs[:,0]) or torch.any(allowed_pairs&~valid_pairs):raise ValueError('Startup/padding or invalid pair marked as an event candidate')
    if torch.any(positive&~allowed_pairs.any(dim=1)):raise ValueError('CENSORED_POSITIVE_NO_CONFIRMATION_OPPORTUNITY')
    if torch.any((~positive)[:,None]&allowed_pairs):raise ValueError('Normal clips cannot have a positive event-time target')
    candidate=torch.minimum(logits[:,:-1],logits[:,1:])
    candidate=candidate.masked_fill(~valid_pairs[:,1:],-float('inf'))
    null=logits.new_zeros((logits.shape[0],1))
    partition=torch.logsumexp(torch.cat([null,candidate],dim=1),dim=1)
    # Normal rows keep a finite null numerator, avoiding logsumexp(all -inf).
    target_null=null.masked_fill(positive[:,None],-float('inf'))
    target_candidate=candidate.masked_fill(~allowed_pairs[:,1:],-float('inf'))
    numerator=torch.logsumexp(torch.cat([target_null,target_candidate],dim=1),dim=1)
    per_video=partition-numerator
    if reduction=='none':return per_video
    if reduction=='mean':return per_video.mean()
    if reduction=='balanced':
        if not torch.any(positive) or not torch.any(~positive):raise ValueError('Balanced batch requires both classes')
        return .5*(per_video[positive].mean()+per_video[~positive].mean())
    raise ValueError('Unknown event reduction '+str(reduction))


def native_pair_masks(record,impact_s=None):
    """Label-side masks only. No cache mutation, GT-dependent input sampling or EOF insertion."""
    indices=record['frame_indices'];native=record['native_pts_s'];times=[native[i] for i in indices]
    import math
    if not times or any(not math.isfinite(t) for t in times) or any(indices[i]<=indices[i-1] or times[i]<=times[i-1] for i in range(1,len(times))):raise ValueError('Empty/nonfinite/noncausal source observations')
    if len(times)!=len(record['timestamps_s']) or any(abs(t-s)>1e-6 for t,s in zip(times,record['timestamps_s'])):raise ValueError('Native/sample clock mismatch')
    valid=[False]+[times[i]-times[i-1]+1e-9>=.04 for i in range(1,len(times))]
    allowed=[v and impact_s-1e-8<=t<=impact_s+.5+1e-8 for v,t in zip(valid,times)] if impact_s is not None else [False]*len(times)
    return valid,allowed
