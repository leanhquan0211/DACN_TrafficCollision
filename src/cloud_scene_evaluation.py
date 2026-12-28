"""Shared native-clock scene scoring and validation-only operating-point lock."""
from __future__ import annotations
import math
from src.expanded_event_evaluator import score_episode_window,aggregate
from src.scene_visual_model import episodes_on_native_clock


def score_record(item,record,probabilities,high,cooldown_s=0.,phase=None,phase_gate=False,decision='level'):
    values=list(probabilities)
    if phase_gate:
        if phase is None:raise ValueError('Phase gate requires predicted phase')
        values=[p if 0.<=q<=.75 else 0. for p,q in zip(values,phase)]
    native=record['native_pts_s'];prediction=episodes_on_native_clock(record,values,native,high,cooldown_s,decision)
    positive=item.get('is_positive',item['status']=='accepted_point')
    spec=dict(id=item['video_id'],dataset=item['source'][0],label='point' if positive else 'negative',
        duration_seconds=float(item.get('declared_duration_s') or item.get('duration_s') or (native[-1]+(native[-1]-native[-2] if len(native)>1 else .04))),
        verified_fps=item['source'][0]=='UA-DETRAC')
    if positive:
        onset=item.get('point_frame',item.get('impact_frame'))
        if onset is None:raise ValueError('Native annotated impact frame missing')
        onset=int(onset)
        if not 0<=onset<len(native):raise ValueError('Annotated impact outside native video')
        expected=item.get('point_timestamp_s')
        if expected is not None and abs(float(expected)-native[onset])>1e-6:raise ValueError('Annotated native clock mismatch')
        spec.update(onset=onset,event_id=item['video_id']+'_impact')
    result=score_episode_window(spec,native,prediction['active_flags'],prediction['events'],dict(impact_detection_post_s=.5,interval_post_grace_s=0.,early_window_s=0.))
    return {**spec,'methods':{'m':result}},prediction


def metrics(scored):
    result=aggregate(scored,'m');datasets={}
    for dataset in sorted({s['dataset'] for s in scored}):
        negatives=[s for s in scored if s['dataset']==dataset and s['label']=='negative'];seconds=sum(s['duration_seconds'] for s in negatives)
        false=sum(a['classification']=='fp' for s in negatives for a in s['methods']['m']['alerts'])
        datasets[dataset]=dict(negative_videos=len(negatives),negative_seconds=seconds,false_alerts=false,fp_per_hour=false*3600/seconds if seconds else None)
    result['negative_exposure_by_dataset']=datasets
    return result


def choose_validation(items,records,ensemble):
    """No final-cohort inputs accepted. Fixed finite grid, no one-event cap."""
    if any(i['role']!='validation' for i in items):raise ValueError('Only validation allowed for selection')
    thresholds=[.01,.03,.10,.30,.50,.70,.90,.97];cooldowns=[0.,1.5,3.];grid={};configs={}
    for name,bank in ensemble.items():
        for high in thresholds:
            for cooldown in cooldowns:
                for phase_gate in ([False,True] if all(v.get('phase_s') is not None for v in bank.values()) else [False]):
                    for decision in ['level','causal_peak']:
                        key=f'{name}/p{high:.2f}/c{cooldown:.1f}/phase{int(phase_gate)}/{decision}';scored=[]
                        for item in items:
                            value=bank[item['video_id']];score,_=score_record(item,records[item['video_id']],value['probabilities'],high,cooldown,value.get('phase_s'),phase_gate,decision);scored.append(score)
                        grid[key]=metrics(scored);configs[key]=dict(ensemble=name,high=high,cooldown_s=cooldown,phase_gate=phase_gate,decision=decision,confirm_frames=2,min_confirm_s=.04,require_confirm_elapsed=True,rearm_s=.15)
    def rank(key):
        value=grid[key];return value['f1'] or 0.,-(value['false_alerts_per_hour'] if value['false_alerts_per_hour'] is not None else float('inf')),value['recall'] or 0.
    eligible=[key for key in grid if not key.startswith('clock_gru/')]
    primary=max(eligible,key=rank);minimum_recall=.8*(grid[primary]['recall'] or 0.)
    secondary=max((k for k in eligible if (grid[k]['recall'] or 0.)>=minimum_recall),key=lambda k:((grid[k]['precision'] or 0.),-(grid[k]['false_alerts_per_hour'] or 0.),grid[k]['f1'] or 0.))
    clock=max((key for key in grid if key.startswith('clock_gru/')),key=rank)
    return dict(primary=configs[primary],secondary=configs[secondary],primary_key=primary,secondary_key=secondary,
        primary_metrics=grid[primary],secondary_metrics=grid[secondary],clock_only_best=grid[clock],clock_key=clock,
        selection='Maximum strict F1, then lower normal-video FP/hour, then higher Recall; deterministic grid order. Secondary max Precision subject recall>=80%Primary. No test feature/probability/label enters selection.',grid=grid)
