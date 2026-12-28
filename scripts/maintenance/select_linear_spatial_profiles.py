"""Same VAL selection, with unconditional pre-Final evidence preservation."""
def choose(items,records,bank,definitions,background,thresholds=None,evidence_out=None):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    from src.cloud_scene_evaluation import score_record,metrics
    from src.window_study_inference import parse_profile
    if any(i['role']!='validation' for i in items):raise ValueError('Only validation may choose profiles')
    thresholds=[.01,.03,.10,.30,.50,.70,.90,.97] if thresholds is None else list(thresholds);grid={};probes={}
    if not thresholds or any(not 0<t<1 for t in thresholds) or len(set(thresholds))!=len(thresholds):raise ValueError('Invalid preregistered threshold grid')
    bg=[a for a in background['records'] if a['role']=='validation']
    if len(bg)!=30:raise ValueError('Validation sparse probe population changed')
    for name,values in bank.items():
        for high in thresholds:
            for cooldown in [0.,1.5,3.]:
                for decision in ['level','causal_peak']:
                    key=f'{name}/p{high:.2f}/c{cooldown:.1f}/phase0/{decision}';scored=[]
                    for item in items:
                        s,_=score_record(item,records[item['video_id']],values[item['video_id']]['probabilities'],high,cooldown,decision=decision);scored.append(s)
                    grid[key]=metrics(scored)
                    probes[key]=dict(points=30,score_positive_points=sum(values[a['video_id']]['probabilities'][a['cache_observation_index']]>=high for a in bg),mature_context_points=sum(a['cache_observation_index']+1>=18 for a in bg) if definitions[name]['operator']=='salience' else 30,scope='Exact assistant-reviewed points only. Score-positive fraction is not event FP/hour, and adds no negative exposure; local-salience startup exclusions disclosed.')
    def fraction(k):return probes[k]['score_positive_points']/30
    def rate(k):return grid[k]['false_alerts_per_hour'] if grid[k]['false_alerts_per_hour'] is not None else float('inf')
    def p_rank(k):return grid[k]['f1'] or 0.,-rate(k),-fraction(k),grid[k]['recall'] or 0.
    eligible=[k for k in grid if definitions[k.split('/')[0]]['eligible_primary'] and definitions[k.split('/')[0]]['eligible_secondary']]
    primary=max(eligible,key=p_rank);secondary_eligible=[k for k in eligible if (grid[k]['recall'] or 0.)>=.4]
    if evidence_out is not None:
        import json
        from pathlib import Path
        values={'preselection_grid.json':grid,'preselection_background_probes.json':probes,'preselection_summary.json':dict(primary_key=primary,primary_metrics=grid[primary],maximum_validation_recall=max((m['recall'] or 0.) for m in grid.values()),secondary_eligible_profiles=len(secondary_eligible),held_reads=0)}
        for name,value in values.items():
            with (Path(evidence_out)/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
    if not secondary_eligible:raise ValueError('No registered Secondary satisfies VAL Recall>=0.40; do not lower the floor on final')
    secondary=max(secondary_eligible,key=lambda k:(-rate(k),-fraction(k),grid[k]['precision'] or 0.,grid[k]['f1'] or 0.,grid[k]['recall'] or 0.))
    controls=[k for k in grid if not definitions[k.split('/')[0]]['eligible_primary']]
    control=max(controls,key=p_rank)
    selected=dict(primary=parse_profile(primary),secondary=parse_profile(secondary),primary_key=primary,secondary_key=secondary,primary_metrics=grid[primary],secondary_metrics=grid[secondary],nonvisual_best_validation=dict(key=control,metrics=grid[control],eligible_primary=False,eligible_secondary=False),selection='Primary max validation Strict F1, lower normal FP/h, lower sparse BG score-positive fraction, Recall. Secondary minimum normal FP/h with Recall>=0.40, lower BG fraction, Precision/F1/Recall. Same finite grid, all3seeds, no source rule/one-event cap/test-tuned weighting.')
    profiles={'Primary':selected['primary'],'Secondary':selected['secondary']}
    for name in bank:
        key=max((k for k in grid if k.startswith(name+'/')),key=p_rank);profiles['diagnostic__'+name]=parse_profile(key)
    return selected,profiles,grid,probes
