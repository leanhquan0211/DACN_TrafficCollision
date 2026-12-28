"""Frozen metric/reporting policy wrapped for checkpoint continuation on Kaggle.

The reporting body comes from the executed v079 capsule; no selection or fitting.
"""
from __future__ import annotations
import gzip
import json
from src.training_platform_guard import require_kaggle_compute
from scripts.maintenance.kaggle_multimodal_pipeline import sha,new_json,predict,ensembles,score_profiles

ORIGINAL_PIPELINE_SHA256='46de4c4e3e6702ba2b7d8d6cba1a9189de19635cedb3b898a0cc30fe4a9e037a'


def evaluate_locked_final(args,final,final_records,checkpoints,config,profiles,selection,lock_path,out,provenance=None,bank_override=None):
    require_kaggle_compute()
    locked=json.loads(lock_path.read_text())
    if locked['status']!='LOCKED_BEFORE_FINAL_MEDIA_READ' or locked['test_feature_reads_for_selection']!=0:
        raise ValueError('Final scoring requires the original untuned validation lock')
    if bank_override is None:
        predictions=predict(final_records,checkpoints);bank,_=ensembles(predictions,config['modes'],config['seeds'])
    else:bank=bank_override
    evaluation=out/'final';evaluation.mkdir();cohorts={};all_predictions={}
    for cohort,ids in final['cohorts'].items():
        cohort_items=[r for r in final['records'] if r['video_id'] in set(ids)]
        scored=score_profiles(cohort_items,final_records,bank,profiles);cohorts[cohort]={k:v['metrics'] for k,v in scored.items()}
        expected={'v033_cohort_c_strict':(26,76,3662.0535278874136),'e4_new_test_full':(217,9,237.24),'e4_new_test_temporal_clean':(217,3,None)}[cohort]
        for result in scored.values():
            metric=result['metrics']
            if (metric['evaluable_events'],metric['negative_videos'])!=expected[:2]:raise ValueError('Frozen final GT scope changed/censored: '+cohort)
            if expected[2] is not None and abs(metric['labeled_negative_seconds']-expected[2])>1e-6:raise ValueError('Frozen negative exposure differs: '+cohort)
        all_predictions[cohort]={k:v['predictions'] for k,v in scored.items()}
        with gzip.open(evaluation/(cohort+'_scored.jsonl.gz'),'xt',encoding='utf-8') as handle:
            for profile,result in scored.items():
                for record in result['scored']:handle.write(json.dumps(dict(profile=profile,**record))+'\n')
    cids=set(final['cohort_c_video_level_ids']);lookup={r['video_id']:r for r in final['records']};video_metrics={}
    for profile in ['Primary','Secondary']:
        p=profiles[profile];events={}
        from src.scene_visual_model import episodes_on_native_clock
        for vid in cids:
            signal=bank[p['ensemble']][vid];prob=signal['probabilities']
            if p['phase_gate']:prob=[x if 0<=t<=.75 else 0. for x,t in zip(prob,signal['phase_s'])]
            events[vid]=episodes_on_native_clock(final_records[vid],prob,final_records[vid]['native_pts_s'],p['high'],p['cooldown_s'],p['decision'])['events']
        tp=sum(bool(events[v]) and lookup[v]['is_positive'] for v in cids);fp=sum(bool(events[v]) and not lookup[v]['is_positive'] for v in cids)
        fn=sum(not events[v] and lookup[v]['is_positive'] for v in cids);tn=len(cids)-tp-fp-fn
        video_metrics[profile]=dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),accuracy=(tp+tn)/len(cids),scope='Supplementary any-emitted-event video classification, NOT strict impact metric')
    target={profile:all((cohorts[c][profile]['f1'] or 0.)>.5 for c in ['v033_cohort_c_strict','e4_new_test_full']) for profile in ['Primary','Secondary']}
    report=dict(status='FINAL_EVALUATION_COMPLETE',quality_target='StrictF1>0.50 on each requested cohort, not video accuracy',target_met=target,cohorts=cohorts,cohort_c_video_level=video_metrics,
        validation=selection,lock_sha256=sha(lock_path),training_platform='Kaggle GPU',local_heavy_computation=False,
        scope='Consumed v033C102strict/107video and E4new226 plus220legacy-temporal-clean reference subsets. Not an untouched independent test. Selection and thresholds frozen before new final feature reads; sparse positive outside-window alerts stay unknown under the original protocol.',
        limitations='Author scene points/normals not uniformly human gold. Physical camera independence provisional. New pipeline includes different canonical RGB preprocessing, video encoder, source-clean appearance expert, labels/recipe and temporal heads; not a one-factor attribution against historicalE4. No guarantee target met.',
        source_labels='Frozen original GTframes and0.50s post-impact window; normal-video presentation-time exposure, not a certified real deployment exposure. No artificial one-event cap.')
    if provenance is not None:report['continuation']=provenance
    if provenance is not None and 'training_platform' in provenance:report['training_platform']=provenance['training_platform']
    if provenance is not None and 'limitations_override' in provenance:report['limitations']=provenance['limitations_override']
    new_json(evaluation/'final_report.json',report)
    if args.legacy is not None:
        legacy=json.loads(args.legacy.read_text())
        new_json(evaluation/'legacy_and_new_comparison.json',dict(legacy=legacy,new=cohorts,
            comparability='Same historical cohort IDs and native annotated frames, strict0.50s post-impact policy and uncappedfinite events. Legacy artifact bytes/results remain unchanged. New preprocessing/featurebackbones/data/headrecipe all differ; do not attribute all delta to one factor. All cohorts already consumed reference, not pristine tests.'))
    with gzip.open(evaluation/'final_predictions.jsonl.gz','xt',encoding='utf-8') as handle:
        for cohort,by_profile in all_predictions.items():
            for profile,by_video in by_profile.items():
                for vid,value in by_video.items():handle.write(json.dumps(dict(cohort=cohort,profile=profile,video_id=vid,**value))+'\n')
    print('FINAL_COMPLETE',json.dumps(dict(target_met=target,primary={c:v['Primary'] for c,v in cohorts.items()})),flush=True)
    return report
