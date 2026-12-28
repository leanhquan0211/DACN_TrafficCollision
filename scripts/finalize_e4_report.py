"""Assemble measured E4/B0 tables and observed residual errors in the sole WORKLOG."""
from __future__ import annotations
from collections import Counter
import datetime
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha,log
from src.e4_replay import CandidateGate,replay,score_video
from scripts.build_e4_temporal_release import read_cache
from scripts.evaluate_e4_factors import PLAN,VALIDATION,FINAL
from src.e4_active_scope import TEMPORAL_RELEASE,CONTROL_VERSION,E4A_VERSION,B0_RELEASE,CONTEXT_PREPARATION,CONTEXT_CACHE,B0_VERSIONS

def audit_epoch_log(folder):
    summary=json.loads((folder/'training_summary.json').read_text(encoding='utf-8'))
    with (folder/'results.csv').open(encoding='utf-8') as f:count=len(list(csv.DictReader(f)))
    if count!=summary['epochs_completed']:raise ValueError('Actual epoch count differs from CSV')
    source=[json.loads(line) for line in (folder/'epochs.jsonl').read_text(encoding='utf-8').splitlines() if line]
    unique={}
    for row in source:
        epoch=int(row['epoch'])
        if 1<=epoch<=count and epoch not in unique:unique[epoch]=row
    if set(unique)!=set(range(1,count+1)):raise ValueError('Missing actual training epoch log')
    text=''.join(json.dumps(unique[i])+'\n' for i in range(1,count+1));out=folder/'epochs_training_only.jsonl'
    if out.exists():
        if out.read_text(encoding='utf-8')!=text:raise ValueError('Canonical epoch log changed')
    else:
        with out.open('x',encoding='utf-8') as f:f.write(text)
    report=dict(actual_training_epochs=count,raw_callback_rows=len(source),excluded_non_training_or_duplicate_callbacks=len(source)-count,
        source_sha256=sha(folder/'epochs.jsonl'),csv_sha256=sha(folder/'results.csv'),canonical_sha256=sha(out),
        canonical_path=out.relative_to(ROOT).as_posix(),
        interpretation='Ultralytics may emit on_fit_epoch_end again during final best-checkpoint validation. CSV defines actual training epochs; raw callback logs are preserved, and this derived log contains exactly one line per actual epoch.')
    if not(folder/'epoch_log_validation.json').exists():write_new(folder/'epoch_log_validation.json',report)
    return report


def error_analysis(lock):
    test=json.loads((PLAN/'new_test.json').read_text(encoding='utf-8'))['videos']
    batches=json.loads((PLAN/'extraction_batches.json').read_text(encoding='utf-8'))['batches']
    c={x['video_id']:x for b in batches if b['batch_id'].startswith('e4_cohort_c') for x in b['videos']}
    for item in json.loads((ROOT/'outputs/final_evaluation/v033_locked_final_results/locked_manifests/unique_eval_videos_manifest.json').read_text(encoding='utf-8'))['videos']:
        if item['video_id'] in c:c[item['video_id']].update(item)
    items={x['video_id']:x for x in [*test,*c.values()] if x['video_id'] not in c or x.get('scope_class')!='car_to_car_collision' or x.get('strict_event_eligible')}
    failures=[];negatives=[];spec=lock['primary']
    for item in items.values():
        rows=read_cache(FINAL/'final_scores'/(item['video_id']+'.jsonl.gz'))
        prediction=replay(rows,**spec);scored=score_video(item,rows,prediction)['methods']['m']
        positive=item.get('scope_class')=='car_to_car_collision' if item.get('scope_class') else item['dataset']=='ACCIDENT'
        if positive and scored['missed']:
            onset=int(item['gt_events'][0]['corrected_impact_frame']) if item.get('gt_events') else item['accident_frame']
            impact=rows[onset]['timestamp_s'];window=[r for r in rows if impact<=r['timestamp_s']<=impact+.5+1e-8]
            gate=CandidateGate(spec.get('candidate'));routed={r['frame_index']:gate.step(r) for r in rows}
            track_count=max((len(r['b2_details']['tracks']) for r in window),default=0)
            candidate_count=sum(len(r['b2_details']['candidates']) for r in window)
            eligible_count=sum(len(routed[r['frame_index']]) for r in window)
            scored_count=sum(1 for r in window for p in r['model_scores'][spec['tag']] if tuple(p['track_ids']) in routed[r['frame_index']])
            raw_peak=max((p['score'] for r in window for p in r['model_scores'][spec['tag']] if tuple(p['track_ids']) in routed[r['frame_index']]),default=0.)
            fused_peak=max((p['score'] if r['B1']['kofn_on'] else 0. for r in window for p in r['model_scores'][spec['tag']] if tuple(p['track_ids']) in routed[r['frame_index']]),default=0.)
            reason='confirmation_dedup_cooldown_or_preimpact_episode'
            if track_count<2:reason='fewer_than_two_tracks_in_strict_window'
            elif candidate_count==0:reason='no_B2_candidates_in_strict_window'
            elif eligible_count==0:reason='candidate_refinement_rejected_window_pairs'
            elif scored_count==0:reason='no_scored_temporal_window_in_strict_window'
            elif raw_peak>=spec['high'] and fused_peak<spec['high']:reason='appearance_gate_suppressed_high_motion_scores'
            elif fused_peak<spec['high']:reason='accepted_scores_below_locked_threshold'
            failures.append(dict(video_id=item['video_id'],dataset=item['dataset'],reason=reason,impact_frame=onset,
                track_count_max=track_count,window_candidate_count=candidate_count,routed_candidate_count=eligible_count,
                scored_pair_count=scored_count,author_bbox_norm=item.get('author_bbox_norm'),
                impact_label_provenance='v033_corrected_human_point' if item.get('gt_events') else 'public_author_frame',
                raw_motion_peak=raw_peak,fused_peak=fused_peak,preimpact_events=sum(e['timestamp_s']<impact for e in prediction['events']),
                scene_suppressed=prediction['scene_suppressed'],media=item['rel_path']))
        elif not positive:
            events=prediction['events'];pairs={tuple(e['track_ids']) for e in events}
            negatives.append(dict(video_id=item['video_id'],dataset=item['dataset'],false_alerts=len(events),
                unique_tracker_pair_ids=len(pairs),b1_gate_open_fraction=sum(r['B1']['kofn_on'] for r in rows)/len(rows),
                b0_active_fraction=sum(r['B0']['active'] for r in rows)/len(rows),
                example_frame=events[0]['frame_index'] if events else None,media=item['rel_path']))
    return dict(final_primary_FN_stage_counts=dict(Counter(x['reason'] for x in failures)),FN_cases=failures,negative_cases=negatives,
        scope='Union of strict Cohort C and full requested 226-video new test; six E3-exposed TAD clips remain in this full diagnostic. Per-cohort/temporal-clean metrics are reported separately.',
        negative_FP_by_dataset={ds:sum(x['false_alerts'] for x in negatives if x['dataset']==ds) for ds in ['TAD','UA-DETRAC']},
        evidence_limits='Stage classifications use observed tracks/candidates/scores, not verified GT vehicle identity. Distinct tracker IDs do not prove distinct physical vehicle pairs. Sample-screened normals can hide contact; timing labels can be uncertain. No threshold/model/label changed after final evaluation.')


def render_cases(analysis):
    import cv2
    from PIL import Image,ImageDraw
    cases=[]
    for case in analysis['FN_cases'][:6]:cases.append((case,case['impact_frame'],'FN '+case['reason']))
    for case in sorted(analysis['negative_cases'],key=lambda x:-x['false_alerts'])[:6]:
        if case['example_frame'] is not None:cases.append((case,case['example_frame'],'FP normal-labelled clip'))
    if not cases:return None
    canvas=Image.new('RGB',(1280,((len(cases)+3)//4)*215),'#151515');draw=ImageDraw.Draw(canvas)
    for n,(case,frame,label) in enumerate(cases):
        cap=cv2.VideoCapture(str(ROOT/case['media']));cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,image=cap.read();cap.release()
        if not ok:raise RuntimeError('Cannot render actual final error frame')
        im=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        if case.get('author_bbox_norm'):
            box=case['author_bbox_norm'];overlay=ImageDraw.Draw(im);overlay.rectangle([box[0]*im.width,box[1]*im.height,box[2]*im.width,box[3]*im.height],outline='#00ffff',width=2)
        im.thumbnail((320,180));x=(n%4)*320;y=(n//4)*215
        canvas.paste(im,(x,y+35));draw.text((x+3,y+2),case['video_id'][:33],fill='white');draw.text((x+3,y+17),f'{label[:38]} f={frame}',fill='white')
    path=FINAL/'residual_error_contact_sheet.jpg'
    if path.exists():raise FileExistsError('Refusing error-image overwrite')
    canvas.save(path,quality=94);return path.name

def load_or_build_error_analysis(lock):
    receipts=sorted((FINAL/'final_scores').glob('*_score_summary.json'))
    source=dict(temporal_metrics_sha256=sha(FINAL/'temporal_final_metrics.json'),selection_sha256=sha(VALIDATION/'selection_lock.json'),
        test_manifest_sha256=sha(PLAN/'new_test.json'),
        c_manifest_sha256=sha(ROOT/'outputs/final_evaluation/v033_locked_final_results/locked_manifests/unique_eval_videos_manifest.json'),
        score_receipts_sha256=hashlib.sha256(''.join(p.name+sha(p) for p in receipts).encode('utf-8')).hexdigest(),
        replay_sources={name:sha(ROOT/'src'/name) for name in ['e4_replay.py','pair_event_decision.py','expanded_event_evaluator.py']})
    path=FINAL/'residual_error_analysis.json'
    if path.exists():
        value=json.loads(path.read_text(encoding='utf-8'))
        if value['input_lineage']!=source:raise ValueError('Error analysis inputs changed')
        if value['contact_sheet'] and sha(FINAL/value['contact_sheet'])!=value['contact_sheet_sha256']:raise ValueError('Error evidence image changed')
        return value
    value=error_analysis(lock);value['contact_sheet']=render_cases(value)
    value['contact_sheet_sha256']=sha(FINAL/value['contact_sheet']) if value['contact_sheet'] else None
    value['input_lineage']=source;value['pipeline_scope']='Locked temporal Final_Primary with frozen B0 gate; fresh B0 arms are evaluated separately.'
    value['contact_sheet_legend']='Cyan box marks the public author accident region, not verified tracker pair identity. Normal clips use existing weak/sample-reviewed labels.'
    write_new(path,value);return value


def audit_b0_cache_lineage():
    lock_path=FINAL/'b0_retrained_inference_lock.json'
    lock=json.loads(lock_path.read_text(encoding='utf-8'))
    if sha(ROOT/'scripts/evaluate_e4_b0_retrained.py')!=lock['evaluation_source_sha256'] or sha(ROOT/'src/e4_replay.py')!=lock['replay_source_sha256']:
        raise ValueError('B0 inference/replay source changed after locking')
    receipts={p.name.removesuffix('_score_summary.json'):json.loads(p.read_text(encoding='utf-8'))['frames'] for p in (FINAL/'final_scores').glob('*_score_summary.json')}
    paths=sorted((FINAL/'b0_retrained_scores').glob('*.jsonl.gz'))
    if {p.name.removesuffix('.jsonl.gz') for p in paths}!=set(receipts):raise ValueError('B0 final cache membership incomplete')
    result=dict(status='VERIFIED_COMPLETE_CACHE_MEMBERSHIP_AND_SHA',inference_lock_sha256=sha(lock_path),checkpoints=lock['checkpoints'],
        videos=len(paths),frames=sum(receipts.values()),
        frame_count_basis='Locked temporal receipts; evaluator checked appearance/motion frame indices, counts and timestamps on every video before aggregating metrics.',
        files=[dict(path=p.relative_to(FINAL).as_posix(),sha256=sha(p),bytes=p.stat().st_size,frames=receipts[p.name.removesuffix('.jsonl.gz')]) for p in paths])
    path=FINAL/'b0_inference_cache_manifest.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=result:raise ValueError('B0 completed cache changed')
    else:write_new(path,result)
    return dict(path=path.name,sha256=sha(path),videos=result['videos'],frames=result['frames'])


def main():
    temporal=json.loads((FINAL/'temporal_final_metrics.json').read_text(encoding='utf-8'))
    b0=json.loads((FINAL/'b0_retrained_final_metrics.json').read_text(encoding='utf-8'))
    lock=json.loads((VALIDATION/'selection_lock.json').read_text(encoding='utf-8'))
    parity=json.loads((FINAL/'v036_baseline_protocol_parity.json').read_text(encoding='utf-8'))
    if parity['status']!='PASSED':raise ValueError('v036 frozen baseline protocol parity incomplete')
    for method in ['B0','B1']:
        actual=temporal['cohorts']['v033_cohort_c_strict'][method+'_uncapped']
        for key in ['tp','fp','fn','censored','duplicates','evaluable_events']:
            if actual[key]!=parity['methods'][method]['actual'][key]:raise ValueError('Final frozen baseline counts differ from v036 parity evidence')
    if b0['status']!='B0_MATCHED_ARMS_FINAL_EVALUATED':raise ValueError('B0 final incomplete')
    if (FINAL/'completion.json').exists():print('E4_ALREADY_FINALIZED');return
    b0_cache_lineage=audit_b0_cache_lineage()
    analysis=load_or_build_error_analysis(lock)
    visual=json.loads((FINAL/'residual_visual_observations.json').read_text(encoding='utf-8'))
    if visual['reference_image_sha256']!=analysis['contact_sheet_sha256'] or visual['temporal_metrics_sha256']!=sha(FINAL/'temporal_final_metrics.json'):raise ValueError('Visual error observations refer to different locked evidence')
    preserved=json.loads((ROOT/'outputs/data_audits/v037_e4_screening_and_split/historical_preservation_manifest.json').read_text(encoding='utf-8'))
    changed=[x['path'] for x in preserved if not(ROOT/x['path']).is_file() or sha(ROOT/x['path'])!=x['sha256']]
    if changed:raise ValueError('Historical artifacts changed: '+str(changed[:5]))
    preparation_hashes=json.loads((ROOT/'outputs/data_audits/v045_e4_legacy_camera_governance/superseded_preparation_hashes.json').read_text(encoding='utf-8'))
    if any(sha(ROOT/x['path'])!=x['sha256'] for x in preparation_hashes):raise ValueError('Superseded preparation artifact changed')
    checkpoint_lock=json.loads((ROOT/'outputs/data_audits/v032_final_eval_scope_lock/locked_checkpoint_hashes.json').read_text(encoding='utf-8'))
    for path,digest in checkpoint_lock.items():
        if sha(ROOT/path)!=digest:raise ValueError('Frozen checkpoint changed: '+path)
    historical_config=json.loads((ROOT/'configs/final_locked_evaluation_v1.json').read_text(encoding='utf-8'))
    scaler_checks={}
    for name,info in historical_config['checkpoints'].items():
        if 'scaler_sha256' not in info:continue
        path=Path(info['path']);path=path.with_name(path.stem.removesuffix('_best')+'_scaler.json')
        if sha(ROOT/path)!=info['scaler_sha256']:raise ValueError('Frozen scaler changed: '+str(path))
        scaler_checks[name]=str(path)
    historical_path=ROOT/'outputs/final_evaluation/v033_locked_final_results/final_eval_aggregated_v033.json'
    historical_all=json.loads(historical_path.read_text(encoding='utf-8'))
    historical=historical_all['cohort_c_strict_combined_neg_76']
    historical_reference={name:historical[name] for name in ['E3_T0_last','E3_T0_agg','E3_B3_GRU','E3_B3_TimeAware','Primary_F0_AND_B3_GRU_thr0.60','Secondary_F3_OOF_T0_last_thr0.70']}
    mining=json.loads((ROOT/'outputs/baselines/01_b0_image_detection'/B0_VERSIONS['hardneg']/'negative_selection.json').read_text(encoding='utf-8'))
    control=json.loads((ROOT/'outputs/baselines/01_b0_image_detection'/B0_VERSIONS['control']/'training_summary.json').read_text(encoding='utf-8'))
    hardneg=json.loads((ROOT/'outputs/baselines/01_b0_image_detection'/B0_VERSIONS['hardneg']/'training_summary.json').read_text(encoding='utf-8'))
    resume_info=hardneg.get('checkpoint_resume')
    if resume_info:
        resume_dir=ROOT/resume_info['evidence']
        resume_done=json.loads((resume_dir/'resume_completion.json').read_text(encoding='utf-8'))
        if resume_done['status']!='TRAINING_COMPLETE' or resume_done['epochs']!=hardneg['epochs_completed'] or resume_done['best_checkpoint_sha256']!=hardneg['best_checkpoint_sha256']:
            raise ValueError('Checkpoint resume completion does not match final HN run')
        resume_info={**resume_info,'receipt_sha256':sha(resume_dir/'resume_receipt.json'),'completion_sha256':sha(resume_dir/'resume_completion.json')}
    recovery=json.loads((ROOT/'outputs/system_evidence/v054_e4_hn_cuda_recovery/restart_plan.json').read_text(encoding='utf-8'))
    if hardneg['manifest_sha256']!=recovery['selected_manifest_sha256'] or control['best_checkpoint_sha256']!=recovery['control_best_sha256'] or hardneg['recipe']!=control['recipe']:raise ValueError('Serial HN recovery changed data/recipe or repeated the control')
    if mining['teacher']['test_consumed'] or mining['teacher']['smoke'] or mining['teacher']['checkpoint_sha256']!=control['best_checkpoint_sha256']:raise ValueError('Invalid clean-control mining lineage')
    union_audit=json.loads((FINAL/'fresh_model_union_split_audit.json').read_text(encoding='utf-8'))
    for arm,summary in [('control',control),('hardneg',hardneg)]:
        item=union_audit['arms'][arm]
        if union_audit['status']!='PASSED' or item['manifest_sha256']!=summary['manifest_sha256'] or any(item['source_overlap_counts'].values()):
            raise ValueError('Fresh-model cross-branch split audit failed')
    epoch_audits={version:audit_epoch_log(ROOT/'outputs/baselines/01_b0_image_detection'/version) for version in B0_VERSIONS.values()}
    tables={}
    secondary_tables={}
    for cohort,systems in temporal['cohorts'].items():
        rows={stage:systems[stage+'/Primary_F0'] for stage in ['E3','E3_repaired_control','E4a','E4b','E4c','E4d']}
        if cohort=='v033_cohort_c_strict':rows={'E3_v033_original_reference':historical['Primary_F0_AND_B3_GRU_thr0.60'],**rows}
        secondary_tables[cohort]={stage:systems[stage+'/Secondary_F3'] for stage in ['E3','E3_repaired_control','E4a','E4b','E4c','E4d']}
        rows.update(Final_Primary=systems['Final_Primary'],Final_Secondary=systems['Final_Secondary'],
            E3_Secondary_F3=systems['E3/Secondary_F3'],
            B0_frozen_uncapped=systems['B0_uncapped'],B1_frozen_uncapped=systems['B1_uncapped'],B2_motion_rules=systems['B2_motion_rules'])
        for arm in ['control','hardneg']:
            rows['B0_'+arm]=b0['cohorts'][cohort][arm+'/B0']
            rows['Fusion_'+arm]=b0['cohorts'][cohort][arm+'/Final_Primary']
        tables[cohort]=rows
    data=json.loads((TEMPORAL_RELEASE/'release.json').read_text(encoding='utf-8'))
    manifest=json.loads((PLAN/'plan_summary.json').read_text(encoding='utf-8'))
    current_protocol=json.loads((VALIDATION/'validation_protocol.json').read_text(encoding='utf-8'))
    prior_protocol=json.loads((ROOT/'outputs/shared_evaluations/v047_e4_camera_safe_validation/validation_protocol.json').read_text(encoding='utf-8'))
    unchanged_grids=all(current_protocol[k]==prior_protocol[k] for k in ['candidate_grid','event_grid','checkpoint_sha256','scaler_sha256','validation_manifest_sha256'])
    if not unchanged_grids or current_protocol['effective_context_coco_ids']!=[1,2,3,5,7]:raise ValueError('Runtime parity repair changed weights/grids/data roles')
    pilot_dir=ROOT/'outputs/system_evidence/v056_e4_kaggle_pilot_recovery'
    pilot_recovery=None
    if pilot_dir.exists():
        pilot_recovery=dict(path=pilot_dir.relative_to(ROOT).as_posix(),original_kernel='laqun0211/dacn-e4-pilot-v040',original_status='ERROR',
            cause='Kaggle auto-expanded nested gzip caches into JSONL; frozen worker expected gzip filenames.',
            recovery_kernel='laqun0211/dacn-e4-pilot-v056',
            preflight=json.loads((pilot_dir/'preflight.json').read_text(encoding='utf-8'))['status'] if (pilot_dir/'preflight.json').exists() else 'PENDING',
            submission_receipt_sha256=sha(pilot_dir/'submission_receipt.json') if (pilot_dir/'submission_receipt.json').exists() else None,
            gpu_verification=json.loads((pilot_dir/'gpu_verification.json').read_text(encoding='utf-8')) if (pilot_dir/'gpu_verification.json').exists() else None,
            scope='Recovery is a four-video engineering pilot only; completed full extraction, temporal fits, B0 fits and locked final metrics retain their actual local platform labels. No finished full batch/model was rerun on cloud.')
        pilot_state=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/kaggle_pilot_recovery_v056/watcher_status.json'
        if pilot_state.exists():
            snapshot=json.loads(pilot_state.read_text(encoding='utf-8'))
            pilot_recovery['watcher_status_at_report']={k:snapshot[k] for k in ['status','remote_status','heartbeat'] if k in snapshot}
    report=dict(status='COMPLETE_WITH_DOCUMENTED_PLATFORM_AND_EXPOSURE_LIMITS',tables=tables,
        kaggle_pilot_recovery=pilot_recovery,
        b0_final_cache_lineage=b0_cache_lineage,
        secondary_factor_tables=secondary_tables,
        runtime_context_parity_correction=dict(effective_context_coco_ids=[1,2,3,5,7],historical_training_feature_coco_ids=[2,3,5,7],
            same_trained_weights_scalers_GT_and_grids=unchanged_grids,preflight_sha256=sha(CONTEXT_PREPARATION/'preflight.json'),context_plan_sha256=sha(CONTEXT_CACHE/'context_plan.json'),
            preserved_diagnostic_path='outputs/shared_evaluations/v048_e4_camera_safe_final',
            explanation='Historical v033 runtime includes bicycle context; the legacy training extractor did not. Runtime validation/test were corrected to the locked historical context and the same validation grids re-evaluated, without refitting temporal weights or changing GT. Earlier four-class output remains a diagnostic, not the main Final result.'),
        e3_replay_vs_original_C_primary_delta={k:temporal['cohorts']['v033_cohort_c_strict']['E3/Primary_F0'][k]-historical['Primary_F0_AND_B3_GRU_thr0.60'][k] for k in ['tp','fp','fn']},
        e3_replay_limit='Frozen E3 checkpoints/scalers, runtime class scope and strict video/GT protocol match the historical definitions. Original v033 and common-cache replay are both reported. Any remaining numerical detector/tracker cache drift across environments is not attributed to E4; controlled comparisons use common-cache replay.',
        negative_exposure_hours={name:systems['Final_Primary']['labeled_negative_seconds']/3600 for name,systems in temporal['cohorts'].items()},
        cohort_c_video_level_107=dict(temporal=temporal['cohort_c_video_level_107'],b0=b0['cohort_c_video_level_107'],
            historical=historical_all['cohort_c_video_level_combined_neg_76'],
            definition='Same frozen v033 video-level scorer on all 31 positive + 76 normal clips. Any emitted event is positive; this supplementary classification metric does not measure strict impact timing or event FP/hour. Strict evaluation uses 26 timing-eligible positives + 76 negatives = 102 videos.'),
        video_manifest_counts=manifest['counts'],temporal_release=data,selection=lock,
        preserved_historical_files=len(preserved),changed_historical_files=changed,
        v036_frozen_baseline_protocol_parity=parity,
        preserved_superseded_preparation_files=len(preparation_hashes),
        verified_frozen_checkpoints=len(checkpoint_lock),verified_frozen_scalers=scaler_checks,
        v033_original_reference=dict(path=historical_path.relative_to(ROOT).as_posix(),sha256=sha(historical_path),metrics=historical_reference,
            comparison_limit='Original metrics preserved verbatim as historical reference. E3 replay in the common-cache table uses the current identical extraction/replay chain, which can differ from historical detector/tracker hardware caches; do not attribute that difference to E4.'),
        b0_clean_teacher_mining=mining,
        b0_training_epoch_log_audits=epoch_audits,
        fresh_model_union_split_audit=dict(path='fresh_model_union_split_audit.json',sha256=sha(FINAL/'fresh_model_union_split_audit.json'),status=union_audit['status']),
        b0_checkpoint_resume=resume_info,
        b0_technical_recovery=dict(failed_version='v015_e4_hardneg_matched',failed_epochs=5,final_hardneg_version=B0_VERSIONS['hardneg'],
            fresh_COCO_restart=True,completed_control_reused=True,same_data_recipe_seed=True,gpu_policy='exclusive_after_context_complete',
            evidence_sha256=sha(ROOT/'outputs/system_evidence/v054_e4_hn_cuda_recovery/failure_and_recovery.json'),
            restart_plan_sha256=sha(ROOT/'outputs/system_evidence/v054_e4_hn_cuda_recovery/restart_plan.json'),
            note='Failed cuDNN/CUDART attempt is preserved and excluded from final scores. Hardware/runtime cause was not established; recovery uses serial GPU and the same scientific protocol.'),
        data_report='8 UA-DETRAC sequences sampled visually (1024 frames, 0 collisions/aftermath observed in samples). Later camera audit v045 invalidated development-camera independence. All UA removed from train/validation; two original new UA test sequences retained, other six new sequences unused for model development. 32 protected unchanged.',
        ua_validation_limitation='FP/hour on UA validation is NA because no independent UA development camera was certified in the checked pool. TAD negatives guide selection; UA is evaluated only after locking.',
        causal_attribution='Frozen E3 vs new E3 repaired control includes source/split/selection repair. E3 repaired control vs E4a isolates adding training data with common validation/recipe. E4b and E4c each modify one factor; E4d combines them at the fixed threshold. Final calibrated Fusion threshold is an additional separate row. B0 control vs hardneg uses matched source counts/validation/initialization.',
        seed_limit='Temporal models each trained with three seeds; final event tables evaluate the checkpoint selected by validation PR-AUC/BCE, not a mean of three event evaluations. Each matched B0 arm uses the same single fixed seed. These controlled point estimates do not establish statistical significance across training seeds or deployment cameras.',
        population_limit='Constructed accident/normal clip cohorts do not reproduce accident prevalence in continuous surveillance. Event precision/F1 are conditional on these cohorts; FP/hour uses observed normal duration. Removing six exposed TAD negatives changes the temporal-clean normal exposure/mix, so compare dataset-specific UA rates as well as aggregate rates.',
        exposure_limit='217 test ACCIDENT have frozen B0 history; full test includes 6 E3-exposed TAD. Temporal-clean primary excludes these 6 TAD. New B0 matched arms use COCO initialization and exclude all test/protected sources. Cohort C remains historical with a disclosed one-source E3 overlap.',
        platform_limit='Verified local GPU fallback is labelled as local. No queued Kaggle session is claimed complete and no local throughput is claimed T4 or end-to-end streaming speed.',
        limitations=temporal['limitations'],residual_error_stage_counts=analysis['final_primary_FN_stage_counts'])
    report['residual_visual_observations']=visual
    write_new(FINAL/'final_comparison_report.json',report)
    lines=['**Hoàn tất E4–Final bằng số liệu thực chạy.** Quy mô manifest: '+json.dumps(manifest['counts'],ensure_ascii=False)+'.',
        'Release temporal thực dùng: '+json.dumps(data['counts'],ensure_ascii=False)+f'; {data["videos"]} video có cửa sổ hợp lệ. Không đồng nhất số video trong manifest với số video thực đóng góp nhãn.',
        'UA-DETRAC: 8 chuỗi/1.024 mẫu đã xem, 0 va chạm/hậu va chạm quan sát trong mẫu. v045 phát hiện camera lịch sử/camera mới chưa độc lập protected sites; loại toàn bộ UA khỏi train/validation, giữ 2 UA test đã định và 32 protected nguyên trạng, 6 chuỗi mới còn lại không dùng phát triển. FP/giờ UA validation=NA; chọn bằng TAD, UA chỉ chấm sau khóa. Không chứng nhận mọi frame/vùng che khuất.',
        'E3_repaired_control là run đối chứng mới, không thay E3 lịch sử. Chênh E3_repaired_control → E4a mới tách phần thêm dữ liệu train; E4b/c tách riêng, E4d kết hợp ở ngưỡng cố định; Final_Primary/Secondary là bước calibration riêng.',
        f'B0 control/hardneg: cùng {control["train_images"]} train/{control["val_images"]} val, COCO initialization, 0 UA dev; phân biệt frozen B0 đã phơi nhiễm test. Full new test 226 có 6 TAD đã dùng E3; primary temporal-clean 220 loại chúng. Không gọi 217 ACCIDENT là chưa phơi nhiễm B0.']
    old=historical['Primary_F0_AND_B3_GRU_thr0.60']
    lines.append('Đối chứng gốc v033 Primary F0: '+json.dumps({k:old[k] for k in ['tp','fp','fn','precision','recall','f1','false_alerts_per_hour']},ensure_ascii=False)+'. Giữ nguyên số liệu/file cũ; E3 replay trong bảng chung có cùng cache/chain hiện tại với E4, sai khác cache/hardware không được gộp công cho E4. Chi tiết cả 4 mô hình/Secondary gốc trong final_comparison_report.json.')
    for cohort,rows in tables.items():
        measure=rows['Final_Primary']
        lines.extend(['\n**'+cohort+'**',f'{measure["videos"]} video; {measure["evaluable_events"]} sự kiện đủ cửa sổ Strict, {measure["censored"]} censored do không đủ phần sau impact theo protocol; không đổi chúng thành TP/FN.',
            '\n| System | TP | FP | FN | Precision | Recall | F1 | FP/giờ |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
        for name,value in rows.items():
            fmt=lambda v:'NA' if v is None else f'{v:.4f}'
            lines.append(f'| {name} | {value["tp"]} | {value["fp"]} | {value["fn"]} | {fmt(value["precision"])} | {fmt(value["recall"])} | {fmt(value["f1"])} | {fmt(value["false_alerts_per_hour"])} |')
    lines.extend(['\nPhân rã FN theo chốt quan sát: '+json.dumps(analysis['final_primary_FN_stage_counts'],ensure_ascii=False)+'.',
        'Thời lượng âm làm mẫu số FP/giờ: '+json.dumps(report['negative_exposure_hours'],ensure_ascii=False)+' giờ. Đây là point estimates; số camera/clip âm và thời lượng ngắn giới hạn độ ổn định, không suy thành bảo đảm vận hành dài hạn.',
        'Đã xem trực tiếp '+str(visual['examples_viewed'])+' khung hình lỗi; điều kiện nhìn thấy và giới hạn được ghi trong residual_visual_observations.json. '+str(visual['decision_proxy_cases_with_preimpact_event'])+'/'+str(visual['decision_proxy_FN_cases'])+' FN thuộc nhóm quyết định có event trước impact; đây là quan sát cùng stage proxy, không phải bằng chứng nhân quả cho từng ca. Scene cooldown theo cấu hình khóa; source labels/GT/threshold giữ nguyên.',
        'Đây là lỗi theo stage từ tracks/candidates/scores; không suy thành nhãn danh tính xe vật lý hoặc nguyên nhân vật lý khi thiếu GT track. Source timing/pseudo-label noise và normal sample screening vẫn là giới hạn; không sửa GT/threshold từ test.',
        'HN v016 bị gián đoạn tiến trình sau epoch3 rồi resume cùng run từ checkpoint/optimizer/EMA và best stopper đã lưu; recipe/dữ liệu giữ nguyên. Chi tiết: '+json.dumps(hardneg.get('checkpoint_resume'),ensure_ascii=False)+'. Checkpoint Ultralytics không chứa đầy đủ trạng thái RNG nên không tuyên bố bitwise giống chạy không gián đoạn.',
        f'Kiểm lại SHA {len(preserved)}/{len(preserved)} file lịch sử, 0 thay đổi. Báo cáo JSON/ảnh/checkpoint mới: `{FINAL.relative_to(ROOT).as_posix()}`, `{TEMPORAL_RELEASE.relative_to(ROOT).as_posix()}`, T0/B3 {E4A_VERSION}/{CONTROL_VERSION} và B0 {B0_VERSIONS} canonical. Các nhánh chuẩn bị camera-shared/failed giữ nguyên, không dùng làm final. Không tạo thêm Markdown.'])
    lines.extend(['\nĐối chứng bổ sung đủ 107 video Cohort C (31 dương/76 âm), dùng nguyên scorer video-level v033; 5 dương timing-uncertain chỉ vào bảng này, không giả mốc impact để tính Strict. Video-level FP là số clip âm có cảnh báo; không đồng nhất với FP sự kiện hoặc FP/giờ.',
        '\n| System (video-level 107) | TP | FP | FN | Precision | Recall | F1 |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
    vrows={stage:temporal['cohort_c_video_level_107'][stage+'/Primary_F0'] for stage in ['E3','E3_repaired_control','E4a','E4b','E4c','E4d']}
    vrows.update(Final_Primary=temporal['cohort_c_video_level_107']['Final_Primary'],
        B0_control=b0['cohort_c_video_level_107']['control/B0'],B0_hardneg=b0['cohort_c_video_level_107']['hardneg/B0'])
    for name,value in vrows.items():lines.append(f'| {name} | {value["tp"]} | {value["fp"]} | {value["fn"]} | {value["precision"]:.4f} | {value["recall"]:.4f} | {value["f1"]:.4f} |')
    log(ROOT,'\n'.join(lines))
    write_new(FINAL/'completion.json',dict(status=report['status'],final_report_sha256=sha(FINAL/'final_comparison_report.json'),
        temporal_metrics_sha256=sha(FINAL/'temporal_final_metrics.json'),b0_metrics_sha256=sha(FINAL/'b0_retrained_final_metrics.json'),
        test_tuning_performed=False,historical_artifacts_preserved=True))
    worklog=ROOT/'WORKLOG.md';text=worklog.read_text(encoding='utf-8')
    start=text.index('**Trạng thái mới nhất');end=text.index('\n\n',start)
    today=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).strftime('%d/%m/%Y')
    state=f'**Trạng thái mới nhất — {today} · Asia/Bangkok:** E4 camera-safe/source-repaired control/B0 matched retrain/Final đã hoàn tất bằng số liệu thực chạy, có completion.json và final_comparison_report.json tại {FINAL.relative_to(ROOT).as_posix()}. Đã đánh giá Strict Cohort C 102 video, video-level đủ 107, test mới full 226 và temporal-clean 220. Toàn bộ UA được loại khỏi train/validation sau audit camera v045; UA validation FP/giờ=NA, UA chỉ chấm test. Giữ disclosure phơi nhiễm frozen B0/E3 và nền tảng local/Kaggle. Bảng cuối file là kết quả nhánh cuối; các nhánh chuẩn bị/tạm dừng/chờ trước đó giữ làm lịch sử.'
    worklog.write_text(text[:start]+state+text[end:],encoding='utf-8')
    print('E4_FINAL_COMPLETE',flush=True)


if __name__=='__main__':main()
