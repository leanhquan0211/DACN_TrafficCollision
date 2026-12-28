"""Audit cloud epoch logs and summarize existing scalar reports, without local inference."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.storage_paths import output_path
from src.e4_artifacts import sha, write_new, log

VERSIONS = {'v110': 'v110_local_spatial_mil', 'v115': 'v115_spatial_context_score_fusion', 'v118': 'v118_linear_spatial_mil', 'v125': 'v125_linear_causal_calibration', 'v126': 'v126_feature_clock_repair_and_evaluation', 'v127': 'v127_temporal_spatial_context_fusion'}


def main(version):
    out = output_path(ROOT, 'shared_evaluation', VERSIONS[version])
    study = out / ('full/kaggle_outputs/results/study' if version == 'v115' else 'attempt2/kaggle_outputs/results/study' if version == 'v125' else 'kaggle_outputs/results/study')
    report_path = study / 'final/final_report.json'
    report = json.loads(report_path.read_text())
    complete = json.loads((study / 'execution_complete.json').read_text())
    if report['status'] != 'FINAL_EVALUATION_COMPLETE' or complete['local_heavy_computation']:
        raise ValueError('Complete cloud evaluation required')
    fields = ['tp', 'fp', 'fn', 'precision', 'recall', 'f1', 'false_alerts_per_hour', 'labeled_negative_seconds']
    populations = {'v033_cohort_c_strict': (26, 76, 3662.0535278874136), 'e4_new_test_full': (217, 9, 237.24)}
    for cohort, population in populations.items():
        for profile in ['Primary', 'Secondary']:
            m = report['cohorts'][cohort][profile]
            if (m['tp'] + m['fn'], m['negative_videos']) != population[:2] or abs(m['labeled_negative_seconds'] - population[2]) > 1e-6:
                raise ValueError('Final population/exposure differs')
            for name, value in [('precision', m['tp'] / (m['tp'] + m['fp']) if m['tp'] + m['fp'] else 0.), ('recall', m['tp'] / (m['tp'] + m['fn'])), ('f1', 2 * m['tp'] / (2 * m['tp'] + m['fp'] + m['fn']))]:
                if abs(m[name] - value) > 1e-12:
                    raise ValueError('Reported scalar metric inconsistent')
    target = {profile: all(report['cohorts'][cohort][profile]['f1'] > .5 for cohort in populations) for profile in ['Primary', 'Secondary']}
    if target != report['target_met'] or target != complete['target_met']:
        raise ValueError('Target declaration differs from both complete cohort metrics')
    if version == 'v127':
        context = json.loads((study / 'context_probability_and_event_parity.json').read_text())
        if len(context['comparisons']) != 804 or any(r['max_probability_delta'] > 1e-5 for r in context['comparisons']):
            raise ValueError('All 804 original context confidence checks required')
        spatial = json.loads((study / 'frozen_spatial_validation_event_parity.json').read_text())
        source = output_path(ROOT, 'shared_evaluation', VERSIONS['v126']) / 'kaggle_outputs/results/study/validation/locked_configuration.json'
        original = json.loads(source.read_text())
        for name in ['Primary', 'Secondary']:
            for field in ['tp', 'fp', 'fn', 'false_alerts', 'duplicates', 'labeled_negative_seconds', 'f1']:
                if spatial[name][field] != original[name.lower() + '_metrics'][field]:
                    raise ValueError('Frozen local spatial/native VAL source parity differs')
        write_new(out / 'completed_evaluation_source_audit.json', dict(status='FROZEN_COMPONENT_CONTEXT_804_AND_SPATIAL_VAL_EVENT_PARITY_VERIFIED', context_parity_source_sha256=sha(study / 'context_probability_and_event_parity.json'), spatial_validation_metrics=spatial, source_v126_lock_sha256=sha(source), new_fits=0, new_CNN=False, local_heavy_compute=False))
        write_new(out / 'report_provenance_addendum.json', dict(status='METADATA_CLARIFICATION_RAW_REPORT_PRESERVED', raw_report_sha256=sha(report_path), raw_training_platform_description=report['training_platform'], actual_sources='Exact3v122linear129parameterstates/88epochs trainedKaggleT4Interactive, clockmatchedv126contrast4scorecache; sixoriginalv101contextmodels trainedKaggleCPU. Fusion/evaluationKaggleCPU,0newfits/CNN.', correction='The inherited raw training_platform string says v110 spatial models. That model-version label is stale; continuation.spatial_model_source and hash-bound cache/manifests identify the actual v122/v126 states. Numerical predictions/metrics/GT unchanged; original report bytes retained.', frozen_operator_count=11, selection='P/S chosenonlyfull134VAL beforefusionheldscore read; no test-best diagnostic promotion.'))
    if version in ['v125', 'v126']:
        models = json.loads((study / 'model_source_verification.json').read_text())
        if models['new_fits'] != 0 or sum(r['epochs'] for r in models['runs']) != 88:
            raise ValueError('Frozen model source or actual epoch count differs')
        canonical = output_path(ROOT, 'baseline', 'v122_linear_spatial_cached_continuation', baseline='T0') / 'weights'
        for name, digest in models['checkpoints_sha256'].items():
            if sha(canonical / Path(name).name) != digest:
                raise ValueError('Evaluation used different trained model bytes')
        parity = json.loads((study / 'original_point_prediction_sources.json').read_text())
        if len(parity) != 3 or sum(r['points'] for r in parity) != 702 or any(r['max_probability_delta'] > 1e-5 for r in parity):
            raise ValueError('All 702 original training/full-stream confidence checks required')
        replay = json.loads((study / 'actual_video_preflight.json').read_text())
        if len(replay['comparisons']) != 4 or any(r['max_probability_delta'] > 1e-5 or r['exact_native_gate_event_profiles'] != 132 for r in replay['comparisons']):
            raise ValueError('Actual four-video pixel/score/native-event replay gate incomplete')
        if version == 'v126':
            clock = json.loads((study / 'feature_clock_root_cause_diagnostic.json').read_text())
            if clock['status'] != 'FOUR_REAL_VAL_FIXED_PIXELS_TENSORS_AND_CLOCK_SCORE_REPAIR_PASS' or clock['native_GT_and_event_clock_changed'] or len(clock['records']) != 4:
                raise ValueError('Clock repair requires actual pixel/tensor/score proof and untouched native GT')
            if any(c['fixed_probability_delta'] > 1e-5 for r in clock['records'] for c in r['comparisons']):
                raise ValueError('Clock repair confidence guard exceeded')
        write_new(out / 'completed_evaluation_source_audit.json', dict(status='SAME_3_T4_MODELS_88EPOCHS_702POINTS_4REALVIDEOS_VERIFIED', model_source=models, point_parity=parity, real_video_replay=replay, new_fits_in_evaluation=0, local_heavy_compute=False))
    if version in ['v110', 'v118']:
        training = study / 'training'
        summary = json.loads((study / 'training_complete.json').read_text())
        if summary['status'] != ('ALL3_LOCAL_SPATIAL_SEEDS_COMPLETE' if version == 'v110' else 'ALL3_LINEAR_SPATIAL_SEEDS_COMPLETE'):
            raise ValueError('All three completed fits required')
        epochs = {}
        for path in training.glob('*/epochs.jsonl'):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                epochs.setdefault(row['seed'], []).append(row['epoch'])
        if set(epochs) != {42, 123, 2026}:
            raise ValueError('Epoch seed population differs')
        for row in summary['runs']:
            if epochs[row['seed']] != list(range(1, row['epochs'] + 1)) or row['epochs'] < 21 or not 1 <= row['best_epoch'] <= row['epochs']:
                raise ValueError('Unique actual epochs/best checkpoint invalid')
        hashes = summary['checkpoints_sha256']
        baseline = output_path(ROOT, 'baseline', VERSIONS[version], baseline='T0') / 'weights'
        baseline.mkdir(parents=True, exist_ok=True)
        for relative, digest in hashes.items():
            source = training / relative
            if sha(source) != digest:
                raise ValueError('Model archive differs from completed cloud summary')
            destination = baseline / source.name
            if destination.exists():
                if sha(destination) != digest:
                    raise ValueError('Existing canonical checkpoint differs; never overwrite')
            else:
                with destination.open('xb') as f:
                    f.write(source.read_bytes())
        audit = dict(status='ALL3_CLOUD_FITS_ACTUAL_EPOCHS_AND_CHECKPOINTS_VERIFIED', runs=summary['runs'], actual_epochs=sum(len(v) for v in epochs.values()), epochs_by_seed=epochs, checkpoints_sha256=hashes, platform='Kaggle T4', scope='Byte-copy and scalar/log verification only on laptop; no tensor deserialization or model computation')
        write_new(out / 'actual_epoch_and_checkpoint_audit.json', audit)
    old_path = output_path(ROOT, 'shared_evaluation', 'v053_e4_locked_context_final') / 'final_comparison_report.json'
    old = json.loads(old_path.read_text())
    reports = {
        'v096': ROOT / 'outputs/shared_evaluations/v096_generic_confirmed_camera_fix/final_kaggle_outputs/results/study/final/final_report.json',
        'v098': ROOT / 'outputs/shared_evaluations/v098_causal_local_salience_study/kaggle_outputs/results/study/final/final_report.json',
        'v101': ROOT / 'outputs/shared_evaluations/v101_masked_motion_background_calibration/final_kaggle_outputs/results/study/final/final_report.json',
        'v104': ROOT / 'outputs/shared_evaluations/v104_regularized_scene_linear_probe/kaggle_outputs/results/study/final/final_report.json',
        'v110': output_path(ROOT, 'shared_evaluation', VERSIONS['v110']) / 'kaggle_outputs/results/study/final/final_report.json',
    }
    if version == 'v115':
        reports['v115'] = report_path
    elif version == 'v118':
        reports['v115'] = output_path(ROOT, 'shared_evaluation', VERSIONS['v115']) / 'full/kaggle_outputs/results/study/final/final_report.json'
        reports['v118'] = report_path
    elif version == 'v125':
        reports['v115'] = output_path(ROOT, 'shared_evaluation', VERSIONS['v115']) / 'full/kaggle_outputs/results/study/final/final_report.json'
        reports['v125'] = report_path
    elif version == 'v126':
        reports['v115'] = output_path(ROOT, 'shared_evaluation', VERSIONS['v115']) / 'full/kaggle_outputs/results/study/final/final_report.json'
        reports['v126'] = report_path
    elif version == 'v127':
        reports['v115'] = output_path(ROOT, 'shared_evaluation', VERSIONS['v115']) / 'full/kaggle_outputs/results/study/final/final_report.json'
        reports['v126'] = output_path(ROOT, 'shared_evaluation', VERSIONS['v126']) / 'kaggle_outputs/results/study/final/final_report.json'
        reports['v127'] = report_path
    omitted = {name: 'No complete Final: v110 stopped at VAL Secondary Recall floor before held reads' for name, path in reports.items() if not path.is_file()}
    reports = {name: path for name, path in reports.items() if path.is_file()}
    tables = {}
    for cohort in populations:
        table = {name: {f: old['tables'][cohort][name][f] for f in fields} for name in ['E3_v033_original_reference', 'E3', 'E4a', 'E4b', 'E4c', 'E4d', 'B0_control', 'B0_hardneg'] if name in old['tables'][cohort]}
        for label, path in reports.items():
            r = json.loads(path.read_text())
            for profile in ['Primary', 'Secondary']:
                table[label + '_' + profile] = {f: r['cohorts'][cohort][profile][f] for f in fields}
        tables[cohort] = table
    comparison = dict(status='ACTUAL_COMPLETE_SCALAR_REPORTS_ONLY', target_met=target, tables=tables, omitted_incomplete_final=omitted, sources_sha256={str(p.relative_to(ROOT)): sha(p) for p in [old_path, *reports.values()]}, selected_configuration=report['validation'], quality_scope='StrictF1>0.50 on BOTH full cohorts with the SAME globally VAL-locked P/S. Diagnostic best-row, clean220 and video accuracy cannot substitute.', platform='v110 three heads KaggleT4; v118 pre-experiment cache stage, v122 actually trained129parameter3heads/88epochs KaggleT4Interactive. v126 evaluatesexactv122states with raw/4causalEMA candidates,0newfits, featureclockround(nativePTS,6) matchingfrozentrainingcache, nativeGT/eventclockunchanged after4realpixel/tensor/score and702pointguards. v127 combinesv126contrast4withtwooriginalv101contextensembles,0newfits/CNN,KaggleCPU; rawreportstalev110modelnamelabel correctedbyprovenanceaddendumwithouteverrewritingrawmetrics. v125 uncorrectedclock run stoppedbeforeFinal; never promoted. v115 no new fits, evaluation Kaggle CPU and VAL selectedcontext-only. v096/v098/v101/v104 heads Kaggle CPU. Historical B0 control/HN were LOCAL and remain labeled LOCAL.', comparability='Historical B0 control/HN and B0-dependent pipelines carry confirmed bg41/Cbg1 camera exposure; do not extend this finding to every standalone motion head without its own audit. New v110/v115/v122/v126/v127 exclude bg41 and all B0 inputs. Globalcamera/pretraining independence remains provisional. Historical decoder/runtime/recipes differ; no whole-delta single-factor claim. All C/new cohorts consumed references; old artifacts immutable.')
    write_new(out / 'comparison_with_previous_runs.json', comparison)
    for cohort in populations:
        for profile in ['Primary', 'Secondary']:
            m = report['cohorts'][cohort][profile]
            print(version, cohort, profile, json.dumps({f: m[f] for f in fields}), flush=True)
    registry_path = ROOT / 'data/registries/project_explorer.json'
    before = registry_path.read_bytes()
    registry = json.loads(before)
    for artifact in registry['artifacts'] + registry['runs']:
        if artifact.get('version') == VERSIONS[version]:
            artifact.update(execution_status='COMPLETE_TARGET_MET' if any(target.values()) else 'COMPLETE_QUALITY_TARGET_UNMET', quality_target_achieved=any(target.values()), report_sha256=sha(report_path), comparison_sha256=sha(out / 'comparison_with_previous_runs.json'))
    if registry_path.read_bytes() != before:
        raise RuntimeError('Registry changed concurrently')
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    measured = '; '.join(profile + ': C=' + format(report['cohorts']['v033_cohort_c_strict'][profile]['f1'] * 100, '.4f') + '%, new226=' + format(report['cohorts']['e4_new_test_full'][profile]['f1'] * 100, '.4f') + '%' for profile in ['Primary', 'Secondary'])
    log(ROOT, version + ' COMPLETE, đã kiểm scalar/population/exposure và lưu bảng E3/E4a–d/B0 + các lượt Kaggle. ' + measured + '. Target cùngprofile/cảhaitập=' + str(target) + '. Không test-best/220/video-accuracy thay Final, không tensor/inference/train laptop. Report=' + report_path.relative_to(ROOT).as_posix())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--version', choices=['v110', 'v115', 'v118', 'v125', 'v126', 'v127'], required=True)
    main(parser.parse_args().version)
