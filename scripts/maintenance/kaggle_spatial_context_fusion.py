"""Kaggle CPU score fusion, VAL lock before held score reads, no new training."""
from __future__ import annotations
import argparse
import datetime
import gzip
import json
import math
from pathlib import Path
import subprocess
import sys


def notebook_root(inputs, reference):
    owner, slug = reference.split('/')
    path = inputs / 'notebooks' / owner / slug
    return path if path.is_dir() else inputs / slug


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import numpy as np
    import torch
    from src.masked_motion_inference import predict_records
    from src.causal_score_contrast import contrast_scores
    from src.score_level_fusion import fusion_bank
    from src.cloud_locked_finalization import evaluate_locked_final
    from scripts.maintenance.kaggle_masked_motion_final import choose
    import scripts.maintenance.kaggle_multimodal_pipeline as p

    if torch.__version__ != '2.11.0+cpu' or np.__version__ != '2.1.3':
        raise RuntimeError('Original v101 CPU inference runtime required; investigate differences before scoring')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    original = json.loads((args.source.parent / 'input_hashes.json').read_text())
    for name in ['src/scene_visual_model.py', 'src/cloud_scene_evaluation.py', 'src/expanded_event_evaluator.py']:
        if p.sha(Path(name)) != original[name]:
            raise ValueError('Frozen native event protocol implementation differs')
    units = subprocess.run([sys.executable, '-m', 'unittest', 'tests.test_score_level_fusion', 'tests.test_masked_motion_inference', 'tests.test_scene_visual_model', '-v'], capture_output=True, text=True)
    (args.out / 'unit_tests.log').write_text(units.stdout + units.stderr)
    if units.returncode:
        raise RuntimeError('Fusion complete-bundle units failed')
    isolated = subprocess.run([sys.executable, '-I', '-c', "import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_spatial_context_fusion;import src.score_level_fusion;assert 'torch' not in sys.modules;print('ISOLATED_FUSION_IMPORT_PASS')", str(Path.cwd())], capture_output=True, text=True)
    (args.out / 'isolated_import.log').write_text(isolated.stdout + isolated.stderr)
    if isolated.returncode:
        raise RuntimeError('Fusion isolated import failed')

    config = json.loads(args.config.read_text())
    sources = json.loads(args.sources.read_text())
    development = json.loads(args.development.read_text())['records']
    spatial_root = notebook_root(args.input, sources['spatial_preflight' if args.preflight_only else 'spatial']['kernel']) / 'results/study'
    spatial_weights = {}
    if args.preflight_only:
        gate = spatial_root / 'preflight_complete.json'
        if p.sha(gate) != sources['spatial_preflight']['summary_sha256'] or json.loads(gate.read_text())['status'] != 'LOCAL_SPATIAL_FULL_EXECUTION_PREFLIGHT_PASS':
            raise ValueError('Verified engineering spatial source required')
    else:
        training = json.loads((spatial_root / 'training_complete.json').read_text())
        if training['status'] != 'ALL3_LOCAL_SPATIAL_SEEDS_COMPLETE' or {r['seed'] for r in training['runs']} != {42, 123, 2026}:
            raise ValueError('Complete three-seed spatial source required')
        spatial_weights = {Path(name).name: digest for name, digest in training['checkpoints_sha256'].items()}
    checkpoints = []
    producers = []
    for spec in sources['context']:
        root = notebook_root(args.input, spec['kernel']) / 'results'
        summary_path = root / 'training_complete.json'
        if p.sha(summary_path) != spec['summary_sha256']:
            raise ValueError('Frozen context producer summary differs')
        summary = json.loads(summary_path.read_text())
        if summary['status'] != 'MASKED_CONDITION_3_SEEDS_COMPLETE' or summary['condition'] not in ['ad_bg0', 'ad_bg1'] or summary['protected_feature_reads'] != 0:
            raise ValueError('Unexpected context training source')
        for relative, digest in summary['checkpoint_archives_sha256'].items():
            path = root / relative
            if p.sha(path) != digest:
                raise ValueError('Frozen context model archive differs')
            c = p.lines(path)[0]
            if c['condition'] != summary['condition'] or c['epochs'] < 21 or c['mask'] != 'combined' or c['source_manifest_sha256'] != p.sha(args.development) or c['background_sha256'] != p.sha(args.background):
                raise ValueError('Context model/source/recipe boundary changed')
            checkpoints.append(c)
        producers.append(root)
    if {(c['condition'], c['seed']) for c in checkpoints} != {(condition, seed) for condition in ['ad_bg0', 'ad_bg1'] for seed in [42, 123, 2026]} or len(checkpoints) != 6:
        raise ValueError('Exactly six frozen context models required')
    if len({(c['scaler_mean_b64'], c['scaler_scale_b64']) for c in checkpoints}) != 1:
        raise ValueError('Context normalizers differ')
    index = json.loads((args.source / 'development/feature_index.json').read_text())
    archive_binding = {}

    def read_records(items, directory, archive_index, role):
        records = {}
        for item in items:
            vid = item['video_id']
            path = directory / (vid + '.jsonl.gz')
            if item['role'] != role or p.sha(path) != archive_index[vid]:
                raise ValueError('Generic record role/archive differs')
            r = p.lines(path)[0]
            if r['role'] != role or r['source'] != item['source'] or r['media_sha256'] != item['declared_media_sha256'] or r['feature_producer_sha256'] != original['src/kaggle_multimodal.py']:
                raise ValueError('Generic cache/media/producer differs')
            records[vid] = r
            archive_binding[vid] = archive_index[vid]
        return records

    def read_spatial(records, phase):
        destination = spatial_root / ('dual_device_benchmark' if phase == 'benchmark' else 'inference_' + phase)
        found = {}
        for summary_path in sorted(destination.glob('*/summary.json')):
            summary = json.loads(summary_path.read_text())
            if summary['status'] != 'LOCAL_SPATIAL_INFERENCE_SHARD_COMPLETE' or summary['phase'] != phase:
                raise ValueError('Incomplete/wrong-phase spatial source')
            if phase != 'benchmark' and summary['checkpoints_sha256'] != spatial_weights:
                raise ValueError('Spatial score checkpoints differ from completed fits')
            for row in summary['records']:
                vid = row['video_id']
                if vid not in records or vid in found or not row['pixel_binding_exact']:
                    raise ValueError('Spatial population duplicate/extra/missing pixel binding')
                path = summary_path.parent / row['relative_path']
                if p.sha(path) != row['sha256']:
                    raise ValueError('Spatial score archive differs')
                values = p.lines(path)
                header, values = values[0], values[1:]
                r = records[vid]
                if header['video_id'] != vid or header['role'] != r['role'] or header['source_canonical_archive_sha256'] != archive_binding[vid] or header['media_sha256'] != r['media_sha256'] or header['selected_bgr_concat_sha256'] != r['resized_bgr_concat_sha256'] or header['engineering_only'] != (phase == 'benchmark'):
                    raise ValueError('Spatial source/image/phase differs')
                if len(values) != len(r['frame_indices']) or any(v['frame_index'] != f or abs(v['timestamp_s'] - t) > 1e-6 for v, f, t in zip(values, r['frame_indices'], r['timestamps_s'])):
                    raise ValueError('Spatial/generic whole-prefix native clocks differ')
                if any(len(v['seed_probabilities']) != 3 or any(not math.isfinite(q) or not 0 <= q <= 1 for q in v['seed_probabilities']) or abs(v['mean_probability'] - sum(v['seed_probabilities']) / 3) > 1e-12 for v in values):
                    raise ValueError('Spatial seed mean changed')
                found[vid] = dict(probabilities=[v['mean_probability'] for v in values], phase_s=None)
        if set(found) != set(records):
            raise ValueError('Spatial full population missing')
        return found

    def context_streams(records, predictions):
        output = {name: {} for name in ['context_primary', 'context_secondary']}
        for vid, r in records.items():
            first = [contrast_scores(predictions[('ad_bg0', seed)][vid]['logits'], r['timestamps_s'], 4.) for seed in [42, 123, 2026]]
            second = [predictions[('ad_bg1', seed)][vid]['probabilities'] for seed in [42, 123, 2026]]
            output['context_primary'][vid] = dict(probabilities=np.mean(first, axis=0).tolist(), phase_s=None)
            output['context_secondary'][vid] = dict(probabilities=np.mean(second, axis=0).tolist(), phase_s=None)
        return output

    smoke_ids = {'Hjax6nMPd6Q_00', 'KZ8uvPQdYdk_00', 'LsXzcdBISgw_00', '20220518_acci-bg56'}
    smoke_items = [i for i in development if i['video_id'] in smoke_ids]
    if len(smoke_items) != 4:
        raise ValueError('Exactly four source TRAIN smoke clips required')
    smoke = read_records(smoke_items, args.source / 'development/features', index, 'training')
    spatial = read_spatial(smoke, 'benchmark')
    predictions = predict_records(smoke, checkpoints, 1)
    bank, definitions = fusion_bank(spatial, context_streams(smoke, predictions), smoke)
    p.new_json(args.out / 'real_train_cache_smoke.json', dict(status='FUSION_4_REAL_TRAIN_NATIVE_SCORE_CACHE_BINDING_PASS', videos=sorted(smoke), visual_streams=sum(d['eligible_primary'] for d in definitions.values()), frozen_context_models=6, spatial_scores='Untrained engineering source only in this smoke, never quality report', new_fits=0, held_reads=0))
    del smoke, spatial, predictions, bank
    if args.preflight_only:
        p.new_json(args.out / 'preflight_complete.json', dict(status='SPATIAL_CONTEXT_FUSION_ENGINEERING_PREFLIGHT_PASS', new_fits=0, validation_reads=0, held_reads=0, platform='Kaggle CPU'))
        print('FUSION_ENGINEERING_PREFLIGHT_PASS', flush=True)
        return
    if args.context_final_only:
        frozen = json.loads(args.external_lock.read_text())
        if frozen['status'] != 'LOCKED_BEFORE_FINAL_MEDIA_READ' or frozen['test_feature_reads_for_selection'] != 0 or frozen['config_sha256'] != p.sha(args.config):
            raise ValueError('Original complete validation lock required')
        profiles = {name: frozen['profiles'][name] for name in ['Primary', 'Secondary']}
        if any(profile['ensemble'] not in ['context_primary', 'context_secondary'] for profile in profiles.values()):
            raise ValueError('Context-only final cannot replace a selected spatial/fusion model')
        if frozen['spatial_model_hashes'] != spatial_weights:
            raise ValueError('Validation spatial source changed')
        keys = ['primary', 'secondary', 'primary_key', 'secondary_key', 'primary_metrics', 'secondary_metrics', 'nonvisual_best_validation', 'selection']
        selection = {name: frozen[name] for name in keys}
        val = args.out / 'validation'
        val.mkdir()
        lock_path = val / 'locked_configuration.json'
        with lock_path.open('xb') as f:
            f.write(args.external_lock.read_bytes())
        final = json.loads(args.final_manifest.read_text())
        archives = {}
        for path in (args.source / 'final_features').glob('final_shard*_summary.json'):
            for row in json.loads(path.read_text())['records']:
                archives[row['video_id']] = row['sha256']
        if set(archives) != {i['video_id'] for i in final['records']} or len(archives) != 333:
            raise ValueError('Original333 reference index incomplete')
        records = read_records(final['records'], args.source / 'final_features/features', archives, 'protected_final')
        predictions = predict_records(records, checkpoints, 1)
        bank = context_streams(records, predictions)
        provenance = dict(status='PROSPECTIVE_FUSION_SEARCH_SELECTED_CONTEXT_ONLY', training_platform='Original six v101 models trained on Kaggle CPU; no new fitting in final', fusion_compute_platform='Kaggle CPU', spatial_reference_inference=False, unused_spatial_gpu_run=False, limitations_override='All11prospective visual alternatives were compared on134VAL; bothP/S selectedoriginalcontext streams, so no spatial/fusion quality improvement claimed. Their originalVALlock copied byte-identically; no selection repeated onheldscores. Unselectedspatial/fusion diagnosticFinalscores intentionally notcomputed. C/new consumed references, not untouched tests; weaklabels/globalcamera/pretrainingindependenceprovisional. bg41excluded/noB0inputs. SameglobalP/S/native+.50/fullnormalexposure/uncappedFSM preserved; no50%guarantee.')
        report = evaluate_locked_final(args, final, records, checkpoints, config, profiles, selection, lock_path, args.out, provenance, bank_override=bank)
        p.new_json(args.out / 'execution_complete.json', dict(status='SPATIAL_CONTEXT_FUSION_VAL_LOCKED_REFERENCE_FINAL_COMPLETE', target_met=report['target_met'], new_fits=0, spatial_held_inference=False, local_heavy_computation=False))
        return

    items = [i for i in development if i['role'] == 'validation']
    if len(items) != 134:
        raise ValueError('Original full VAL population required')
    records = read_records(items, args.source / 'development/features', index, 'validation')
    spatial = read_spatial(records, 'validation')
    predictions = predict_records(records, checkpoints, 1)
    parity = []
    for root in producers:
        for path in root.glob('cpu*/validation_predictions.jsonl.gz'):
            for row in p.lines(path):
                expected = 1 / (1 + np.exp(-np.asarray(row['logits'], dtype=np.float64)))
                actual = predictions[(row['condition'], row['seed'])][row['video_id']]['probabilities']
                delta = float(np.max(np.abs(expected - actual)))
                parity.append(dict(condition=row['condition'], seed=row['seed'], video_id=row['video_id'], max_probability_delta=delta))
    if len(parity) != 6 * 134 or any(row['max_probability_delta'] > 1e-5 for row in parity):
        raise ValueError('Frozen context probability guard failed; investigate, never widen tolerance')
    context = context_streams(records, predictions)
    old_lock = json.loads(args.context_lock.read_text())
    reference_profiles = {name: dict(old_lock[name.lower()], ensemble='context_' + name.lower()) for name in ['Primary', 'Secondary']}
    replay = p.score_profiles(items, records, context, reference_profiles)
    for name in ['Primary', 'Secondary']:
        expected = old_lock[name.lower() + '_metrics']
        for key in ['tp', 'fp', 'fn', 'false_alerts', 'labeled_negative_seconds', 'f1']:
            if replay[name]['metrics'][key] != expected[key]:
                raise ValueError('Frozen v101 VAL gate/event/exposure parity failed: ' + key)
    p.new_json(args.out / 'context_probability_and_event_parity.json', dict(tolerance=1e-5, comparisons=parity, original_validation_profiles_exact={n: v['metrics'] for n, v in replay.items()}))
    bank, definitions = fusion_bank(spatial, context, records)
    selection, profiles, grid, probes = choose(items, records, bank, definitions, json.loads(args.background.read_text()), config['thresholds'])
    val = args.out / 'validation'
    val.mkdir()
    p.new_json(val / 'validation_grid.json', grid)
    p.new_json(val / 'background_probes.json', probes)
    lock = dict(status='LOCKED_BEFORE_FINAL_MEDIA_READ', locked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), test_feature_reads_for_selection=0, **selection, profiles=profiles, ensemble_definitions=definitions, config_sha256=p.sha(args.config), sources=sources, context_model_hashes=[dict(condition=c['condition'], seed=c['seed'], epochs=c['epochs']) for c in checkpoints], spatial_model_hashes=spatial_weights)
    lock_path = val / 'locked_configuration.json'
    p.new_json(lock_path, lock)
    print('SPATIAL_CONTEXT_FUSION_VALIDATION_LOCKED', json.dumps(selection), flush=True)
    del records, predictions, spatial, context, bank
    if args.validation_only:
        p.new_json(args.out / 'validation_complete.json', dict(status='FUSION_VAL_LOCKED_BEFORE_REFERENCE_INFERENCE', new_fits=0, held_reads=0, lock_sha256=p.sha(lock_path), selection=selection))
        return

    # No new held score files or generic held cache were opened before the lock above.
    final = json.loads(args.final_manifest.read_text())
    archives = {}
    for path in (args.source / 'final_features').glob('final_shard*_summary.json'):
        for row in json.loads(path.read_text())['records']:
            archives[row['video_id']] = row['sha256']
    if set(archives) != {i['video_id'] for i in final['records']}:
        raise ValueError('Original 333 reference archive index incomplete')
    records = read_records(final['records'], args.source / 'final_features/features', archives, 'protected_final')
    spatial = read_spatial(records, 'final')
    predictions = predict_records(records, checkpoints, 1)
    bank, _ = fusion_bank(spatial, context_streams(records, predictions), records)
    provenance = dict(status='PROSPECTIVE_SPATIAL_CONTEXT_SCORE_FUSION', training_platform='No new training; original six v101 models Kaggle CPU, three v110 spatial models Kaggle T4', fusion_compute_platform='Kaggle CPU', sources=sources, limitations_override='Fixed weighted score means/minimum are empirical score heuristics, not proven calibrated posteriors or independent experts. Candidate choices use134VAL only; all cohorts already consumed references and influenced research direction, not untouched tests. Knownbg41 excluded/noB0input, globalcamera/pretrainingindependenceprovisional. Authorpoints/regions/normal and assistantBG are weak/nonuniformgold. Fullnative+.50/fullnormalexposure/uncappedFSM preserved; sameglobalP/S appliedbothC102/new226. No quality guarantee or one-factor E3 attribution.')
    report = evaluate_locked_final(args, final, records, checkpoints, config, profiles, selection, lock_path, args.out, provenance, bank_override=bank)
    p.new_json(args.out / 'execution_complete.json', dict(status='SPATIAL_CONTEXT_FUSION_VAL_LOCKED_REFERENCE_FINAL_COMPLETE', target_met=report['target_met'], new_fits=0, local_heavy_computation=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--validation-only', action='store_true')
    parser.add_argument('--context-final-only', action='store_true')
    parser.add_argument('--external-lock', type=Path)
    for name in ['input', 'source', 'config', 'sources', 'development', 'background', 'context-lock', 'final-manifest', 'legacy', 'out']:
        parser.add_argument('--' + name, type=Path, required=True)
    run(parser.parse_args())
