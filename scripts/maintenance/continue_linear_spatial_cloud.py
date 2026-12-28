"""One authorized execution chain: cloud preflight -> cloud fits/eval -> scalar collection."""
from __future__ import annotations
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.e4_artifacts import write_new, sha, log
from src.storage_paths import output_path


def main():
    if os.name != 'nt':
        raise RuntimeError('Windows network/metadata coordinator only; model execution remains on Kaggle')
    runtime = Path(os.environ['LOCALAPPDATA']) / 'DACN_E4_execution/linear_spatial_study_v118/revision1/coordinator'
    runtime.mkdir(parents=True, exist_ok=True)
    write_new(runtime / 'execution_once.json', dict(pid=os.getpid(), created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), purpose='One authorized network orchestration; no local decoder/tensor/model execution'))
    out = output_path(ROOT, 'shared_evaluation', 'v118_linear_spatial_mil')
    preflight = output_path(ROOT, 'system_evidence', 'v119_linear_spatial_preflight')
    started = time.monotonic()

    def state(phase):
        (runtime / 'state.json').write_text(json.dumps(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(), pid=os.getpid(), phase=phase, local_heavy_compute=False), indent=2))
        print('CLOUD_COORDINATOR', phase, flush=True)

    state('WAITING_ACTUAL_KAGGLE_PREFLIGHT_PASS')
    while time.monotonic() - started < 14400:
        collection = preflight / 'cloud_output_collection.json'
        gate = preflight / 'kaggle_outputs/results/study/preflight_complete.json'
        if collection.is_file():
            result = json.loads(collection.read_text())
            if result['status'] != 'COMPLETE' or not gate.is_file():
                log(ROOT, 'v119 preflight khôngPASS/khôngCOMPLETE; coordinator dừng trướcv118fit, giữoutputs vàkhônglocal/paidfallback.')
                state('PREFLIGHT_BLOCKED_NO_NEW_FITS')
                return
            if json.loads(gate.read_text())['status'] != 'LINEAR_SPATIAL_FULL_EXECUTION_PREFLIGHT_PASS':
                raise ValueError('Wrong experiment engineering gate')
            actual = json.loads((gate.parent / 'framepack_gpu_preflight.json').read_text())
            if actual['parameter_count'] != 129 or actual['max_probability_delta'] > 1e-5:
                raise ValueError('Wrong actual model capacity or failed numerical guard')
            break
        time.sleep(10)
    else:
        log(ROOT, 'v118 coordinator hết hạnchờv119cloudpreflight; chưa gửiFull/chưafit. Giữpreflightremote, khôngxửlýnặnglocal.')
        state('PREFLIGHT_WAIT_BOUND_REACHED')
        return
    log(ROOT, 'v119 actual2T4preflight COMPLETE/PASS, xácnhận129params/unit/import/4TRAINreal/batch16/state/memory. Coordinator gửiđúngmộtfullv118 theoquota/gates đãkhóa; khôngtrain/inference laptop.')
    state('SUBMITTING_ONE_FREE_KAGGLE_FULL_STUDY')
    command = [sys.executable, '-X', 'utf8', 'scripts/maintenance/prepare_linear_spatial_study.py', 'submit-full']
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode:
        log(ROOT, 'v118 fullsubmission bịchặn/lỗitrướcxácnhận; coordinator khôngtựretry đểtránhtácvụtrùng. Kiểmsubmissionintent/receipt vàremote; khônglocalfallback.')
        state('SUBMISSION_NEEDS_REMOTE_INSPECTION_NO_AUTORETRY')
        return
    receipt = json.loads((out / 'submission_receipt.json').read_text())
    if receipt['error'] or receipt['invalid_datasets'] or receipt['invalid_kernels']:
        raise ValueError('Remote full submission rejected; preserve receipt')
    state('MONITORING_CLOUD_FITS_VALIDATION_FINAL')
    result = subprocess.run([sys.executable, '-X', 'utf8', 'scripts/maintenance/watch_local_spatial_study.py', '--version', 'v118_linear_spatial_mil'], cwd=ROOT)
    study = out / 'kaggle_outputs/results/study'
    final = study / 'final/final_report.json'
    if final.is_file() and (study / 'execution_complete.json').is_file():
        state('VERIFYING_CLOUD_SCALAR_REPORT_AND_EPOCH_LOGS')
        result = subprocess.run([sys.executable, '-X', 'utf8', 'scripts/maintenance/summarize_spatial_studies.py', '--version', 'v118'], cwd=ROOT)
        if result.returncode:
            state('SCALAR_COLLECTION_AUDIT_NEEDS_INSPECTION')
            return
        report = json.loads(final.read_text())
        write_new(out / 'execution_chain_outcome.json', dict(status='COMPLETE_CLOUD_STUDY_AND_SCALAR_AUDIT', target_met=report['target_met'], report_sha256=sha(final), local_heavy_compute=False))
        state('STUDY_COMPLETE_TARGET_' + str(report['target_met']))
        return
    outcome = {}
    for name in ['validation_stop.json', 'budget_stop.json', 'training_complete.json', 'preselection_summary.json']:
        path = study / name
        if path.is_file():
            outcome[name] = json.loads(path.read_text())
    if (study / 'training_complete.json').is_file():
        trained = json.loads((study / 'training_complete.json').read_text())
        epochs = {}
        for path in (study / 'training').glob('*/epochs.jsonl'):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                epochs.setdefault(row['seed'], []).append(row['epoch'])
        if set(epochs) != {42, 123, 2026} or any(v != list(range(1, len(v) + 1)) or len(v) < 21 for v in epochs.values()):
            raise ValueError('Incomplete/nonunique actual epoch logs')
        weights = output_path(ROOT, 'baseline', 'v118_linear_spatial_mil', baseline='T0') / 'weights'
        weights.mkdir(parents=True, exist_ok=True)
        for relative, digest in trained['checkpoints_sha256'].items():
            path = study / 'training' / relative
            if sha(path) != digest:
                raise ValueError('Cloud checkpoint differs')
            target = weights / path.name
            if not target.exists():
                with target.open('xb') as f:
                    f.write(path.read_bytes())
            if sha(target) != digest:
                raise ValueError('Canonical checkpoint differs; never overwrite')
        outcome['actual_epochs'] = sum(len(v) for v in epochs.values())
        outcome['epochs_by_seed'] = epochs
    write_new(out / 'execution_chain_outcome.json', dict(status='CLOUD_STUDY_STOPPED_WITHOUT_COMPLETE_FINAL', evidence=outcome, local_heavy_compute=False, scope='No partialcohortscore, no loweredfloor/tolerance/GT/metric, no local/paid fallback'))
    log(ROOT, 'v118 cloudstudy dừngtrướcFinalhoànchỉnh; giữtrọngsố/epochs/VALgrid hoặcresourcecheckpoint. Evidence=' + json.dumps({k: v for k, v in outcome.items() if k in ['validation_stop.json', 'budget_stop.json', 'actual_epochs', 'preselection_summary.json']}, ensure_ascii=False) + '. KhôngbịaFinal/khônghạfloor/khôngpartialF1; xemexecution_chain_outcome.json.')
    state('CLOUD_STOP_CHECKPOINT_PRESERVED_NO_COMPLETE_FINAL')


if __name__ == '__main__':
    main()
