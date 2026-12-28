"""Native free Kaggle T4 evaluation of the exact completed v122 models; no retraining."""
from __future__ import annotations
import ast
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.e4_artifacts import write_new, sha, log
from src.storage_paths import output_path
from scripts.maintenance.kaggle_jupyter_transport import KaggleJupyter


def main():
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, ApiCreateKernelSessionRequest, ApiCancelKernelSessionRequest, ApiGetKernelSessionStatusRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    from kagglesdk.kaggle_http_client import KaggleHttpClient
    original = KaggleHttpClient._init_session
    def initialize(self):
        result = original(self)
        if not getattr(self, '_frozen_eval_bounded', False):
            send = self._session.send
            def bounded(request, **kwargs):
                kwargs.setdefault('timeout', (10, 45))
                return send(request, **kwargs)
            self._session.send = bounded
            self._frozen_eval_bounded = True
        return result
    KaggleHttpClient._init_session = initialize
    out = output_path(ROOT, 'shared_evaluation', 'v126_feature_clock_repair_and_evaluation')
    if (out / 'submission_intent.json').exists():
        raise FileExistsError('Inspect existing remote before any retry')
    stage = Path(os.environ['LOCALAPPDATA']) / 'DACN_E4_execution/feature_clock_evaluation_v126'
    stage.mkdir(parents=True)
    model_ref = 'laqun0211/dacn-e4-trained-linear-models-v123'
    if json.loads(kaggle.api.kernels_status(model_ref + '/1').to_json()).get('status') != 'COMPLETE':
        raise ValueError('Byte-identical trained model publication must complete first')
    capsule = output_path(ROOT, 'shared_evaluation', 'v118_linear_spatial_mil') / 'execution_code_capsule_revision1.json'
    expected = json.loads(capsule.read_text())['files']
    archive = Path(os.environ['LOCALAPPDATA']) / 'DACN_E4_execution/linear_spatial_study_v118/revision1/code_bundle_deflate9.zip'
    driver = ROOT / 'scripts/maintenance/kaggle_feature_clock_evaluation.py'
    ast.parse(driver.read_text())
    encoded = base64.b64encode(archive.read_bytes()).decode()
    code = 'expected=' + repr(expected) + '\narchive_sha=' + repr(sha(archive)) + '\nencoded=' + repr([encoded[i:i + 50000] for i in range(0, len(encoded), 50000)]) + '\ndriver_b64=' + repr(base64.b64encode(driver.read_bytes()).decode()) + '\ndriver_sha=' + repr(sha(driver)) + '\n'
    code += '''def run_evaluation(budget):
    import os,sys,json,base64,hashlib,io,zipfile,subprocess,threading,time,traceback
    from pathlib import Path
    work=Path('/tmp/frozen_linear_evaluation_bundle_v126');work.mkdir()
    raw=base64.b64decode(''.join(encoded),validate=True);assert hashlib.sha256(raw).hexdigest()==archive_sha
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert set(z.namelist())==set(expected)
        for name,digest in expected.items():
            value=z.read(name);assert hashlib.sha256(value).hexdigest()==digest,name
            p=work/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(value)
    value=base64.b64decode(driver_b64,validate=True);assert hashlib.sha256(value).hexdigest()==driver_sha
    driver=work/'scripts/maintenance/kaggle_feature_clock_evaluation.py';driver.write_bytes(value)
    def mounted(ref):
        p=Path('/kaggle/input/notebooks')/ref
        return p if p.is_dir() else Path('/kaggle/input')/ref.split('/')[-1]
    source=mounted('laqun0211/dacn-e4-output-republish-v087');assert json.loads((source/'transport_verification.json').read_text())['status']=='ORIGINAL_OUTPUT_BYTES_REPUBLISHED_AND_HASH_VERIFIED'
    models=mounted('laqun0211/dacn-e4-trained-linear-models-v123');verified=json.loads((models/'transport_verification.json').read_text());assert verified['status']=='THREE_LINEAR_T4_MODELS_88EPOCHS_BYTE_IDENTICAL_REPUBLISHED' and verified['new_fits']==0 and verified['held_reads']==0
    out=Path('/kaggle/working/results');out.mkdir();(out/'input_hashes.json').write_text(json.dumps(dict(original_files=expected,evaluation_driver_sha256=driver_sha),indent=2))
    env={**os.environ,'PYTHONPATH':str(work),'OMP_NUM_THREADS':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    with (out/'pip.log').open('x') as f:
        installed=subprocess.run([sys.executable,'-m','pip','install','--no-deps','-r',str(work/'requirements.txt')],cwd=work,env=env,stdout=f,stderr=subprocess.STDOUT)
    assert installed.returncode==0,'Pinned dependencies unavailable'
    command=[sys.executable,'-u',str(driver),'--input','/kaggle/input','--source',str(source/'results/full'),'--models',str(models/'continuation_results/study'),'--development',str(work/'development_manifest.json'),'--regions',str(work/'spatial_annotations.json'),'--background',str(work/'background_observations.json'),'--protected',str(work/'protected_sources.json'),'--config',str(work/'local_spatial_config.json'),'--sources',str(work/'framepack_source_specs.json'),'--final-manifest',str(work/'final_manifest.json'),'--legacy',str(work/'legacy_metrics.json'),'--out',str(out/'study'),'--budget-seconds',str(budget)]
    stop=threading.Event();began=time.monotonic();rc=None;error=None
    def heartbeat():
        while not stop.wait(30):
            counts={phase:sum(len(p.read_text().splitlines()) for p in (out/'study'/('inference_'+phase)).glob('*/completed.jsonl')) for phase in ['validation','final']}
            print('FROZEN_EVAL_HEARTBEAT '+json.dumps(dict(elapsed_s=time.monotonic()-began,completed_video_counts=counts)),flush=True)
    threading.Thread(target=heartbeat,daemon=True).start()
    try:
        with (out/'evaluation.log').open('x') as f:
            process=subprocess.Popen(command,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in process.stdout:f.write(line);f.flush();print(line,end='',flush=True)
            rc=process.wait()
    except BaseException as exc:error=type(exc).__name__;traceback.print_exc()
    finally:
        stop.set();(out/'transport_stage_result.json').write_text(json.dumps(dict(returncode=rc,error_type=error,elapsed_s=time.monotonic()-began,new_fits=0)))
    print('FROZEN_EVAL_STAGE_DONE',rc,error,flush=True)
print('FROZEN_EVAL_ENTRY_READY',flush=True)
'''
    extra_names=['src/linear_temporal_calibration.py','tests/test_linear_temporal_calibration.py','src/cloud_phase_scratch.py','tests/test_cloud_phase_scratch.py','src/feature_clock_policy.py','tests/test_feature_clock_policy.py','src/feature_clock_diagnostic.py','scripts/maintenance/infer_linear_spatial_scene_clock6.py']
    extras={name:dict(sha256=sha(ROOT/name),b64=base64.b64encode((ROOT/name).read_bytes()).decode()) for name in extra_names}
    extras['feature_clock_diagnostic_manifest.json']=dict(sha256=sha(out/'feature_clock_diagnostic_manifest.json'),b64=base64.b64encode((out/'feature_clock_diagnostic_manifest.json').read_bytes()).decode())
    code='extra_files='+repr(extras)+'\n'+code
    needle="    def mounted(ref):"
    extra="    for name,binding in extra_files.items():\n        value=base64.b64decode(binding['b64'],validate=True);assert hashlib.sha256(value).hexdigest()==binding['sha256'];target=work/name;assert not target.exists();target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(value)\n"
    assert needle in code;code=code.replace(needle,extra+needle,1)
    ast.parse(code)
    nb = dict(cells=[dict(cell_type='code', id='feature-clock-evaluation-v126', execution_count=None, metadata={}, outputs=[], source=code.splitlines(keepends=True))], metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')), nbformat=4, nbformat_minor=5)
    def available(q):
        g = q['gpuQuota']
        if g.get('isPayToScaleEnabled', False):
            raise RuntimeError('Only free Kaggle allowed')
        parse = lambda v: float(re.match(r'[0-9]+(?:\.[0-9]+)?', str(v))[0])
        return parse(g['totalTimeAllowed']) - parse(g.get('timeUsed', '0s')) - parse(g.get('timeReserved', '0s'))
    quota = json.loads(kaggle.api.quota_view().to_json())
    if available(quota) < 2400:
        raise RuntimeError('Insufficient free evaluation budget; checkpoint and wait without local/paid fallback')
    write_new(out / 'executed_notebook.json', nb)
    write_new(out / 'submission_intent.json', dict(kernel='laqun0211/dacn-e4-feature-clock-evaluation-v126', quota=quota, driver_sha256=sha(driver), capsule_sha256=sha(capsule), notebook_sha256=sha(out / 'executed_notebook.json'), platform='FreeKaggleT4Interactive', new_fits=0, scope='Same3completedv122models; unit/import/4actualVALpixel-score-native-gate replay, fullVAL702pointguards, VALlock beforeFinal333', local_heavy_compute=False))
    r = ApiSaveKernelRequest(); r.slug = 'laqun0211/dacn-e4-feature-clock-evaluation-v126'; r.new_title = 'dacn e4 feature clock evaluation v126'
    r.text = json.dumps(nb, separators=(',', ':')); r.language = 'python'; r.kernel_type = 'notebook'; r.is_private = True
    r.enable_gpu = True; r.enable_tpu = False; r.enable_internet = True; r.machine_shape = 'NvidiaTeslaT4'
    r.kernel_execution_type = KernelExecutionType.QUICK_SAVE; r.session_timeout_seconds = int(available(quota) - 60)
    r.docker_image = json.loads((ROOT / 'outputs/system_evidence/v079_kaggle_full_pipeline/main_submission_intent.json').read_text())['docker_image']; r.docker_image_pinning_type = 'original'
    r.dataset_data_sources = ['laqun0211/dacn-e4-multimodal-full-code-v079', 'picekl/accident', 'laqun0211/dacn-e4-ua-source-v075']
    r.kernel_data_sources = ['laqun0211/dacn-e4-output-republish-v087', model_ref]+[s['kernel'] for s in json.loads((Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/linear_spatial_study_v118/revision1/bundle/framepack_source_specs.json').read_text())['full_sources']]
    with kaggle.api.build_kaggle_client() as client:
        warm = ApiGetKernelSessionStatusRequest(); warm.user_name = 'laqun0211'; warm.kernel_slug = 'dacn-e4-spatial-context-fusion-v115'; warm.version_label = kaggle.api._kernel_version_label('1')
        client.kernels.kernels_api_client.get_kernel_session_status(warm)
        saved = client.kernels.kernels_api_client.save_kernel(r)
        write_new(out / 'notebook_receipt.json', dict(actual_ref=saved.ref, url=saved.url, version=saved.version_number, error=saved.error, invalid_datasets=list(saved.invalid_dataset_sources or []), invalid_kernels=list(saved.invalid_kernel_sources or [])))
        if saved.error or saved.invalid_dataset_sources or saved.invalid_kernel_sources:
            raise RuntimeError('Notebook inputs rejected')
        create = ApiCreateKernelSessionRequest(); create.slug = r.slug; create.language = 'python'; create.kernel_type = 'notebook'; create.machine_shape = 'NvidiaTeslaT4'; create.docker_image = r.docker_image; create.enable_internet = True
        operation = client.kernels.kernels_api_client.create_kernel_session(create)
        initial = json.loads(operation.to_json()); (stage / 'private_operation_initial.json').write_text(json.dumps(initial))
    session_id = int(initial['metadata']['kernelSessionId'])
    write_new(out / 'lease_receipt.json', dict(session_id=session_id, operation_name=operation.name, source='ActualownedSDKoperationmetadata', new_fits=0))
    try:
        ready = None; began = time.monotonic()
        while time.monotonic() - began < 240:
            with kaggle.api.build_kaggle_client() as client:
                current = client.common.operations_client.get_operation(name=operation.name)
            if current.done:
                if current.error:
                    raise RuntimeError('Interactive lease failed with code ' + str(current.error.code))
                ready = json.loads(current.to_json())['response']; break
            print('FROZEN_EVAL_LEASE_PENDING', int(time.monotonic() - began), flush=True); time.sleep(10)
        if ready is None:
            raise TimeoutError('Bounded native GPU lease not ready')
        (stage / 'private_connection.json').write_text(json.dumps(ready))
        remote = KaggleJupyter(ready)
        lines = remote.execute("import os,json,torch,numpy as np\nprint('RESOURCE_PROOF '+json.dumps(dict(os=os.name,kaggle=os.environ.get('KAGGLE_KERNEL_RUN_TYPE'),torch=torch.__version__,numpy=np.__version__,devices=torch.cuda.device_count(),names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])))\n", timeout=90)
        proof = next(json.loads(line.split(' ', 1)[1]) for line in lines if line.startswith('RESOURCE_PROOF ')); write_new(out / 'actual_resource_proof.json', proof)
        if proof['devices'] != 2 or proof['torch'] != '2.11.0+cu130' or proof['numpy'] != '2.1.3' or any('T4' not in n for n in proof['names']):
            raise ValueError('Original T4 runtime required, no numerical fallback')
        remote.execute(code, timeout=90)
        fresh = json.loads(kaggle.api.quota_view().to_json()); budget = int(available(fresh) - 60)
        write_new(out / 'actual_execution_budget.json', dict(quota=fresh, worker_budget_seconds=budget, worker_internal_reserve_seconds=120, stage='Evaluationonly ofcompletedmodels', new_fits=0))
        def on_line(line):
            with (stage / 'remote_stdout.log').open('a', encoding='utf-8') as f:
                f.write(line + '\n')
            if any(s in line for s in ['FROZEN_', 'VALIDATION_LOCKED', 'FINAL_COMPLETE', 'Traceback', 'Error:']):
                print(line[:2600], flush=True)
        log(ROOT, 'v126 actual2T4interactive READY, chấmđúng3v122states/88epochs, 0newfits. Unit/import/4VALactualpixel/score/gate trước134VAL, 702trainingpoint/fullstreamguards, rồiVALlock trướcFinal333. Freequota actual còn=' + str(available(fresh)) + 's; runtimebudget=' + str(budget) + 's, reserved120s, khônglocal/paid/partialscore.')
        remote.execute('run_evaluation(' + str(budget) + ')', timeout=budget + 120, on_line=on_line)
        files = remote.collect('results', out / 'kaggle_outputs', stage / 'download')
        write_new(out / 'cloud_output_collection.json', dict(status='FROZEN_EVALUATION_WORKER_FINISHED_INSPECT_METRICS', kernel=r.slug, session_id=session_id, files=files, new_fits=0, local_heavy_compute=False))
        final = out / 'kaggle_outputs/results/study/final/final_report.json'
        if final.is_file():
            print('FROZEN_FINAL_REPORT_COLLECTED', json.dumps(json.loads(final.read_text())['target_met']), flush=True)
        else:
            evidence = {}
            for name in ['validation_stop.json', 'budget_stop.json', 'preselection_summary.json']:
                path = out / 'kaggle_outputs/results/study' / name
                if path.is_file():
                    evidence[name] = json.loads(path.read_text())
            write_new(out / 'evaluation_stop_evidence.json', dict(status='NO_COMPLETE_FINAL', evidence=evidence, new_fits=0, local_heavy_compute=False))
            log(ROOT, 'v126chưaFinalhoànchỉnh; giữ3frozenmodels/outputs: ' + json.dumps(evidence, ensure_ascii=False) + '. Khônghạfloor/tolerance/GT/metric. Xemevaluation_stop_evidence.json.')
    finally:
        with kaggle.api.build_kaggle_client() as client:
            request = ApiCancelKernelSessionRequest(); request.kernel_session_id = session_id
            response = client.kernels.kernels_api_client.cancel_kernel_session(request)
        write_new(out / 'shutdown_receipt.json', dict(session_id=session_id, error_message=response.error_message, exact_owned_session=True))
        print('FROZEN_EVAL_GPU_CANCEL_ACK', bool(response.error_message), flush=True)


if __name__ == '__main__':
    main()
