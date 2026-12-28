"""Try a bounded native Kaggle T4 lease, then the exact locked v118 bundle on cloud."""
from __future__ import annotations
import ast
import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.e4_artifacts import reserve, write_new, sha, log
from src.storage_paths import output_path
from scripts.maintenance.kaggle_jupyter_transport import KaggleJupyter


def main():
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, ApiCreateKernelSessionRequest, ApiCancelKernelSessionRequest, ApiGetKernelSessionStatusRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    from kagglesdk.kaggle_http_client import KaggleHttpClient
    original = KaggleHttpClient._init_session
    def bounded_init(self):
        result = original(self)
        if not getattr(self, '_bounded_interactive', False):
            send = self._session.send
            def bounded(request, **kwargs):
                kwargs.setdefault('timeout', (10, 45))
                return send(request, **kwargs)
            self._session.send = bounded
            self._bounded_interactive = True
        return result
    KaggleHttpClient._init_session = bounded_init
    out = reserve(ROOT, 'system_evidence', 'v121_interactive_spatial_execution', source='Same locked v118 code/data/recipe; native Kaggle SDK/Jupyter T4 lease alternative after batchqueue>40min. No local ML.')
    study_out = output_path(ROOT, 'shared_evaluation', 'v118_linear_spatial_mil')
    if (study_out / 'submission_intent.json').exists():
        raise RuntimeError('Existing full submission must continue; never duplicate it')
    stage = Path(os.environ['LOCALAPPDATA']) / 'DACN_E4_execution/linear_spatial_interactive_v121'
    stage.mkdir()
    pref = output_path(ROOT, 'system_evidence', 'v119_linear_spatial_preflight')
    original_nb = json.loads((pref / 'attempt1/executed_notebook.json').read_text())
    source = ''.join(original_nb['cells'][0]['source'])
    source = re.sub(r'RUN_BUDGET_SECONDS=\d+\n', 'RUN_BUDGET_SECONDS=budget\n', source, count=1)
    source = source.replace("work=Path('/tmp/linear_spatial_bundle_v118');work.mkdir()", "work=Path('/tmp/linear_spatial_bundle_v118_'+stage);work.mkdir()")
    source = source.replace("out=Path('/kaggle/working/results');out.mkdir()", "out=Path('/kaggle/working/preflight_results' if stage=='preflight' else '/kaggle/working/results');out.mkdir()")
    if "command.append('--preflight-only')" not in source:
        raise ValueError('Expected engineering-only source entry missing')
    source = source.replace("command.append('--preflight-only')", "if stage=='preflight':command.append('--preflight-only')")
    prefix = '''def run_stage(stage,budget):
    import json,time,threading,traceback
    from pathlib import Path
    assert stage in ['preflight','full']
    if stage=='full':
        gate=Path('/kaggle/working/preflight_results/study/preflight_complete.json')
        assert json.loads(gate.read_text())['status']=='LINEAR_SPATIAL_FULL_EXECUTION_PREFLIGHT_PASS'
        actual=json.loads((gate.parent/'framepack_gpu_preflight.json').read_text())
        assert actual['parameter_count']==129 and actual['max_probability_delta']<=1e-5
        for name in ['linear_spatial_v118','linear_spatial_inference']:
            old=Path('/tmp')/name;preserved=Path('/tmp')/(name+'_preflight_preserved')
            if old.exists():
                assert not preserved.exists();old.rename(preserved)
    stop=threading.Event();started=time.monotonic()
    def heartbeat():
        while not stop.wait(30):
            root=Path('/kaggle/working/results/study')
            counts={phase:sum(len(p.read_text().splitlines()) for p in (root/('inference_'+phase)).glob('*/completed.jsonl')) for phase in ['validation','final']}
            print('CLOUD_STAGE_HEARTBEAT '+json.dumps(dict(stage=stage,elapsed_s=time.monotonic()-started,completed_video_counts=counts)),flush=True)
    threading.Thread(target=heartbeat,daemon=True).start()
    error=None
    try:
'''
    entry = prefix + ''.join('        ' + line + '\n' for line in source.splitlines())
    entry += '''    except BaseException as exc:
        error=type(exc).__name__;traceback.print_exc()
    finally:
        stop.set();root=Path('/kaggle/working/preflight_results' if stage=='preflight' else '/kaggle/working/results');root.mkdir(exist_ok=True)
        (root/'transport_stage_result.json').write_text(json.dumps(dict(stage=stage,error_type=error,elapsed_s=time.monotonic()-started)))
    print('REMOTE_STAGE_DONE',stage,error,flush=True)
print('REMOTE_STAGE_ENTRY_READY',flush=True)
'''
    ast.parse(entry)
    nb = dict(cells=[dict(cell_type='code', id='native-spatial-stage-entry-v121', execution_count=None, metadata={}, outputs=[], source=entry.splitlines(keepends=True))], metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')), nbformat=4, nbformat_minor=5)
    quota = json.loads(kaggle.api.quota_view().to_json())
    def available(snapshot):
        g = snapshot['gpuQuota']
        if g.get('isPayToScaleEnabled', False):
            raise RuntimeError('Only free quota allowed')
        parse = lambda x: float(re.match(r'[0-9]+(?:\.[0-9]+)?', str(x))[0])
        return parse(g['totalTimeAllowed']) - parse(g.get('timeUsed', '0s')) - parse(g.get('timeReserved', '0s'))
    if available(quota) < 3800:
        raise RuntimeError('Insufficient free quota; preserve existing batch chain')
    write_new(out / 'executed_stage_entry.json', nb)
    write_new(out / 'execution_plan.json', dict(status='BOUNDED_INTERACTIVE_LEASE_TRIAL', original_v118_capsule_sha256=sha(study_out / 'execution_code_capsule_revision1.json'), entry_sha256=sha(out / 'executed_stage_entry.json'), quota=quota, lease_wait_seconds=180, max_gpu_requests=2, old_batch='laqun0211/dacn-e4-linear-spatial-preflight-v119/1', handoff='Only after actual twoT4/cu130 proof and absence of fullv118submission; stop verified own networkcoordinator and cancel exact duplicatepref session, preserve all artifacts.', stage_policy='Same129param/models/data/recipe; preflight actual4TRAIN before fullstage in sameVM. Only transport/tmp/output-stage paths differ. All remotecredentials remainLOCALAPPDATA.', local_operations='Network/code/metadata only'))
    specs = json.loads((Path(os.environ['LOCALAPPDATA']) / 'DACN_E4_execution/linear_spatial_study_v118/revision1/bundle/framepack_source_specs.json').read_text())
    r = ApiSaveKernelRequest()
    r.slug = 'laqun0211/dacn-e4-linear-spatial-interactive-v121'
    r.new_title = 'dacn e4 linear spatial interactive v121'
    r.text = json.dumps(nb, separators=(',', ':'))
    r.language = 'python'; r.kernel_type = 'notebook'; r.is_private = True
    r.enable_gpu = True; r.enable_tpu = False; r.enable_internet = True
    r.machine_shape = 'NvidiaTeslaT4'; r.kernel_execution_type = KernelExecutionType.QUICK_SAVE
    r.session_timeout_seconds = int(available(quota) - 300)
    r.docker_image = json.loads((ROOT / 'outputs/system_evidence/v079_kaggle_full_pipeline/main_submission_intent.json').read_text())['docker_image']
    r.docker_image_pinning_type = 'original'
    r.dataset_data_sources = ['laqun0211/dacn-e4-multimodal-full-code-v079', 'picekl/accident', 'laqun0211/dacn-e4-ua-source-v075']
    r.kernel_data_sources = ['laqun0211/dacn-e4-output-republish-v087'] + [s['kernel'] for s in specs['pilot_sources'] + specs['full_sources']]
    with kaggle.api.build_kaggle_client() as client:
        warm = ApiGetKernelSessionStatusRequest(); warm.user_name = 'laqun0211'; warm.kernel_slug = 'dacn-e4-spatial-context-fusion-v115'; warm.version_label = kaggle.api._kernel_version_label('1')
        client.kernels.kernels_api_client.get_kernel_session_status(warm)
        saved = client.kernels.kernels_api_client.save_kernel(r)
        write_new(out / 'notebook_receipt.json', dict(actual_ref=saved.ref, version=saved.version_number, url=saved.url, error=saved.error, invalid_datasets=list(saved.invalid_dataset_sources or []), invalid_kernels=list(saved.invalid_kernel_sources or [])))
        if saved.error or saved.invalid_dataset_sources or saved.invalid_kernel_sources:
            raise RuntimeError('Interactive Notebook inputs rejected; keep original batch')
        create = ApiCreateKernelSessionRequest(); create.slug = r.slug; create.language = 'python'; create.kernel_type = 'notebook'; create.machine_shape = 'NvidiaTeslaT4'; create.docker_image = r.docker_image; create.enable_internet = True
        operation = client.kernels.kernels_api_client.create_kernel_session(create)
        initial = json.loads(operation.to_json()); (stage / 'private_operation_initial.json').write_text(json.dumps(initial))
    session_id = int(initial['metadata']['kernelSessionId'])
    write_new(out / 'lease_receipt.json', dict(session_id=session_id, operation_name=operation.name, source='ActualCreateKernelSessionmetadata', GPU_request='FreeT4', private_connection_in_repo=False))
    def cancel():
        with kaggle.api.build_kaggle_client() as client:
            request = ApiCancelKernelSessionRequest(); request.kernel_session_id = session_id
            response = client.kernels.kernels_api_client.cancel_kernel_session(request)
        path = out / 'shutdown_receipt.json'
        if not path.exists():
            write_new(path, dict(session_id=session_id, error_message=response.error_message, exact_owned_session=True))
        print('INTERACTIVE_SESSION_CANCEL_ACK', session_id, bool(response.error_message), flush=True)
    try:
        started = time.monotonic(); ready = None
        while time.monotonic() - started < 180:
            with kaggle.api.build_kaggle_client() as client:
                current = client.common.operations_client.get_operation(name=operation.name)
            if current.done:
                if current.error:
                    write_new(out / 'lease_error.json', dict(code=current.error.code, message=current.error.message)); return
                ready = json.loads(current.to_json())['response']; break
            print('INTERACTIVE_LEASE_PENDING', int(time.monotonic() - started), flush=True); time.sleep(10)
        if ready is None:
            log(ROOT, 'v121 alternateinteractiveT4 lease khôngREADY trong180s; hủyđúnglease thử, giữ batchv119/coordinator cũ, khôngđổi model/data/recipe hoặcCPUlocalfallback.'); return
        (stage / 'private_connection.json').write_text(json.dumps(ready))
        remote = KaggleJupyter(ready)
        lines = remote.execute("import os,json,torch,numpy as np\nprint('RESOURCE_PROOF '+json.dumps(dict(os=os.name,kaggle=os.environ.get('KAGGLE_KERNEL_RUN_TYPE'),torch=torch.__version__,numpy=np.__version__,devices=torch.cuda.device_count(),names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])))\n", timeout=90)
        proof = next(json.loads(line.split(' ', 1)[1]) for line in lines if line.startswith('RESOURCE_PROOF '))
        write_new(out / 'actual_resource_proof.json', proof)
        if proof['devices'] != 2 or proof['torch'] != '2.11.0+cu130' or proof['numpy'] != '2.1.3' or any('T4' not in n for n in proof['names']):
            raise RuntimeError('Actual original T4 runtime unavailable')
        if (study_out / 'submission_intent.json').exists():
            log(ROOT, 'v121 đãcóGPUinteractive nhưngfullv118batchđãđượcgửi; hủyinteractive đểtránhduplicate, giữchainbatch.'); return
        coordinator = Path(os.environ['LOCALAPPDATA']) / 'DACN_E4_execution/linear_spatial_study_v118/revision1/coordinator/execution_once.json'
        identity = json.loads(coordinator.read_text()); pid = int(identity['pid'])
        ps = "$taskProcess=Get-CimInstance Win32_Process -Filter 'ProcessId=" + str(pid) + "'; if ($taskProcess -and $taskProcess.CommandLine -match 'continue_linear_spatial_cloud.py') { Stop-Process -Id " + str(pid) + "; Write-Output 'STOPPED_OWN_NETWORK_COORDINATOR_FOR_VERIFIED_GPU_HANDOFF' }"
        stopped = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True)
        if stopped.returncode or (study_out / 'submission_intent.json').exists():
            raise RuntimeError('Existing coordinator/full submission needs inspection before handoff')
        old_identity = json.loads((Path(os.environ['LOCALAPPDATA']) / 'DACN_E4_execution/linear_spatial_study_v118/revision1/queued_session_identity.json').read_text())
        if old_identity['kernel'] != 'laqun0211/dacn-e4-linear-spatial-preflight-v119' or old_identity['version'] != 1:
            raise ValueError('Duplicate queued session identity differs')
        with kaggle.api.build_kaggle_client() as client:
            request = ApiCancelKernelSessionRequest(); request.kernel_session_id = old_identity['session_id']; response = client.kernels.kernels_api_client.cancel_kernel_session(request)
        write_new(out / 'duplicate_batch_preflight_cancellation.json', dict(session_id=old_identity['session_id'], error_message=response.error_message, reason='Replacement actual2T4/cu130 lease verified; preserve original batch receipt/artifacts, no completedexperimentalmodel cancelled.'))
        log(ROOT, 'v121 actual2T4/cu130interactive đãREADY; chuyểncùngv118R1capsule sangsameVMpreflight→full đểkhôngchờbatchlần2. Dừngđúngnetworkcoordinator cũ, hủyđúngduplicatev119 từAPIresolvedsessionID; khôngđổidata/model/recipe/threshold/GT, max2requests đượcgiữ.')
        remote.execute(entry, timeout=90)
        def on_line(line):
            if any(s in line for s in ['EPOCH ', 'RUN_COMPLETE', 'CLOUD_STAGE_HEARTBEAT', 'REMOTE_STAGE_DONE', 'PREFLIGHT_PASS', 'VALIDATION_LOCKED', 'FINAL_COMPLETE', 'Traceback', 'Error:']):
                print(line[:2200], flush=True)
            with (stage / 'remote_stdout.log').open('a', encoding='utf-8') as f:
                f.write(line + '\n')
        remote.execute("run_stage('preflight',840)", timeout=1000, on_line=on_line)
        gate = remote.file_json('preflight_results/study/preflight_complete.json')
        actual = remote.file_json('preflight_results/study/framepack_gpu_preflight.json')
        if gate['status'] != 'LINEAR_SPATIAL_FULL_EXECUTION_PREFLIGHT_PASS' or actual['parameter_count'] != 129 or actual['max_probability_delta'] > 1e-5:
            raise RuntimeError('Actual same-VM preflight failed; never start full')
        files = remote.collect('preflight_results', out / 'preflight/kaggle_outputs', stage / 'preflight_download')
        write_new(out / 'verified_preflight_collection.json', dict(status='ACTUAL_SAME_VM_129PARAM_PREFLIGHT_PASS', files=files, proof=actual, new_fits=0, held_reads=0))
        fresh = json.loads(kaggle.api.quota_view().to_json()); remaining = available(fresh); budget = int(remaining - 360)
        if budget < 3600:
            log(ROOT, 'v121 preflightPASS nhưngactualfree khôngđủfullbudget; dừngsạchkhôngfit, giữevidence/quotacheckpoint.'); return
        write_new(study_out / 'interactive_execution_intent.json', dict(kernel=r.slug, session_id=session_id, original_capsule_sha256=sha(study_out / 'execution_code_capsule_revision1.json'), actual_preflight_sha256=sha(out / 'verified_preflight_collection.json'), quota=fresh, script_budget_seconds=budget, models='3fresh129parameterheads asoriginalv118plan', platform='FreeKaggleT4Interactive', local_heavy_compute=False))
        log(ROOT, 'v118 sameVMinteractive actualpreflightPASS; bắtđầu3freshseeds theoR1đãkhóa, actualfree=' + str(remaining) + 's, scriptbudget=' + str(budget) + 's. Fullroot vẫnkiểmunit/import/pilot/budget trướcfit; VALfloor.4 trướcFinal giữ.')
        remote.execute("run_stage('full'," + str(budget) + ')', timeout=budget + 240, on_line=on_line)
        files = remote.collect('results', study_out / 'kaggle_outputs', stage / 'full_download')
        write_new(study_out / 'cloud_output_collection.json', dict(status='INTERACTIVE_WORKER_FINISHED_INSPECT_STAGE_AND_EXPERIMENT_STATUS', kernel=r.slug, session_id=session_id, files=files, platform='KaggleT4Interactive', local_heavy_compute=False))
        final = study_out / 'kaggle_outputs/results/study/final/final_report.json'
        if final.is_file():
            subprocess.run([sys.executable, '-X', 'utf8', 'scripts/maintenance/summarize_spatial_studies.py', '--version', 'v118'], cwd=ROOT, check=True)
        else:
            outcome = {}
            for name in ['validation_stop.json', 'budget_stop.json', 'training_complete.json', 'preselection_summary.json']:
                path = study_out / 'kaggle_outputs/results/study' / name
                if path.is_file():
                    outcome[name] = json.loads(path.read_text())
            write_new(study_out / 'interactive_study_stop_evidence.json', dict(status='NO_COMPLETE_FINAL', evidence=outcome, local_heavy_compute=False))
            log(ROOT, 'v118 sameVM kếtthúcchưaFinalhoànchỉnh, giữoutputs/grid/checkpoints: ' + json.dumps(outcome, ensure_ascii=False) + '. Khônghạfloor/tolerance/GT/metric/partialcohortF1.')
    finally:
        cancel()


if __name__ == '__main__':
    main()
