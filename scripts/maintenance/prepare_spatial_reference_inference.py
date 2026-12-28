"""Quota-bounded free T4 inference from immutable weights and an existing fusion VAL lock."""
from __future__ import annotations
import ast
import base64
import datetime
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.storage_paths import output_path
from src.e4_artifacts import write_new, sha, log


def main():
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, ApiGetKernelSessionStatusRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    out = output_path(ROOT, 'system_evidence', 'v117_spatial_reference_inference')
    if (out / 'submission_intent.json').exists():
        raise FileExistsError('Inspect remote before any retry')
    fusion = output_path(ROOT, 'shared_evaluation', 'v115_spatial_context_score_fusion') / 'validation_only_attempt2'
    lock = fusion / 'kaggle_outputs/results/study/validation/locked_configuration.json'
    done = json.loads((fusion / 'kaggle_outputs/results/study/validation_complete.json').read_text())
    if done['status'] != 'FUSION_VAL_LOCKED_BEFORE_REFERENCE_INFERENCE' or done['lock_sha256'] != sha(lock):
        raise ValueError('Actual complete fusion validation lock required')
    receipt = json.loads((fusion / 'submission_receipt.json').read_text())
    fusion_ref = receipt['actual_ref'].removeprefix('/code/')
    v110 = output_path(ROOT, 'shared_evaluation', 'v110_local_spatial_mil')
    capsule = json.loads((v110 / 'execution_code_capsule_revision3.json').read_text())
    archive = Path(os.environ['LOCALAPPDATA']) / 'DACN_E4_execution/local_spatial_study_v110/revision3/code_bundle_deflate9.zip'
    driver = ROOT / 'scripts/maintenance/kaggle_spatial_reference_inference.py'
    ast.parse(driver.read_text())
    kaggle.api.authenticate()
    quota = json.loads(kaggle.api.quota_view().to_json())
    gpu = quota['gpuQuota']
    duration = lambda v: float(re.match(r'[0-9]+(?:\.[0-9]+)?', str(v))[0])
    remaining = duration(gpu['totalTimeAllowed']) - duration(gpu.get('timeUsed', '0s')) - duration(gpu.get('timeReserved', '0s'))
    timeout = int(min(7200, remaining - 300))
    if gpu.get('isPayToScaleEnabled', False) or timeout < 3000:
        raise RuntimeError('Actual free quota insufficient; checkpoint and wait, never paid/local fallback')
    encoded = base64.b64encode(archive.read_bytes()).decode()
    code = 'expected=' + repr(capsule['files']) + '\narchive_sha=' + repr(sha(archive)) + '\nencoded=' + repr([encoded[i:i + 50000] for i in range(0, len(encoded), 50000)]) + '\ndriver_b64=' + repr(base64.b64encode(driver.read_bytes()).decode()) + '\ndriver_sha=' + repr(sha(driver)) + '\n'
    code += '''import os,sys,json,hashlib,base64,zipfile,io,subprocess
from pathlib import Path
work=Path('/tmp/spatial_reference_bundle_v117');work.mkdir()
raw=base64.b64decode(''.join(encoded),validate=True);assert hashlib.sha256(raw).hexdigest()==archive_sha
with zipfile.ZipFile(io.BytesIO(raw)) as archive:
 assert set(archive.namelist())==set(expected)
 for name,digest in expected.items():
  value=archive.read(name);assert hashlib.sha256(value).hexdigest()==digest,name
  path=work/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(value)
value=base64.b64decode(driver_b64,validate=True);assert hashlib.sha256(value).hexdigest()==driver_sha
(work/'scripts/maintenance/kaggle_spatial_reference_inference.py').write_bytes(value)
def mounted(ref):
 path=Path('/kaggle/input/notebooks')/ref
 return path if path.is_dir() else Path('/kaggle/input')/ref.split('/')[-1]
source=mounted('laqun0211/dacn-e4-output-republish-v087');assert json.loads((source/'transport_verification.json').read_text())['status']=='ORIGINAL_OUTPUT_BYTES_REPUBLISHED_AND_HASH_VERIFIED'
spatial=mounted('laqun0211/dacn-e4-spatial-validation-republish-v116');transfer=json.loads((spatial/'transport_verification.json').read_text());assert transfer['status']=='SPATIAL_T4_WEIGHTS_AND_VAL_SCORES_BYTE_IDENTICAL_REPUBLISHED' and transfer['held_reads']==0
'''
    code += f"lock=mounted({fusion_ref!r})/'results/study/validation/locked_configuration.json'\nassert hashlib.sha256(lock.read_bytes()).hexdigest()=={sha(lock)!r}\n"
    code += "out=Path('/kaggle/working/results');out.mkdir();(out/'input_hashes.json').write_text(json.dumps(dict(original_capsule=expected,driver_sha256=driver_sha),indent=2))\nenv={**os.environ,'PYTHONPATH':str(work),'CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'1'}\nwith (out/'pip.log').open('x') as f:\n installed=subprocess.run([sys.executable,'-m','pip','install','--no-deps','-r',str(work/'requirements.txt')],cwd=work,env=env,stdout=f,stderr=subprocess.STDOUT)\nassert installed.returncode==0\n"
    code += f"command=[sys.executable,'-u',str(work/'scripts/maintenance/kaggle_spatial_reference_inference.py'),'--input','/kaggle/input','--source',str(source/'results/full'),'--spatial',str(spatial/'results/study'),'--development',str(work/'development_manifest.json'),'--final-manifest',str(work/'final_manifest.json'),'--lock',str(lock),'--out',str(out/'study'),'--budget-seconds',{str(timeout - 60)!r}]\n"
    code += "with (out/'inference.log').open('x') as f:\n process=subprocess.Popen(command,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)\n for line in process.stdout:f.write(line);f.flush();print(line,end='',flush=True)\n if process.wait():raise RuntimeError('Reference inference blocked; preserve scores/lock, no numerical/local/paid fallback')\n"
    ast.parse(code)
    nb = dict(cells=[dict(cell_type='code', id='same-frozen-spatial-reference-v117', execution_count=None, metadata={}, outputs=[], source=code.splitlines(keepends=True))], metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')), nbformat=4, nbformat_minor=5)
    r = ApiSaveKernelRequest()
    r.slug = 'laqun0211/dacn-e4-spatial-reference-inference-v117'
    r.new_title = 'dacn e4 spatial reference inference v117'
    r.text = json.dumps(nb, separators=(',', ':'))
    r.language = 'python'
    r.kernel_type = 'notebook'
    r.is_private = True
    r.enable_gpu = True
    r.enable_tpu = False
    r.enable_internet = True
    r.machine_shape = 'NvidiaTeslaT4'
    r.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    r.session_timeout_seconds = timeout
    r.docker_image = json.loads((ROOT / 'outputs/system_evidence/v079_kaggle_full_pipeline/main_submission_intent.json').read_text())['docker_image']
    r.docker_image_pinning_type = 'original'
    r.dataset_data_sources = ['laqun0211/dacn-e4-multimodal-full-code-v079', 'picekl/accident', 'laqun0211/dacn-e4-ua-source-v075']
    r.kernel_data_sources = ['laqun0211/dacn-e4-output-republish-v087', 'laqun0211/dacn-e4-spatial-validation-republish-v116', fusion_ref]
    write_new(out / 'executed_notebook.json', nb)
    write_new(out / 'submission_intent.json', dict(kernel=r.slug, at=datetime.datetime.now(datetime.timezone.utc).isoformat(), quota=quota, free_gpu_seconds_before=remaining, max_session_seconds=timeout, notebook_sha256=sha(out / 'executed_notebook.json'), driver_sha256=sha(driver), original_archive_sha256=sha(archive), lock_sha256=sha(lock), sources=dict(datasets=list(r.dataset_data_sources), notebooks=list(r.kernel_data_sources)), new_fits=0, platform='Free Kaggle T4x2', paid=False, local_heavy_compute=False))
    try:
        with kaggle.api.build_kaggle_client() as client:
            http = client._http_client
            http._init_session()
            send = http._session.send
            def bounded(request, **kwargs):
                kwargs.setdefault('timeout', (10, 90))
                return send(request, **kwargs)
            http._session.send = bounded
            warm = ApiGetKernelSessionStatusRequest()
            warm.user_name = 'laqun0211'
            warm.kernel_slug = 'dacn-e4-spatial-scene-preflight-v109'
            warm.version_label = kaggle.api._kernel_version_label('1')
            client.kernels.kernels_api_client.get_kernel_session_status(warm)
            response = client.kernels.kernels_api_client.save_kernel(r)
        result = dict(actual_ref=response.ref, url=response.url, version=response.version_number, error=response.error, invalid_datasets=list(response.invalid_dataset_sources or []), invalid_kernels=list(response.invalid_kernel_sources or []))
        write_new(out / 'submission_receipt.json', result)
        print(json.dumps(result), flush=True)
        log(ROOT, 'Đã gửi v117 inference-only lên freeT4x2: ' + response.url + '; đúng3trọngsốv110/khóav115VAL SHA, 0newfits. 4VALrealMP4 pixel/score/nativegate/event parity trước333reference. Actualfree=' + str(remaining) + 's, timeout=' + str(timeout) + 's. CóattachUA-source-v075 đầyđủ, khônglaptop/paid/partialF1.')
    except Exception as exc:
        write_new(out / 'submission_unknown.json', dict(exception_type=type(exc).__name__, warning='Inspect remote before retry'))
        print('SUBMISSION_UNKNOWN', type(exc).__name__, flush=True)


if __name__ == '__main__':
    main()
