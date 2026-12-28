"""Small code/metadata capsule and free Kaggle CPU score-fusion submissions."""
from __future__ import annotations
import argparse
import ast
import base64
import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.storage_paths import output_path, processed_release_path
from src.e4_artifacts import write_new, sha, log
OUT = output_path(ROOT, 'shared_evaluation', 'v115_spatial_context_score_fusion')
STAGE = Path(os.environ['LOCALAPPDATA']) / 'DACN_E4_execution/spatial_context_fusion_v115/revision4'
CAPSULE = 'execution_code_capsule_revision4.json'


def prepare():
    if STAGE.exists():
        raise FileExistsError('Preserve capsule; explicit revision needed')
    source = Path(os.environ['LOCALAPPDATA']) / 'DACN_E4_execution/masked_motion_v101/final_bundle'
    bundle = STAGE / 'bundle'
    bundle.mkdir(parents=True)
    for path in source.rglob('*'):
        if path.is_file() and path.suffix in ['.py', '.json', '.txt'] and '__pycache__' not in path.parts:
            target = bundle / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    for name in ['src/score_level_fusion.py', 'tests/test_score_level_fusion.py', 'scripts/maintenance/kaggle_spatial_context_fusion.py', 'scripts/maintenance/kaggle_masked_motion_final.py', 'src/cloud_locked_finalization.py']:
        target = bundle / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    release = processed_release_path(ROOT, 'v010_spatial_scene_supervision')
    for name in ['development_manifest.json', 'background_observations.json']:
        assert sha(bundle / name) == sha(release / name), 'Original context data and spatial source must match byte for byte'
    previous = output_path(ROOT, 'shared_evaluation', 'v101_masked_motion_background_calibration')
    old_study = previous / 'final_kaggle_outputs/results/study'
    shutil.copyfile(old_study / 'validation/locked_configuration.json', bundle / 'context_original_lock.json')
    context = [s['spec'] for s in json.loads((old_study / 'verified_training_sources.json').read_text())['sources'] if s['spec']['condition'] in ['ad_bg0', 'ad_bg1']]
    preflight = output_path(ROOT, 'system_evidence', 'v113_local_spatial_execution_preflight')
    sources = dict(spatial=dict(kernel='laqun0211/dacn-e4-spatial-validation-republish-v116', version=1, original_kernel='laqun0211/dacn-e4-local-spatial-study-v110/1'), spatial_preflight=dict(kernel='laqun0211/dacn-e4-local-spatial-execution-pilot-v113', version=2, summary_sha256=sha(preflight / 'kaggle_outputs/results/study/preflight_complete.json')), context=context)
    write_new(bundle / 'fusion_sources.json', sources)
    plan = json.loads((OUT / 'research_plan.json').read_text())
    write_new(bundle / 'fusion_config.json', dict(schema='prospective_spatial_context_fusion_v1', seeds=[42, 123, 2026], thresholds=plan['validation']['thresholds'], new_fits=0, plan_sha256=sha(OUT / 'research_plan.json')))
    for path in bundle.rglob('*.py'):
        ast.parse(path.read_text(encoding='utf-8-sig'))
    expected = {p.relative_to(bundle).as_posix(): sha(p) for p in sorted(bundle.rglob('*')) if p.is_file()}
    with zipfile.ZipFile(STAGE / 'code.zip', 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in expected:
            archive.writestr(name, (bundle / name).read_bytes())
    write_new(OUT / CAPSULE, dict(files=expected, sources=sources, archive_sha256=sha(STAGE / 'code.zip'), archive_bytes=(STAGE / 'code.zip').stat().st_size, status='AST_HASH_CHECKED_PENDING_KAGGLE_TESTS', local_operations='Code/metadata bytes only', change='Validation-only phase after v110 VALfloor failure; byte-republished input. Numericaloperators/grid/models unchanged.'))
    print('FUSION_CAPSULE_READY', (STAGE / 'code.zip').stat().st_size, flush=True)


def submit(mode):
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, ApiGetKernelSessionStatusRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    destination = OUT / ('validation_only_attempt2' if mode == 'validation' else mode)
    if (destination / 'submission_intent.json').exists():
        raise FileExistsError('Inspect uncertain remote before any retry')
    capsule = json.loads((OUT / CAPSULE).read_text())
    refs = ['laqun0211/dacn-e4-output-republish-v087'] + [s['kernel'] for s in capsule['sources']['context']]
    refs.append(capsule['sources']['spatial_preflight' if mode == 'preflight' else 'spatial']['kernel'])
    if mode == 'full':
        val = OUT / 'validation_only_attempt2'
        completed = json.loads((val / 'kaggle_outputs/results/study/validation_complete.json').read_text())
        locked = val / 'kaggle_outputs/results/study/validation/locked_configuration.json'
        if completed['status'] != 'FUSION_VAL_LOCKED_BEFORE_REFERENCE_INFERENCE' or completed['lock_sha256'] != sha(locked):
            raise ValueError('Completed fusion validation lock required')
        lock_value = json.loads(locked.read_text())
        if any(lock_value['profiles'][name]['ensemble'] not in ['context_primary', 'context_secondary'] for name in ['Primary', 'Secondary']):
            raise ValueError('Selected spatial alternatives require exact frozenGPUinference, never substitute context')
        validation_receipt = json.loads((val / 'submission_receipt.json').read_text())
        validation_ref = validation_receipt['actual_ref'].removeprefix('/code/')
        refs.append(validation_ref)
        gate = OUT / 'preflight/kaggle_outputs/results/study/preflight_complete.json'
        if json.loads(gate.read_text())['status'] != 'SPATIAL_CONTEXT_FUSION_ENGINEERING_PREFLIGHT_PASS':
            raise ValueError('Actual Kaggle fusion unit/import/4TRAIN smoke PASS required')
        receipt = json.loads((OUT / 'preflight/submission_receipt.json').read_text())
        refs.append(receipt['actual_ref'].removeprefix('/code/'))
    encoded = base64.b64encode((STAGE / 'code.zip').read_bytes()).decode('ascii')
    code = 'expected=' + repr(capsule['files']) + '\narchive_sha=' + repr(capsule['archive_sha256']) + '\nencoded=' + repr([encoded[i:i + 50000] for i in range(0, len(encoded), 50000)]) + '\n'
    code += '''import os,sys,json,base64,hashlib,io,zipfile,subprocess
from pathlib import Path
raw=base64.b64decode(''.join(encoded),validate=True);assert hashlib.sha256(raw).hexdigest()==archive_sha
work=Path('/tmp/spatial_context_fusion_v115');work.mkdir()
with zipfile.ZipFile(io.BytesIO(raw)) as archive:
 assert set(archive.namelist())==set(expected)
 for name,digest in expected.items():
  value=archive.read(name);assert hashlib.sha256(value).hexdigest()==digest,name
  path=work/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(value)
source=Path('/kaggle/input/notebooks/laqun0211/dacn-e4-output-republish-v087')
if not source.is_dir():source=Path('/kaggle/input/dacn-e4-output-republish-v087')
assert json.loads((source/'transport_verification.json').read_text())['status']=='ORIGINAL_OUTPUT_BYTES_REPUBLISHED_AND_HASH_VERIFIED'
out=Path('/kaggle/working/results');out.mkdir();(out/'input_hashes.json').write_text(json.dumps(expected,indent=2))
env={**os.environ,'PYTHONPATH':str(work),'OMP_NUM_THREADS':'2'}
with (out/'pip.log').open('x') as f:
 result=subprocess.run([sys.executable,'-m','pip','install','--no-deps','-r',str(work/'requirements.txt')],cwd=work,env=env,stdout=f,stderr=subprocess.STDOUT)
assert result.returncode==0,'Pinned dependencies unavailable; no local fallback'
command=[sys.executable,'-u',str(work/'scripts/maintenance/kaggle_spatial_context_fusion.py'),'--input','/kaggle/input','--source',str(source/'results/full'),'--config',str(work/'fusion_config.json'),'--sources',str(work/'fusion_sources.json'),'--development',str(work/'development_manifest.json'),'--background',str(work/'background_observations.json'),'--context-lock',str(work/'context_original_lock.json'),'--final-manifest',str(work/'final_manifest.json'),'--legacy',str(work/'legacy_metrics.json'),'--out',str(out/'study')]
'''
    if mode == 'preflight':
        code += "command.append('--preflight-only')\n"
    elif mode == 'validation':
        code += "command.append('--validation-only')\n"
        transfer = json.loads((output_path(ROOT, 'system_evidence', 'v116_spatial_validation_republish') / 'submission_intent.json').read_text())
        code += "transfer=Path('/kaggle/input/notebooks/laqun0211/dacn-e4-spatial-validation-republish-v116/transport_verification.json')\nif not transfer.is_file():transfer=Path('/kaggle/input/dacn-e4-spatial-validation-republish-v116/transport_verification.json')\nverified=json.loads(transfer.read_text())\nassert verified['status']=='SPATIAL_T4_WEIGHTS_AND_VAL_SCORES_BYTE_IDENTICAL_REPUBLISHED' and verified['source_manifest_sha256']==" + repr(transfer['manifest_sha256']) + " and verified['original_kernel']=='laqun0211/dacn-e4-local-spatial-study-v110/1' and verified['held_reads']==0\n"
    else:
        ref = receipt['actual_ref'].removeprefix('/code/')
        code += f"gate=Path('/kaggle/input/notebooks/{ref}/results/study/preflight_complete.json')\nif not gate.is_file():gate=Path('/kaggle/input/{ref.split('/')[-1]}/results/study/preflight_complete.json')\nassert hashlib.sha256(gate.read_bytes()).hexdigest()=={sha(gate)!r}\n"
        code += f"locked=Path('/kaggle/input/notebooks/{validation_ref}/results/study/validation/locked_configuration.json')\nif not locked.is_file():locked=Path('/kaggle/input/{validation_ref.split('/')[-1]}/results/study/validation/locked_configuration.json')\nassert hashlib.sha256(locked.read_bytes()).hexdigest()=={sha(locked)!r}\ncommand+=['--context-final-only','--external-lock',str(locked)]\n"
    code += '''with (out/'fusion.log').open('x') as f:
 process=subprocess.Popen(command,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 for line in process.stdout:f.write(line);f.flush();print(line,end='',flush=True)
 if process.wait():raise RuntimeError('Fusion blocked; preserve logs, no tolerance/GT/protocol/local fallback')
'''
    ast.parse(code)
    nb = dict(cells=[dict(cell_type='code', id='spatial-context-fusion-v115', execution_count=None, metadata={}, outputs=[], source=code.splitlines(keepends=True))], metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3')), nbformat=4, nbformat_minor=5)
    notebook = json.dumps(nb, separators=(',', ':'))
    request = ApiSaveKernelRequest()
    request.slug = 'laqun0211/dacn-e4-spatial-context-fusion-' + ('pilot-v115' if mode == 'preflight' else 'validation-v115' if mode == 'validation' else 'v115')
    request.new_title = request.slug.split('/')[1].replace('-', ' ')
    request.text = notebook
    request.language = 'python'
    request.kernel_type = 'notebook'
    request.is_private = True
    request.enable_gpu = False
    request.enable_tpu = False
    request.enable_internet = True
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    request.kernel_data_sources = refs
    request.session_timeout_seconds = 900 if mode == 'preflight' else 7200
    write_new(destination / 'executed_notebook.json', nb)
    write_new(destination / 'submission_intent.json', dict(kernel=request.slug, at=datetime.datetime.now(datetime.timezone.utc).isoformat(), notebook_sha256=sha(destination / 'executed_notebook.json'), bytes=len(notebook.encode()), platform='Free Kaggle CPU', new_fits=0, local_heavy_compute=False, mode=mode))
    kaggle.api.authenticate()
    try:
        with kaggle.api.build_kaggle_client() as client:
            http = client._http_client
            http._init_session()
            send = http._session.send
            def bounded(r, **kwargs):
                kwargs.setdefault('timeout', (10, 90))
                return send(r, **kwargs)
            http._session.send = bounded
            warm = ApiGetKernelSessionStatusRequest()
            warm.user_name = 'laqun0211'
            warm.kernel_slug = 'dacn-e4-spatial-scene-preflight-v109'
            warm.version_label = kaggle.api._kernel_version_label('1')
            client.kernels.kernels_api_client.get_kernel_session_status(warm)
            response = client.kernels.kernels_api_client.save_kernel(request)
        receipt = dict(actual_ref=response.ref, version=response.version_number, url=response.url, error=response.error, invalid_kernels=list(response.invalid_kernel_sources or []))
        write_new(destination / 'submission_receipt.json', receipt)
        print(json.dumps(receipt), flush=True)
        log(ROOT, 'Đã gửi v115 ' + mode + ' lên free Kaggle CPU: ' + response.url + '. Không fit mới; preflight chỉ unit/import/4 TRAIN cache và engineering spatial scores. Full fusion chỉ sau v110 hoàn tất, chọn134VAL rồi khóa trước333reference reads; không compute laptop.')
    except Exception as exc:
        write_new(destination / 'submission_unknown.json', dict(exception_type=type(exc).__name__, warning='Inspect remote before retry'))
        print('SUBMISSION_UNKNOWN', type(exc).__name__, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'preflight', 'validation', 'full'])
    args = parser.parse_args()
    prepare() if args.action == 'prepare' else submit(args.action)
