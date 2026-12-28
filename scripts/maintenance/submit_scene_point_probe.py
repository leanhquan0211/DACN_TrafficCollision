"""Preflight and submit exactly one private CPU Kaggle scene-point diagnostic."""
from __future__ import annotations
import ast
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import sha,write_new,log


def prepare():
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/scene_point_v064';output=ROOT/'outputs/shared_evaluations/v064_scene_point_localization_probe'
    if (output/'submission_intent.json').exists():raise FileExistsError('Already attempted submission; inspect remote before any retry')
    if not (ROOT/'outputs/system_evidence/v063_source_pts_decoder_integration/verification.json').exists():raise RuntimeError('Real video decoder smoke missing')
    bundle=stage/'bundle_attempt2';preparation=json.loads((output/'preparation_attempt2.json').read_text(encoding='utf-8'))
    for relative,expected in preparation['source_files'].items():
        if sha(bundle/relative)!=expected:raise ValueError('Bundle changed '+relative)
    command=[str(ROOT/'.venv/Scripts/python.exe'),'-I','-X','utf8','-c',
        "import sys, pathlib, importlib.util, torch;sys.path.insert(0,sys.argv[1]);from src.scene_point_probe import make_model,FEATURE_NAMES;from src.training_platform_guard import require_kaggle_training;spec=importlib.util.spec_from_file_location('worker',pathlib.Path(sys.argv[1])/'worker.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);x=torch.zeros(2,8,len(FEATURE_NAMES));assert all(make_model(m,len(FEATURE_NAMES))(x).shape==(2,8) for m in ['scene_frame_mlp','scene_causal_gru','causal_clock_gru']);print('ISOLATED_BUNDLE_IMPORT_AND_FORWARD_PASS')",str(bundle)]
    result=subprocess.run(command,capture_output=True,encoding='utf-8',env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1'})
    if result.returncode:raise RuntimeError(result.stderr)
    tests=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-X','utf8','-m','unittest','tests.test_scene_point_probe','tests.test_explicit_video_decoder','tests.test_training_platform_guard','-v'],capture_output=True,encoding='utf-8',env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1'})
    if tests.returncode:raise RuntimeError(tests.stderr)
    hashes=preparation['source_files']
    source=r'''import os,sys,json,hashlib,zipfile,subprocess,shutil
from pathlib import Path
expected=EXPECTED_FILES
work=Path('/tmp/dacn_scene_point_v064');work.mkdir(exist_ok=False)
mount=Path('/kaggle/input')
archives=list(mount.rglob('bundle_attempt2.zip'))
if len(archives)>1:raise RuntimeError('Ambiguous scene bundle')
if archives:
    if hashlib.sha256(archives[0].read_bytes()).hexdigest()!=EXPECTED_ARCHIVE:raise RuntimeError('Archive SHA')
    with zipfile.ZipFile(archives[0]) as archive:
        if set(archive.namelist())-{*expected,'src/'}:raise RuntimeError('Unexpected bundle path')
        for name in expected:
            destination=work/name;destination.parent.mkdir(exist_ok=True,parents=True);destination.write_bytes(archive.read(name))
else:
    for name in expected:
        candidates=[p for p in mount.rglob(Path(name).name) if p.as_posix().endswith(name)]
        if len(candidates)!=1:raise RuntimeError('Missing or ambiguous input '+name)
        destination=work/name;destination.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(candidates[0],destination)
for name,value in expected.items():
    if hashlib.sha256((work/name).read_bytes()).hexdigest()!=value:raise RuntimeError('Input SHA '+name)
out=Path('/kaggle/working/results');out.mkdir()
with (out/'training.log').open('w') as log:
    result=subprocess.run([sys.executable,'-u',str(work/'worker.py'),'--data',str(work/'scene_sequences.jsonl'),'--config',str(work/'config.json'),'--out',str(out/'models')],cwd=work,stdout=log,stderr=subprocess.STDOUT)
if result.returncode:
    print((out/'training.log').read_text()[-6000:]);raise RuntimeError('Scene point worker failed')
print((out/'models/summary.json').read_text())
'''
    source=source.replace('EXPECTED_FILES',repr(hashes)).replace('EXPECTED_ARCHIVE',repr(preparation['bundle_zip_sha256']));ast.parse(source)
    kernel=stage/'kernel';kernel.mkdir(exist_ok=False)
    write_new(kernel/'run.ipynb',dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=[source])],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=4))
    # Kaggle shares title uniqueness with datasets: use a distinct notebook title.
    write_new(kernel/'kernel-metadata.json',dict(id='laqun0211/dacn-e4-scene-train-v064',title='DACN E4 scene train v064',code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=['laqun0211/dacn-e4-scene-point-v064']))
    write_new(output/'preflight.json',dict(unit_test_returncode=tests.returncode,unit_test_log=tests.stderr,isolated_import_forward=result.stdout.strip(),
        real_video_smoke='outputs/system_evidence/v063_source_pts_decoder_integration/verification.json',
        real_video_smoke_sha256=sha(ROOT/'outputs/system_evidence/v063_source_pts_decoder_integration/verification.json'),
        kernel_sha256=sha(kernel/'run.ipynb'),bundle_sha256=sha(stage/'upload/bundle_attempt2.zip'),training=False,local_gpu_used=False))
    return stage,output,kernel


def submit(stage,output,kernel):
    from scripts.kaggle_manager import _run_kaggle
    status=_run_kaggle(['datasets','status','laqun0211/dacn-e4-scene-point-v064'],check=False)
    if status.returncode:raise RuntimeError('Dataset is not ready: '+status.stdout+status.stderr)
    if 'READY' not in status.stdout.upper():raise RuntimeError('Dataset processing; defer submit without retrying upload')
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    api=kaggle.api;api.authenticate();quota=json.loads(api.quota_view().to_json())
    if quota['gpuQuota'].get('isPayToScaleEnabled',False):raise RuntimeError('Free-only policy')
    meta=json.loads((kernel/'kernel-metadata.json').read_text())
    request=ApiSaveKernelRequest();request.slug=meta['id'];request.new_title=meta['title'];request.text=(kernel/'run.ipynb').read_text()
    request.language='python';request.kernel_type='notebook';request.is_private=True;request.enable_gpu=False;request.enable_tpu=False;request.enable_internet=True
    request.dataset_data_sources=meta['dataset_sources'];request.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL;request.session_timeout_seconds=1800
    write_new(output/'submission_intent.json',dict(kernel=meta['id'],machine='CPU',quota_snapshot=quota,notebook_sha256=sha(kernel/'run.ipynb'),execution='SAVE_AND_RUN_ALL'))
    with api.build_kaggle_client() as client:result=client.kernels.kernels_api_client.save_kernel(request)
    receipt=dict(kernel=meta['id'],version=getattr(result,'version_number',None),error=str(getattr(result,'error',None)),invalid_sources=str(getattr(result,'invalid_dataset_sources',None)),enable_gpu=False,enable_tpu=False)
    write_new(output/'submission_receipt.json',receipt)
    if result is None or result.error:raise RuntimeError('Submission rejected; inspect saved receipt')
    log(ROOT,'Đã submit đúng1 notebook v064 scene-point lênKaggleCPU PRIVATE, SAVE_AND_RUN_ALL, 3modes×3seeds/max40epoch/stop21pat10. Khôngtrainlocal, khôngtiê uGPU. Receipt '+str(receipt))
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    stage,output,kernel=prepare()
    if '--submit' in sys.argv:submit(stage,output,kernel)
    else:print('PREPARED_PREFLIGHT',kernel)
