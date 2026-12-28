"""Small code/metadata transfer for Kaggle-only matched-pixel point diagnostics."""
from __future__ import annotations
import argparse
import ast
import datetime
import json
import os
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha,log
from src.storage_paths import output_path
OUT=output_path(ROOT,'data_audit','v107_track_detection_point_audit')
STAGE=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/point_detection_v107'
DATASET='laqun0211/dacn-e4-point-detection-audit-code-v107'


def prepare():
    if STAGE.exists():raise FileExistsError('Preserve prior capsule')
    base=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/sparse_background_review_v100/bundle';bundle=STAGE/'bundle';shutil.copytree(base,bundle)
    for name in ['scripts/maintenance/kaggle_point_detection_audit.py','tests/test_point_detection_audit.py']:shutil.copyfile(ROOT/name,bundle/name)
    source=output_path(ROOT,'data_audit','v106_track_bag_readiness')/'pilot_input_manifest_revision3.json';m=json.loads(source.read_text(encoding='utf-8'));items=[{k:v for k,v in i.items() if k not in ['opaque_file','legacy_cache_sha256','legacy_source_provenance']} for i in m['records']];write_new(bundle/'point_audit_manifest.json',dict(records=items))
    for p in bundle.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    expected={p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file()};write_new(OUT/'code_capsule.json',dict(files=expected,status='AST_HASH_CHECKED_NOT_EXECUTED',diagnostic_only=True,source_caps=dict(native_frames=sum(i['declared_frames'] for i in items),media_bytes=sum(i['size_bytes'] for i in items)),local_operations='Code/metadata/byte staging only; decode/model/render all Kaggle CPU.'))
    upload=STAGE/'upload';shutil.copytree(bundle,upload);write_new(upload/'dataset-metadata.json',dict(id=DATASET,title='DACN E4 point detection audit code v107',licenses=[dict(name='other')],isPrivate=True))
    boot='''import os,sys,json,hashlib,shutil,subprocess
from pathlib import Path
payload=Path('/kaggle/input/datasets/laqun0211/dacn-e4-point-detection-audit-code-v107')
if not payload.is_dir():payload=Path('/kaggle/input/dacn-e4-point-detection-audit-code-v107')
work=Path('/tmp/point_detection_audit_v107');work.mkdir()
for name,digest in expected.items():
 p=payload/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
 target=work/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
source=Path('/kaggle/input/notebooks/laqun0211/dacn-e4-output-republish-v087')
if not source.is_dir():source=Path('/kaggle/input/dacn-e4-output-republish-v087')
assert json.loads((source/'transport_verification.json').read_text())['status']=='ORIGINAL_OUTPUT_BYTES_REPUBLISHED_AND_HASH_VERIFIED'
out=Path('/kaggle/working/results');out.mkdir();(out/'input_hashes.json').write_text(json.dumps(expected,indent=2))
env={**os.environ,'PYTHONPATH':str(work),'CUDA_VISIBLE_DEVICES':'-1','OMP_NUM_THREADS':'2'}
with (out/'pip.log').open('x') as log:
 installed=subprocess.run([sys.executable,'-m','pip','install','--no-deps','-r',str(work/'requirements.txt')],cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT)
if installed.returncode:raise RuntimeError('Pinned dependencies unavailable, no local fallback')
command=[sys.executable,'-u',str(work/'scripts/maintenance/kaggle_point_detection_audit.py'),'--input','/kaggle/input','--source',str(source/'results/full'),'--manifest',str(work/'point_audit_manifest.json'),'--development',str(work/'development_manifest.json'),'--protected',str(work/'protected_sources.json'),'--out',str(out/'audit')]
with (out/'audit.log').open('x') as log:
 process=subprocess.Popen(command,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 if process.wait():raise RuntimeError('Point detector audit blocked; preserve logs, no fitting/automatic local fallback')
'''
    code='expected='+repr(expected)+'\n'+boot;tree=ast.parse(code);assert ast.literal_eval(tree.body[0].value)==expected
    kernel=STAGE/'kernel';kernel.mkdir();write_new(kernel/'run.ipynb',dict(cells=[dict(cell_type='code',id='point-detector-audit-v107',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5))
    log(ROOT,'Đã chuẩn bị v107 actualMP4/nativepoint evidence:4TRAIN/2249frames, pin đúngE4arequirements và genericCOCOf59; nguồnassetfullcodev079, MP4picekl/TADrangehashverified. Decode/PIL/YOLO640vs960 tấtcảtrênKaggleCPU, outputJSONL/b64JPEG/logonly. LaptopchỉAST/hashcode, chưa chạyCNN/decode hoặc sửaGT.')


def submit():
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    if (OUT/'submission_intent.json').exists():raise FileExistsError('Inspect remote before retry')
    kaggle.api.authenticate();quota=json.loads(kaggle.api.quota_view().to_json())
    if quota['gpuQuota'].get('isPayToScaleEnabled',False):raise RuntimeError('Free only')
    r=ApiSaveKernelRequest();r.slug='laqun0211/dacn-e4-point-detection-audit-v107';r.new_title='DACN E4 point detection audit v107';r.text=(STAGE/'kernel/run.ipynb').read_text();r.language='python';r.kernel_type='notebook';r.is_private=True;r.enable_gpu=False;r.enable_tpu=False;r.enable_internet=True;r.dataset_data_sources=[DATASET,'laqun0211/dacn-e4-multimodal-full-code-v079','picekl/accident'];r.kernel_data_sources=['laqun0211/dacn-e4-output-republish-v087'];r.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL;r.session_timeout_seconds=1800
    write_new(OUT/'submission_intent.json',dict(kernel=r.slug,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),quota=quota,notebook_sha256=sha(STAGE/'kernel/run.ipynb'),platform='Kaggle CPU',training=False,protected_reads=0,new_local_heavy_computation=False))
    with kaggle.api.build_kaggle_client() as client:response=client.kernels.kernels_api_client.save_kernel(r)
    receipt=dict(requested=r.slug,actual_ref=response.ref,url=response.url,version=response.version_number,error=response.error,invalid_datasets=list(response.invalid_dataset_sources or []),invalid_kernels=list(response.invalid_kernel_sources or []));write_new(OUT/'submission_receipt.json',receipt);print(json.dumps(receipt),flush=True)
    if receipt['error'] or receipt['invalid_datasets'] or receipt['invalid_kernels']:raise RuntimeError('Rejected/uncertain, inspect receipt')
    log(ROOT,'Đã submit v107 pointdetector/visual audit lên free KaggleCPU: '+response.url+'. Khôngtrain, khôngtestreads; unit/import+firstMP4source/pixel/YOLOsmoke trước3clipcòn lại. Chờevidence thựcđểreview, khôngnhậnboxcounts làquality.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit']);a=p.parse_args();prepare() if a.action=='prepare' else submit()
