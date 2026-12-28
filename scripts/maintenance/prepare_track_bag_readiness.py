"""Small opaque byte transfer/AST staging for a Kaggle-only TRAIN-track audit."""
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
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha,log
from src.storage_paths import output_path,processed_release_path
OUT=output_path(ROOT,'data_audit','v106_track_bag_readiness')
STAGE=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/track_bag_readiness_v106/revision3'
DATASET='laqun0211/dacn-e4-track-bag-audit-code-v106'


def prepare():
    if STAGE.exists():raise FileExistsError('Preserve existing capsule')
    bundle=STAGE/'bundle';bundle.mkdir(parents=True)
    for name in ['src/__init__.py','src/training_platform_guard.py','src/causal_track_bags.py','scripts/__init__.py','scripts/maintenance/__init__.py','scripts/maintenance/kaggle_track_bag_readiness.py','tests/__init__.py','tests/test_causal_track_bags.py']:
        target=bundle/name;target.parent.mkdir(parents=True,exist_ok=True)
        if (ROOT/name).is_file():shutil.copyfile(ROOT/name,target)
        elif name.endswith('/__init__.py'):target.write_bytes(b'')
        else:raise FileNotFoundError(ROOT/name)
    development=json.loads((processed_release_path(ROOT,'v009_source_matched_sparse_background')/'development_manifest.json').read_text(encoding='utf-8'))['records'];ids=['Hjax6nMPd6Q_00','KZ8uvPQdYdk_00','LsXzcdBISgw_00','20220518_acci-bg56'];items=[];total=0
    for vid in ids:
        item=next(i for i in development if i['video_id']==vid);path=ROOT/item['cache_path'];digest=sha(path)
        if digest!=item['cache_sha256']:raise ValueError('Historical raw cache SHA differs; never repair provenance')
        raw=path.read_bytes();total+=len(raw);opaque=vid+'.b64';(bundle/opaque).write_bytes(base64.b64encode(raw))
        metadata=path.parent/'extraction_summary.json'
        if metadata.is_file():
            old=json.loads(metadata.read_text(encoding='utf-8'));provenance=dict(source_artifact=str(metadata.relative_to(ROOT)),platform='Historical LOCAL '+old['gpu'],weights_sha256=old['weights_sha256'],torch=old['torch'],ultralytics=old['ultralytics'])
        else:
            candidates=[ancestor/'config_provenance.json' for ancestor in list(path.parents)[:4] if (ancestor/'config_provenance.json').is_file()]
            if len(candidates)!=1:raise ValueError('Ambiguous/missing historical producer config '+str(path))
            metadata=candidates[0];old=json.loads(metadata.read_text());provenance=dict(source_artifact=str(metadata.relative_to(ROOT)),source_artifact_sha256=sha(metadata),platform='Historical Kaggle GPU, mounted source recorded in its OWN config',**old)
        if provenance['weights_sha256']!='f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36':raise ValueError('Track source not frozen genericCOCO detector')
        items.append({**item,'opaque_file':opaque,'legacy_cache_sha256':digest,'legacy_source_provenance':provenance})
    if total>300_000_000 or sum(i['declared_frames'] for i in items)>35000:raise ValueError('Pilot input cap exceeded')
    manifest=dict(records=items,original_cache_bytes=total,transfer='Opaque base64 bytes only to avoid dataset gzip auto-expansion; no local decode, feature extraction, inference or training.',heavy_platform='Kaggle CPU')
    write_new(bundle/'pilot_manifest.json',manifest);write_new(OUT/'pilot_input_manifest_revision3.json',manifest)
    for p in bundle.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    expected={p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file()};write_new(OUT/'code_capsule_revision3.json',dict(files=expected,status='AST_BYTE_HASH_CHECKED_NOT_CLOUD_EXECUTED',original_cache_bytes=total,new_local_model_operations=0))
    upload=STAGE/'upload';shutil.copytree(bundle,upload);write_new(upload/'dataset-metadata.json',dict(id=DATASET,title='DACN E4 track bag audit code v106',licenses=[dict(name='other')],isPrivate=True))
    boot='''import os,sys,json,hashlib,shutil,subprocess
from pathlib import Path
payload=Path('/kaggle/input/datasets/laqun0211/dacn-e4-track-bag-audit-code-v106')
if not payload.is_dir():payload=Path('/kaggle/input/dacn-e4-track-bag-audit-code-v106')
work=Path('/tmp/track_bag_audit_v106');work.mkdir()
for name,digest in expected.items():
 p=payload/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
 target=work/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
mirror=Path('/kaggle/input/notebooks/laqun0211/dacn-e4-output-republish-v087')
if not mirror.is_dir():mirror=Path('/kaggle/input/dacn-e4-output-republish-v087')
assert json.loads((mirror/'transport_verification.json').read_text())['status']=='ORIGINAL_OUTPUT_BYTES_REPUBLISHED_AND_HASH_VERIFIED'
out=Path('/kaggle/working/results');out.mkdir();(out/'input_hashes.json').write_text(json.dumps(expected,indent=2))
env={**os.environ,'PYTHONPATH':str(work),'CUDA_VISIBLE_DEVICES':'-1','OMP_NUM_THREADS':'2'}
command=[sys.executable,'-u',str(work/'scripts/maintenance/kaggle_track_bag_readiness.py'),'--manifest',str(work/'pilot_manifest.json'),'--payload',str(work),'--source',str(mirror/'results/full'),'--out',str(out/'audit')]
with (out/'audit.log').open('x') as log:
 process=subprocess.Popen(command,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 if process.wait():raise RuntimeError('Track readiness blocked; preserve evidence, no automatic fitting')
'''
    code='expected='+repr(expected)+'\n'+boot;tree=ast.parse(code);assert ast.literal_eval(tree.body[0].value)==expected
    kernel=STAGE/'kernel';kernel.mkdir();write_new(kernel/'run.ipynb',dict(cells=[dict(cell_type='code',id='track-readiness-v106',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5))
    log(ROOT,'v106 revision3 đã chuẩn bị4cacheTRAIN, tổng '+str(total)+' byte. Laptop chỉcopy/hash/base64 byte, khôngdecompress/tínhfeature. Nguồn đúng: Hjax/KZ8 từkaggle_raw_0, bg56 từkaggle_neg_raw_0 (3Kaggle lịch sử), LsX từv040LOCAL; từngconfig riêng vàCOCOweightsf59 đãđối chiếu. Revision2 fallback trướcđó trỏnhầmconfignegative cho2positive; sửaTRƯỚCbấtkỳKaggleexecution/fit, giữcapsule/manifestcũ vàdatasetversion1làsuperseded prep. Clock/sampling từv087 phảiquaSHA/source checks, khôngtestreads.')


def submit():
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    if (OUT/'submission_intent.json').exists():raise FileExistsError('Inspect remote before retry')
    kaggle.api.authenticate();quota=json.loads(kaggle.api.quota_view().to_json())
    if quota['gpuQuota'].get('isPayToScaleEnabled',False):raise RuntimeError('Free only')
    r=ApiSaveKernelRequest();r.slug='laqun0211/dacn-e4-track-bag-readiness-v106';r.new_title='DACN E4 track bag readiness v106';r.text=(STAGE/'kernel/run.ipynb').read_text();r.language='python';r.kernel_type='notebook';r.is_private=True;r.enable_gpu=False;r.enable_tpu=False;r.enable_internet=True;r.dataset_data_sources=[DATASET];r.kernel_data_sources=['laqun0211/dacn-e4-output-republish-v087'];r.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL;r.session_timeout_seconds=1800
    write_new(OUT/'submission_intent.json',dict(kernel=r.slug,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),quota=quota,notebook_sha256=sha(STAGE/'kernel/run.ipynb'),training=False,protected_reads=0,platform='Kaggle CPU',new_local_heavy_compute=False))
    with kaggle.api.build_kaggle_client() as client:response=client.kernels.kernels_api_client.save_kernel(r)
    receipt=dict(requested=r.slug,actual_ref=response.ref,url=response.url,version=response.version_number,error=response.error,invalid_datasets=list(response.invalid_dataset_sources or []),invalid_kernels=list(response.invalid_kernel_sources or []));write_new(OUT/'submission_receipt.json',receipt);print(json.dumps(receipt),flush=True)
    if receipt['error'] or receipt['invalid_datasets'] or receipt['invalid_kernels']:raise RuntimeError('Rejected/uncertain, inspect receipt')
    log(ROOT,'Đã submit v106 TRAIN-only track bag readiness lên free Kaggle CPU: '+response.url+'. Unit/import/realcache audit trước quyếtđịnhmodel;0fit/0labelmới/0Finalreads. Đâycoverageproposal, khôngphảiđiểmchấtlượng.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit']);a=p.parse_args();prepare() if a.action=='prepare' else submit()
