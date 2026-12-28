"""Metadata/code staging for Kaggle-only native author-region evidence."""
from __future__ import annotations
import argparse
import ast
import csv
import datetime
import json
import os
from pathlib import Path
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha,log
from src.storage_paths import output_path
OUT=output_path(ROOT,'data_audit','v108_native_author_region_review')
STAGE=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/native_region_v108'
DATASET='laqun0211/dacn-e4-native-region-review-code-v108'


def prepare():
    if STAGE.exists():raise FileExistsError('Preserve existing capsule')
    base=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/point_detection_v107/bundle';bundle=STAGE/'bundle';shutil.copytree(base,bundle)
    for name in ['scripts/maintenance/kaggle_native_region_review.py','tests/test_native_region_review.py']:shutil.copyfile(ROOT/name,bundle/name)
    csvpath=ROOT/'data_raw/accident/public_selected/metadata-real.csv'
    with csvpath.open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
    previous=json.loads((bundle/'point_audit_manifest.json').read_text());items=[]
    for vid in ['KZ8uvPQdYdk_00','LsXzcdBISgw_00']:
        item=next(i for i in previous['records'] if i['video_id']==vid);matches=[i for i in rows if Path(i['path']).stem==vid]
        if len(matches)!=1 or int(matches[0]['accident_frame'])!=item['point_frame']:raise ValueError('Publicauthor point identity differs')
        author=matches[0];items.append({**item,'author_bbox_norm':[float(author[k]) for k in ['x1','y1','x2','y2']],'author_metadata_row':author})
    manifest=dict(records=items,source_metadata_csv_sha256=sha(csvpath),source_metadata_csv_path=str(csvpath.relative_to(ROOT)),source_interpretation='Normalized raw-image authorpoint ROI; actualstream dimensions/aspect must match. No label or eventpoint change.')
    write_new(bundle/'native_region_manifest.json',manifest);write_new(OUT/'native_region_manifest.json',manifest)
    for p in bundle.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    expected={p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file()};write_new(OUT/'code_capsule.json',dict(files=expected,status='AST_METADATA_HASH_CHECKED_NOT_EXECUTED',new_local_heavy_computation=False))
    upload=STAGE/'upload';shutil.copytree(bundle,upload);write_new(upload/'dataset-metadata.json',dict(id=DATASET,title='DACN E4 native region review code v108',licenses=[dict(name='other')],isPrivate=True))
    boot='''import os,sys,json,hashlib,shutil,subprocess
from pathlib import Path
payload=Path('/kaggle/input/datasets/laqun0211/dacn-e4-native-region-review-code-v108')
if not payload.is_dir():payload=Path('/kaggle/input/dacn-e4-native-region-review-code-v108')
work=Path('/tmp/native_region_review_v108');work.mkdir()
for name,digest in expected.items():
 p=payload/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
 target=work/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
source=Path('/kaggle/input/notebooks/laqun0211/dacn-e4-output-republish-v087')
if not source.is_dir():source=Path('/kaggle/input/dacn-e4-output-republish-v087')
assert json.loads((source/'transport_verification.json').read_text())['status']=='ORIGINAL_OUTPUT_BYTES_REPUBLISHED_AND_HASH_VERIFIED'
out=Path('/kaggle/working/results');out.mkdir();(out/'input_hashes.json').write_text(json.dumps(expected,indent=2))
env={**os.environ,'PYTHONPATH':str(work),'CUDA_VISIBLE_DEVICES':'-1','OMP_NUM_THREADS':'2'}
command=[sys.executable,'-u',str(work/'scripts/maintenance/kaggle_native_region_review.py'),'--input','/kaggle/input','--source',str(source/'results/full'),'--manifest',str(work/'native_region_manifest.json'),'--protected',str(work/'protected_sources.json'),'--out',str(out/'audit')]
with (out/'audit.log').open('x') as log:
 process=subprocess.Popen(command,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 if process.wait():raise RuntimeError('Native region evidence blocked; preserve logs, no labels or local fallback')
'''
    code='expected='+repr(expected)+'\n'+boot;tree=ast.parse(code);assert ast.literal_eval(tree.body[0].value)==expected
    kernel=STAGE/'kernel';kernel.mkdir();write_new(kernel/'run.ipynb',dict(cells=[dict(cell_type='code',id='native-region-review-v108',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5))
    log(ROOT,'v108 chuẩn bị nativeauthorROI/timeline choKZ8vàLsX (TRAIN). MetadataCSV pointframe đối chiếuđúng vàSHA khóa; unitkiểmmapraw→960letterbox, nativeframeexact vàkhôngthêmEOF. Decode/render chỉKaggleCPU, fullnative.02cadence phảiđủframevàpixelintersection.125 phảiidenticalv087. Đâyreviewdiagnostic, khôngđổisamplerdeployment/GT hoặc tạo nhãn khác.')


def submit():
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    if (OUT/'submission_intent.json').exists():raise FileExistsError('Inspect remote before retry')
    kaggle.api.authenticate();quota=json.loads(kaggle.api.quota_view().to_json())
    if quota['gpuQuota'].get('isPayToScaleEnabled',False):raise RuntimeError('Free only')
    r=ApiSaveKernelRequest();r.slug='laqun0211/dacn-e4-native-region-review-v108';r.new_title='DACN E4 native region review v108';r.text=(STAGE/'kernel/run.ipynb').read_text();r.language='python';r.kernel_type='notebook';r.is_private=True;r.enable_gpu=False;r.enable_tpu=False;r.enable_internet=True;r.dataset_data_sources=[DATASET,'picekl/accident'];r.kernel_data_sources=['laqun0211/dacn-e4-output-republish-v087'];r.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL;r.session_timeout_seconds=1800
    write_new(OUT/'submission_intent.json',dict(kernel=r.slug,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),quota=quota,notebook_sha256=sha(STAGE/'kernel/run.ipynb'),platform='Kaggle CPU',training=False,protected_reads=0,new_local_heavy_computation=False))
    with kaggle.api.build_kaggle_client() as client:response=client.kernels.kernels_api_client.save_kernel(r)
    receipt=dict(requested=r.slug,actual_ref=response.ref,url=response.url,version=response.version_number,error=response.error,invalid_datasets=list(response.invalid_dataset_sources or []),invalid_kernels=list(response.invalid_kernel_sources or []));write_new(OUT/'submission_receipt.json',receipt);print(json.dumps(receipt),flush=True)
    if receipt['error'] or receipt['invalid_datasets'] or receipt['invalid_kernels']:raise RuntimeError('Rejected/uncertain, inspect receipt')
    log(ROOT,'Đã submit v108 nativeROIreview lên freeKaggleCPU: '+response.url+'. Chỉ2TRAINsource,0CNNfit/0testreads/0labelmới; chờpixel/nativebinding vàảnhthực trướcđềxuấtđườngmôhìnhtiếp.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit']);a=p.parse_args();prepare() if a.action=='prepare' else submit()
