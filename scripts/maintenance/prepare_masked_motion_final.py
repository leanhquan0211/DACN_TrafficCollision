"""Verify completed CPU producers by metadata/bytes and submit their final Kaggle study."""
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
OUT=output_path(ROOT,'shared_evaluation','v101_masked_motion_background_calibration')
STAGE=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/masked_motion_v101'
DATASET='laqun0211/dacn-e4-masked-motion-final-code-v101'


def prepare():
    import kaggle
    kaggle.api.authenticate();sources=[];producer_records=[];base=output_path(ROOT,'baseline','v101_masked_motion_background_calibration',baseline='B3');config_sha=sha(STAGE/'bundle/masked_training_config.json');condition_ids=['a_bg0','a_bg1','ad_bg0','ad_bg1','time_only']
    for condition in condition_ids:
        r=json.loads((OUT/(condition+'_submission_receipt.json')).read_text(encoding='utf-8'));ref=r['actual_ref'].removeprefix('/code/')+'/'+str(r['version'])
        if json.loads(kaggle.api.kernels_status(ref).to_json()).get('status','QUEUED')!='COMPLETE':raise RuntimeError('All5 producers must COMPLETE before canonical collection')
    for condition in condition_ids:
        receipt=json.loads((OUT/(condition+'_submission_receipt.json')).read_text(encoding='utf-8'));ref=receipt['actual_ref'].removeprefix('/code/');version=receipt['version']
        status=json.loads(kaggle.api.kernels_status(ref+'/'+str(version)).to_json()).get('status','QUEUED')
        if status!='COMPLETE':raise RuntimeError('Producer not COMPLETE '+condition+':'+status)
        download=STAGE/('download_'+condition)
        if not (download/'results/training_complete.json').exists():
            download.mkdir(exist_ok=True);kaggle.api.kernels_output(ref+'/'+str(version),path=str(download),file_pattern=r'^(?!.*recovery/).*',force=False,quiet=True,page_size=200)
        summary_path=download/'results/training_complete.json';summary=json.loads(summary_path.read_text())
        if summary['condition']!=condition or summary['status']!='MASKED_CONDITION_3_SEEDS_COMPLETE' or summary['protected_feature_reads']!=0 or summary['config_sha256']!=config_sha:raise ValueError('Wrong producer identity/config')
        if len(summary['runs'])!=3 or {r['seed'] for r in summary['runs']}!={42,123,2026} or any(r['epochs']<21 for r in summary['runs']):raise ValueError('Incomplete actual epochs/seeds')
        for relative,digest in summary['checkpoint_archives_sha256'].items():
            if sha(download/'results'/relative)!=digest:raise ValueError('Checkpoint bytes differ')
        target=OUT/'training_outputs'/condition
        if target.exists():raise FileExistsError('Do not overwrite collected producer outputs')
        shutil.copytree(download,target)
        weights=base/'weights'/condition;weights.mkdir(parents=True)
        for relative,digest in summary['checkpoint_archives_sha256'].items():shutil.copyfile(download/'results'/relative,weights/Path(relative).name)
        sources.append(dict(condition=condition,kernel=ref,version=version,summary_sha256=sha(summary_path)))
        producer_records.append(dict(condition=condition,summary=summary,canonical_output=str(target.relative_to(ROOT)),archive_sha256=summary['checkpoint_archives_sha256']))
    write_new(OUT/'verified_completed_training.json',dict(sources=sources,conditions=producer_records,training_platform='Kaggle CPU',completed_fits=15,actual_epochs=sum(r['epochs'] for p in producer_records for r in p['summary']['runs']),local_heavy_computation=False,recovery='Full optimizer/RNG/best-stopper states remain in each original Kaggle producer results/cpu*/recovery; default client collection excludes bulky intermediate states, no historical model modified.'))
    bundle=STAGE/'final_bundle';shutil.copytree(STAGE/'bundle',bundle)
    for name in ['src/masked_motion_inference.py','src/cloud_locked_finalization.py','scripts/maintenance/kaggle_masked_motion_final.py','tests/test_masked_motion_inference.py']:shutil.copyfile(ROOT/name,bundle/name)
    write_new(bundle/'training_sources.json',dict(sources=sources));shutil.copyfile(OUT/'ensemble_policy_before_fitting.json',bundle/'ensemble_policy_before_fitting.json')
    for p in bundle.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    expected={p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file()}
    write_new(OUT/'final_code_capsule.json',dict(files=expected,source_specs=sources,static_checks='AST/source/hash only, no local model inference',units_required_before_bulk='New inference tests + masked generic/causalwindow/FSM; isolatedimport;4 actual TRAIN cache inference with all15heads;134VAL batch32vs1prob<=1e-5;VALlock before333references'))
    upload=STAGE/'final_upload';shutil.copytree(bundle,upload);write_new(upload/'dataset-metadata.json',dict(id=DATASET,title='DACN E4 masked motion final code v101',licenses=[dict(name='other')],isPrivate=True))
    boot='''import os,sys,json,hashlib,shutil,subprocess
from pathlib import Path
payload=Path('/kaggle/input/datasets/laqun0211/dacn-e4-masked-motion-final-code-v101')
if not payload.is_dir():payload=Path('/kaggle/input/dacn-e4-masked-motion-final-code-v101')
work=Path('/tmp/masked_motion_final_v101');work.mkdir()
for name,digest in expected.items():
 p=payload/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
 dest=work/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
source=Path('/kaggle/input/notebooks/laqun0211/dacn-e4-output-republish-v087')
if not source.is_dir():source=Path('/kaggle/input/dacn-e4-output-republish-v087')
transport=json.loads((source/'transport_verification.json').read_text());assert transport['status']=='ORIGINAL_OUTPUT_BYTES_REPUBLISHED_AND_HASH_VERIFIED'
out=Path('/kaggle/working/results');out.mkdir();(out/'input_hashes.json').write_text(json.dumps(expected,indent=2))
env={**os.environ,'PYTHONPATH':str(work),'OMP_NUM_THREADS':'2','CUBLAS_WORKSPACE_CONFIG':':4096:8','CUDA_VISIBLE_DEVICES':'-1'}
command=[sys.executable,'-u',str(work/'scripts/maintenance/kaggle_masked_motion_final.py'),'--input','/kaggle/input','--source',str(source/'results/full'),'--config',str(work/'masked_training_config.json'),'--training-sources',str(work/'training_sources.json'),'--development',str(work/'development_manifest.json'),'--protected',str(work/'protected_sources.json'),'--background',str(work/'background_observations.json'),'--final-manifest',str(work/'final_manifest.json'),'--legacy',str(work/'legacy_metrics.json'),'--out',str(out/'study')]
with (out/'final_study.log').open('x') as log:
 process=subprocess.Popen(command,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 if process.wait():raise RuntimeError('Final study blocked; preserve outputs, do not change metric/test threshold or run locally')
'''
    code='expected='+repr(expected)+'\n'+boot;tree=ast.parse(code);assert ast.literal_eval(tree.body[0].value)==expected
    kernel=STAGE/'final_kernel';kernel.mkdir();write_new(kernel/'run.ipynb',dict(cells=[dict(cell_type='code',id='masked-final-v101',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5))
    write_new(kernel/'kernel-metadata.json',dict(id='laqun0211/dacn-e4-masked-motion-final-v101',title='DACN E4 masked motion final v101',dataset_sources=[DATASET],kernel_sources=['laqun0211/dacn-e4-output-republish-v087']+[s['kernel'] for s in sources]))
    log(ROOT,'v101 cả15fits đã COMPLETE và verify summary/archiveSHA/epoch thực; dữ liệu/recipe/seed đủ. Chuẩn bị Kaggle CPU merged final: newinference units/import/4TRAINcache/batchparity, chỉ VAL chọnP/S rồiLOCK trước333referencecache. Không fit thêm trongmerger, không đọc tensor hoặc chấm local.')


def submit():
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    if (OUT/'final_submission_intent.json').exists():raise FileExistsError('Inspect remote before any retry')
    kaggle.api.authenticate();quota=json.loads(kaggle.api.quota_view().to_json())
    if quota['gpuQuota'].get('isPayToScaleEnabled',False):raise RuntimeError('Free only')
    kernel=STAGE/'final_kernel';meta=json.loads((kernel/'kernel-metadata.json').read_text());r=ApiSaveKernelRequest();r.slug=meta['id'];r.new_title=meta['title'];r.text=(kernel/'run.ipynb').read_text();r.language='python';r.kernel_type='notebook';r.is_private=True;r.enable_gpu=False;r.enable_tpu=False;r.enable_internet=True;r.dataset_data_sources=meta['dataset_sources'];r.kernel_data_sources=meta['kernel_sources'];r.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL;r.session_timeout_seconds=14400
    write_new(OUT/'final_submission_intent.json',dict(kernel=meta['id'],at=datetime.datetime.now(datetime.timezone.utc).isoformat(),quota=quota,notebook_sha256=sha(kernel/'run.ipynb'),platform='Kaggle CPU',new_fits=0,local_heavy_computation=False))
    with kaggle.api.build_kaggle_client() as client:response=client.kernels.kernels_api_client.save_kernel(r)
    receipt=dict(requested=meta['id'],actual_ref=response.ref,url=response.url,version=response.version_number,error=response.error,invalid_datasets=list(response.invalid_dataset_sources or []),invalid_kernels=list(response.invalid_kernel_sources or []));write_new(OUT/'final_submission_receipt.json',receipt);print(json.dumps(receipt),flush=True)
    if receipt['error'] or receipt['invalid_datasets'] or receipt['invalid_kernels']:raise RuntimeError('Rejected/uncertain, inspect before retry')
    log(ROOT,'Đã submit merged v101 validation-lock/final lên freeKaggleCPU: '+response.url+'. Tất cả15fits nguồn COMPLETE, khôngnewtrain trongmerger; chờ kếtquả thực, chưa đạtgoal theo suy đoán.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','submit']);a=p.parse_args();prepare() if a.action=='prepare' else submit()
