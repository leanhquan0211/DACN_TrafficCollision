"""Lightweight Windows byte/AST staging and free Kaggle submission for v101."""
from __future__ import annotations
import argparse
import ast
import datetime
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.e4_artifacts import reserve,write_new,sha,log
from src.storage_paths import output_path,processed_release_path
BASE=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/masked_motion_v101'
OUT=output_path(ROOT,'shared_evaluation','v101_masked_motion_background_calibration')
PREF=output_path(ROOT,'system_evidence','v103_masked_motion_preflight')
DATASET='laqun0211/dacn-e4-masked-motion-code-v101'
MIRROR='laqun0211/dacn-e4-output-republish-v087'


def prepare():
    if BASE.exists():raise FileExistsError('Preserve prior capsule; use explicit revision')
    bundle=BASE/'bundle';source=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/local_salience_v098/study_revision2/bundle'
    shutil.copytree(source,bundle)
    names=['src/masked_generic_event.py','src/research_state_codec.py','scripts/maintenance/train_masked_motion_heads.py','scripts/maintenance/kaggle_masked_motion_preflight.py','tests/test_masked_generic_event.py']
    for name in names:shutil.copyfile(ROOT/name,bundle/name)
    release=processed_release_path(ROOT,'v009_source_matched_sparse_background')
    for name in ['development_manifest.json','background_observations.json']:shutil.copyfile(release/name,bundle/name)
    plan=json.loads((OUT/'research_plan.json').read_text(encoding='utf-8'))
    config=dict(schema='masked_generic_study_v1',conditions=plan['conditions'],seeds=plan['seeds'],epochs=60,early_stopping_start=21,patience=10,hidden=64,lr=.001,weight_decay=.0001,dropout=.1,batch_size=32,normal_draws_per_batch=4,gradient_clip_norm=5.,history_context_frames=18,require_confirm_elapsed=True,canonical_head_inference_batch=1,training_platform='Kaggle CPU',feature_backend='Immutable Kaggle T4 generic prefix only; stored B0 and clock unused',source_manifest_sha256=sha(release/'development_manifest.json'),background_sha256=sha(release/'background_observations.json'),research_plan_sha256=sha(OUT/'research_plan.json'))
    (bundle/'masked_training_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    for p in bundle.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    hashes={p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file()}
    write_new(OUT/'implementation_capsule.json',dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=hashes,config=config,static_checks='Python AST and exact metadata/hash bindings only; no Torch import/forward/fit locally',research_status='IMPLEMENTED_NOT_CLOUD_TESTED_NOT_FITTED'))
    upload=BASE/'upload';shutil.copytree(bundle,upload)
    write_new(upload/'dataset-metadata.json',dict(title='DACN E4 masked motion code v101',id=DATASET,licenses=[dict(name='other')],isPrivate=True))
    reserve(ROOT,'system_evidence','v103_masked_motion_preflight',source='v101 fixed-capacity generic A/AD and sparse background, unit/import/4 actual TRAIN cache gates; free Kaggle CPU only')
    build_notebook('preflight',hashes)
    log(ROOT,'v101 code và prospective config đã dựng; AST/hash kiểm tại laptop, chưa chạy tensor/fit. Chuẩn bị v103 unit/import/4 TRAIN cache trên Kaggle CPU, gồm điểm nền đã review và normal. Mọi train chỉ được mở sau bằng chứng preflight COMPLETE/PASS; 15 fits, fixed-capacity controls, checkpoint bảo toàn optimizer/RNG/best stopper.')
    return hashes


def build_notebook(condition,hashes,preflight_ref=None,preflight_sha=None):
    preflight=condition=='preflight';kernel=BASE/('kernel_'+condition)
    if kernel.exists() and any(kernel.iterdir()):raise FileExistsError('Preserve existing executed or prepared notebook')
    kernel.mkdir(parents=True,exist_ok=True)
    boot='''import os,sys,json,hashlib,shutil,subprocess
from pathlib import Path
payload=Path('/kaggle/input/datasets/laqun0211/dacn-e4-masked-motion-code-v101')
if not payload.is_dir():payload=Path('/kaggle/input/dacn-e4-masked-motion-code-v101')
work=Path('/tmp/masked_motion_v101');work.mkdir()
for name,digest in expected.items():
 p=payload/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
 t=work/name;t.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,t)
mirror=Path('/kaggle/input/notebooks/laqun0211/dacn-e4-output-republish-v087')
if not mirror.is_dir():mirror=Path('/kaggle/input/dacn-e4-output-republish-v087')
transport=json.loads((mirror/'transport_verification.json').read_text());assert transport['status']=='ORIGINAL_OUTPUT_BYTES_REPUBLISHED_AND_HASH_VERIFIED'
source=mirror/'results/full';out=Path('/kaggle/working/results');out.mkdir()
(out/'input_hashes.json').write_text(json.dumps(expected,indent=2));(out/'transport_verification.json').write_text(json.dumps(transport,indent=2))
env={**os.environ,'PYTHONPATH':str(work),'OMP_NUM_THREADS':'2','CUBLAS_WORKSPACE_CONFIG':':4096:8','CUDA_VISIBLE_DEVICES':'-1'}
common=['--features',str(source/'development/features'),'--manifest',str(work/'development_manifest.json'),'--index',str(source/'development/feature_index.json'),'--input-hashes',str(source.parent/'input_hashes.json'),'--background',str(work/'background_observations.json')]
def execute(command,destination):
 with destination.open('x') as log:
  process=subprocess.Popen(command,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
  if process.wait():raise RuntimeError('Kaggle worker failed; preserve checkpoints, never local fallback')
'''
    if preflight:
        boot+="execute([sys.executable,'-u',str(work/'scripts/maintenance/kaggle_masked_motion_preflight.py'),*common,'--out',str(out/'preflight')],out/'preflight.log')\n"
    else:
        boot+=f"gate=Path('/kaggle/input/notebooks/{preflight_ref}')/'results/preflight/preflight_complete.json'\nif not gate.is_file():gate=Path('/kaggle/input/{preflight_ref.split('/')[-1]}')/'results/preflight/preflight_complete.json'\nassert hashlib.sha256(gate.read_bytes()).hexdigest()=={preflight_sha!r}\nassert json.loads(gate.read_text())['status']=='MASKED_MOTION_UNITS_IMPORT_REAL_TRAIN_CACHE_PASS'\n"
        boot+='''# Repeat same units/import/real TRAIN-cache smoke on this exact worker before fitting.
execute([sys.executable,'-u',str(work/'scripts/maintenance/kaggle_masked_motion_preflight.py'),*common,'--out',str(out/'preflight')],out/'preflight.log')
ram=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')
for limit in [Path('/sys/fs/cgroup/memory.max'),Path('/sys/fs/cgroup/memory/memory.limit_in_bytes')]:
 if limit.exists() and limit.read_text().strip().isdigit() and 0<int(limit.read_text())<2**60:ram=min(ram,int(limit.read_text()))
workers=2 if ram>=24*1024**3 else 1
(out/'resource_decision.json').write_text(json.dumps(dict(memory_limit_bytes=ram,workers=workers,threads_per_worker=2)))
import concurrent.futures
def fit(shard):
 execute([sys.executable,'-u',str(work/'scripts/maintenance/train_masked_motion_heads.py'),*common,'--config',str(work/'masked_training_config.json'),'--condition',__CONDITION_VALUE__,'--shard',str(shard),'--shards',str(workers),'--out',str(out/('cpu'+str(shard)))],out/('train_cpu'+str(shard)+'.log'))
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:list(executor.map(fit,range(workers)))
summaries=[json.loads(p.read_text()) for p in out.glob('cpu*/summary.json')]
runs=[r for s in summaries for r in s['runs']]
assert len(runs)==3 and {r['seed'] for r in runs}=={42,123,2026}
assert all(s['protected_feature_reads']==0 and s['status']=='MASKED_GENERIC_3_SEED_TRAINING_COMPLETE' for s in summaries)
summary=dict(status='MASKED_CONDITION_3_SEEDS_COMPLETE',condition=__CONDITION_VALUE__,runs=runs,training_platform='Kaggle CPU',protected_feature_reads=0,config_sha256=expected['masked_training_config.json'],development_manifest_sha256=expected['development_manifest.json'],background_sha256=expected['background_observations.json'],checkpoint_archives_sha256={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('cpu*/*_seed*.jsonl.gz')},runtime=dict(python=sys.version))
(out/'training_complete.json').write_text(json.dumps(summary,indent=2));print('CONDITION_COMPLETE',json.dumps(summary),flush=True)
'''.replace('__CONDITION_VALUE__',repr(condition))
    # Insert exact hash dictionary last, after every template transformation.
    code='expected='+repr(hashes)+'\n'+boot;tree=ast.parse(code)
    assert ast.literal_eval(tree.body[0].value)==hashes
    nb=dict(cells=[dict(cell_type='code',id='masked-motion-v101',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5)
    write_new(kernel/'run.ipynb',nb)
    slug='dacn-e4-masked-motion-preflight-v103' if preflight else 'dacn-e4-masked-'+condition.replace('_','-')+'-v101'
    meta=dict(id='laqun0211/'+slug,title=slug.replace('-',' '),code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=[DATASET],kernel_sources=[MIRROR]+([] if preflight else [preflight_ref]))
    write_new(kernel/'kernel-metadata.json',meta);return kernel


def submit(condition):
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    api=kaggle.api;api.authenticate();quota=json.loads(api.quota_view().to_json())
    if quota['gpuQuota'].get('isPayToScaleEnabled',False):raise RuntimeError('Free only')
    out=PREF if condition=='preflight' else OUT;prefix='' if condition=='preflight' else condition+'_'
    if (out/(prefix+'submission_intent.json')).exists():raise FileExistsError('Inspect remote before any retry')
    kernel=BASE/('kernel_'+condition);meta=json.loads((kernel/'kernel-metadata.json').read_text())
    request=ApiSaveKernelRequest();request.slug=meta['id'];request.new_title=meta['title'];request.text=(kernel/'run.ipynb').read_text();request.language='python';request.kernel_type='notebook';request.is_private=True;request.enable_gpu=False;request.enable_tpu=False;request.enable_internet=True;request.dataset_data_sources=meta['dataset_sources'];request.kernel_data_sources=meta['kernel_sources'];request.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL;request.session_timeout_seconds=1800 if condition=='preflight' else 14400
    write_new(out/(prefix+'submission_intent.json'),dict(kernel=meta['id'],at=datetime.datetime.now(datetime.timezone.utc).isoformat(),quota=quota,platform='Kaggle CPU',local_fits=0,notebook_sha256=sha(kernel/'run.ipynb'),free_only=True))
    with api.build_kaggle_client() as client:r=client.kernels.kernels_api_client.save_kernel(request)
    receipt=dict(requested=meta['id'],actual_ref=r.ref,url=r.url,version=r.version_number,error=r.error,invalid_datasets=list(r.invalid_dataset_sources or []),invalid_kernels=list(r.invalid_kernel_sources or []))
    write_new(out/(prefix+'submission_receipt.json'),receipt);print(json.dumps(receipt),flush=True)
    if r.error or receipt['invalid_datasets'] or receipt['invalid_kernels']:raise RuntimeError('Rejected/unknown: inspect receipt, never automatic retry')
    log(ROOT,'Đã submit '+condition+' lên Kaggle CPU miễn phí: '+r.url+'. Chưa nhận là fit hoàn tất hoặc kết quả Final. Quota GPU không reserved cho các job CPU; không train/decode/inference local.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','submit-preflight','submit-train']);args=p.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='submit-preflight':submit('preflight')
    else:
        receipt=json.loads((PREF/'submission_receipt.json').read_text());ref=receipt['actual_ref'].removeprefix('/code/');gate=PREF/'kaggle_outputs/results/preflight/preflight_complete.json'
        if json.loads(gate.read_text())['status']!='MASKED_MOTION_UNITS_IMPORT_REAL_TRAIN_CACHE_PASS':raise ValueError('PASS required before bulk')
        import kaggle
        kaggle.api.authenticate()
        if json.loads(kaggle.api.kernels_status(ref+'/'+str(receipt['version'])).to_json()).get('status','QUEUED')!='COMPLETE':raise ValueError('Preflight must COMPLETE')
        hashes=json.loads((OUT/'implementation_capsule.json').read_text())['files']
        for c in json.loads((OUT/'research_plan.json').read_text())['conditions']:
            build_notebook(c['id'],hashes,ref,sha(gate));submit(c['id'])
