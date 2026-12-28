"""Windows metadata/byte staging only; all linear study computation runs on Kaggle."""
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
from src.e4_artifacts import reserve,write_new,sha,log
from src.storage_paths import output_path
OUT=output_path(ROOT,'shared_evaluation','v104_regularized_scene_linear_probe')
PREF=output_path(ROOT,'system_evidence','v105_regularized_linear_preflight')
STAGE=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/regularized_linear_v104'
DATASET='laqun0211/dacn-e4-regularized-linear-code-v104'
MIRROR='laqun0211/dacn-e4-output-republish-v087'
SCALER='laqun0211/dacn-e4-masked-ad-bg0-v101'


def prepare():
    if STAGE.exists():raise FileExistsError('Preserve prior capsule; use an explicit revision if correction needed')
    base=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/masked_motion_v101/final_bundle';bundle=STAGE/'bundle';shutil.copytree(base,bundle,ignore=shutil.ignore_patterns('training_sources.json','ensemble_policy_before_fitting.json'))
    for name in ['src/regularized_scene_linear.py','scripts/maintenance/train_regularized_scene_linear.py','scripts/maintenance/kaggle_regularized_linear_study.py','scripts/maintenance/kaggle_masked_motion_final.py','tests/test_regularized_scene_linear.py']:shutil.copyfile(ROOT/name,bundle/name)
    plan=json.loads((OUT/'research_plan.json').read_text(encoding='utf-8'));sources=json.loads((ROOT/'outputs/shared_evaluations/v101_masked_motion_background_calibration/verified_completed_training.json').read_text(encoding='utf-8'))['sources'];scaler=next(s for s in sources if s['condition']=='ad_bg0')
    config=dict(schema='regularized_generic_linear_study_v1',conditions=plan['conditions'],seeds=plan['seeds'],epochs=60,early_stopping_start=21,patience=10,optimizer=dict(name='LBFGS',lr=1.,max_iter=1,max_eval=10,history_size=10,line_search_fn='strong_wolfe'),thresholds=[.01,.03]+[round(i*.05,2) for i in range(1,20)]+[.97],canonical_backend='Kaggle CPU FP32 Torch2.11.0+cpu/numpy2.1.3',history_context_frames=18,require_confirm_elapsed=True,scaler_source=scaler,research_plan_sha256=sha(OUT/'research_plan.json'),development_sha256=sha(bundle/'development_manifest.json'),background_sha256=sha(bundle/'background_observations.json'),negative_scope='Original author-normal clip observations; reviewed sparse BG points only in positive clips, no unknown frame labels')
    write_new(bundle/'linear_training_config.json',config)
    for p in bundle.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    expected={p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file()}
    write_new(OUT/'code_capsule.json',dict(files=expected,config=config,status='AST_HASH_CHECKED_NOT_CLOUD_TESTED_NOT_FITTED',local_operations='Metadata/byte staging only, no Torch import or model execution'))
    upload=STAGE/'upload';shutil.copytree(bundle,upload);write_new(upload/'dataset-metadata.json',dict(id=DATASET,title='DACN E4 regularized linear code v104',licenses=[dict(name='other')],isPrivate=True))
    reserve(ROOT,'system_evidence','v105_regularized_linear_preflight',source='v104position-blind linear39fit plan; strongWolfe/recovery/pointweight units+4realTRAINcache smoke onfreeKaggleCPU before fitting')
    build('preflight',expected)
    log(ROOT,'v104 code capsule đã AST/hash kiểm và chuẩn bị v105 preflight. Chưa chạy model hoặc fit tại laptop. Mọi thử optimizer và4 TRAIN cache sẽ trên Kaggle CPU; numerical guard1e-5 giữ nguyên, no-GRU/bias eligibility kiểm trước39fits.')


def build(mode,expected,gate_ref=None,gate_sha=None):
    kernel=STAGE/('kernel_'+mode);kernel.mkdir();boot='''import os,sys,json,hashlib,shutil,subprocess
from pathlib import Path
def mount(ref):
 p=Path('/kaggle/input/notebooks')/ref
 return p if p.is_dir() else Path('/kaggle/input')/ref.split('/')[-1]
payload=Path('/kaggle/input/datasets/laqun0211/dacn-e4-regularized-linear-code-v104')
if not payload.is_dir():payload=Path('/kaggle/input/dacn-e4-regularized-linear-code-v104')
work=Path('/tmp/regularized_linear_v104');work.mkdir()
for name,digest in expected.items():
 p=payload/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
 target=work/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
source=mount('laqun0211/dacn-e4-output-republish-v087')
transport=json.loads((source/'transport_verification.json').read_text());assert transport['status']=='ORIGINAL_OUTPUT_BYTES_REPUBLISHED_AND_HASH_VERIFIED'
out=Path('/kaggle/working/results');out.mkdir();(out/'input_hashes.json').write_text(json.dumps(expected,indent=2))
env={**os.environ,'PYTHONPATH':str(work),'OMP_NUM_THREADS':'2','CUBLAS_WORKSPACE_CONFIG':':4096:8','CUDA_VISIBLE_DEVICES':'-1'}
command=[sys.executable,'-u',str(work/'scripts/maintenance/kaggle_regularized_linear_study.py'),'--source',str(source/'results/full'),'--scaler-source',str(mount('laqun0211/dacn-e4-masked-ad-bg0-v101')/'results'),'--development',str(work/'development_manifest.json'),'--background',str(work/'background_observations.json'),'--protected',str(work/'protected_sources.json'),'--config',str(work/'linear_training_config.json'),'--final-manifest',str(work/'final_manifest.json'),'--legacy',str(work/'legacy_metrics.json'),'--out',str(out/'study')]
'''
    if mode=='preflight':boot+="command.append('--preflight-only')\n"
    else:boot+=f"gate=mount({gate_ref!r})/'results/study/preflight_complete.json'\nassert hashlib.sha256(gate.read_bytes()).hexdigest()=={gate_sha!r}\nassert json.loads(gate.read_text())['status']=='REGULARIZED_LINEAR_PREFLIGHT_PASS'\n"
    boot+='''with (out/'study.log').open('x') as log:
 process=subprocess.Popen(command,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 if process.wait():raise RuntimeError('Kaggle linear study blocked; preserve states/logs, never local fallback or metric change')
'''
    code='expected='+repr(expected)+'\n'+boot;tree=ast.parse(code);assert ast.literal_eval(tree.body[0].value)==expected
    write_new(kernel/'run.ipynb',dict(cells=[dict(cell_type='code',id='linear-v104',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5))
    slug='dacn-e4-regularized-linear-preflight-v105' if mode=='preflight' else 'dacn-e4-regularized-linear-study-v104'
    write_new(kernel/'kernel-metadata.json',dict(id='laqun0211/'+slug,title=slug.replace('-',' '),dataset_sources=[DATASET],kernel_sources=[MIRROR,SCALER]+([] if mode=='preflight' else [gate_ref])))


def submit(mode):
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    target=PREF if mode=='preflight' else OUT
    if (target/'submission_intent.json').exists():raise FileExistsError('Inspect remote before retry, unknown may already be accepted')
    kaggle.api.authenticate();quota=json.loads(kaggle.api.quota_view().to_json())
    if quota['gpuQuota'].get('isPayToScaleEnabled',False):raise RuntimeError('Free only')
    kernel=STAGE/('kernel_'+mode);meta=json.loads((kernel/'kernel-metadata.json').read_text());r=ApiSaveKernelRequest();r.slug=meta['id'];r.new_title=meta['title'];r.text=(kernel/'run.ipynb').read_text();r.language='python';r.kernel_type='notebook';r.is_private=True;r.enable_gpu=False;r.enable_tpu=False;r.enable_internet=True;r.dataset_data_sources=meta['dataset_sources'];r.kernel_data_sources=meta['kernel_sources'];r.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL;r.session_timeout_seconds=1800 if mode=='preflight' else 14400
    write_new(target/'submission_intent.json',dict(kernel=meta['id'],at=datetime.datetime.now(datetime.timezone.utc).isoformat(),quota=quota,notebook_sha256=sha(kernel/'run.ipynb'),platform='Kaggle CPU',local_heavy_computation=False,free_only=True))
    with kaggle.api.build_kaggle_client() as client:response=client.kernels.kernels_api_client.save_kernel(r)
    receipt=dict(requested=meta['id'],actual_ref=response.ref,url=response.url,version=response.version_number,error=response.error,invalid_datasets=list(response.invalid_dataset_sources or []),invalid_kernels=list(response.invalid_kernel_sources or []));write_new(target/'submission_receipt.json',receipt);print(json.dumps(receipt),flush=True)
    if receipt['error'] or receipt['invalid_datasets'] or receipt['invalid_kernels']:raise RuntimeError('Rejected/uncertain: inspect saved receipt')
    log(ROOT,'Đã submit '+mode+' regularized linear lên free Kaggle CPU: '+response.url+'. Mọi source/hash/config trước fit; chưa nhận kết quả chất lượng, không chạy model local.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','submit-preflight','submit-full']);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='submit-preflight':submit('preflight')
    else:
        import kaggle
        receipt=json.loads((PREF/'submission_receipt.json').read_text());ref=receipt['actual_ref'].removeprefix('/code/');gate=PREF/'kaggle_outputs/results/study/preflight_complete.json'
        if json.loads(kaggle.api.kernels_status(ref+'/'+str(receipt['version'])).to_json()).get('status','QUEUED')!='COMPLETE' or json.loads(gate.read_text())['status']!='REGULARIZED_LINEAR_PREFLIGHT_PASS':raise ValueError('Verified cloud PASS required before39fits')
        expected=json.loads((OUT/'code_capsule.json').read_text())['files'];build('full',expected,ref,sha(gate));submit('full')
