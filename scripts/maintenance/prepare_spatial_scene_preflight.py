"""Code/metadata-only staging; one free Kaggle T4 spatial feasibility pilot."""
from __future__ import annotations
import argparse
import ast
import csv
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha,log
from src.storage_paths import output_path
OUT=output_path(ROOT,'system_evidence','v109_spatial_scene_preflight')
STAGE=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/spatial_scene_preflight_v109'
DATASET='laqun0211/dacn-e4-spatial-scene-pilot-code-v109'


def prepare():
    if STAGE.exists():raise FileExistsError('Preserve existing capsule')
    base=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/native_region_v108/bundle';bundle=STAGE/'bundle';shutil.copytree(base,bundle)
    for name in ['src/spatial_scene_probe.py','src/research_state_codec.py','scripts/maintenance/kaggle_spatial_scene_preflight.py','tests/test_spatial_scene_probe.py']:shutil.copyfile(ROOT/name,bundle/name)
    csvpath=ROOT/'data_raw/accident/public_selected/metadata-real.csv'
    with csvpath.open(encoding='utf-8') as f:authors={Path(i['path']).stem:i for i in csv.DictReader(f)}
    items=json.loads((bundle/'point_audit_manifest.json').read_text())['records'];augmented=[]
    for item in items:
        if item['status']=='accepted_point':
            author=authors[item['video_id']]
            if int(author['accident_frame'])!=item['point_frame']:raise ValueError('Author point differs')
            item={**item,'author_bbox_norm':[float(author[k]) for k in ['x1','y1','x2','y2']],'author_metadata_row':author}
        augmented.append(item)
    write_new(bundle/'spatial_pilot_manifest.json',dict(records=augmented,source_metadata_csv_sha256=sha(csvpath)))
    for p in bundle.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    expected={p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file()};write_new(OUT/'code_capsule.json',dict(files=expected,status='AST_METADATA_HASH_CHECKED_NOT_EXECUTED',head_norm='Per-pixel channel LayerNorm, never global H/W or batch statistics. Local vs2x2control and640vs960 same41633nominalparameters/seed/region-MILobjective. No startupblind18 requirement.',derivative='Actualpastdt, firstD0/gap>.25reset, history18; image-plane feature-change, notphysicalvelocity. Pilot clamps[-10,10] without fittingbenchmarknormalizer, fullstudywillneedTRAIN-onlyscaler beforefits.',scope='Engineering only; four realTRAINclips, 2optimizersteps percondition, noFinalreads/fits/labelchanges',local_heavy_computation=False))
    upload=STAGE/'upload';shutil.copytree(bundle,upload);write_new(upload/'dataset-metadata.json',dict(id=DATASET,title='DACN E4 spatial scene pilot code v109',licenses=[dict(name='other')],isPrivate=True))
    boot='''import os,sys,json,hashlib,shutil,subprocess
from pathlib import Path
payload=Path('/kaggle/input/datasets/laqun0211/dacn-e4-spatial-scene-pilot-code-v109')
if not payload.is_dir():payload=Path('/kaggle/input/dacn-e4-spatial-scene-pilot-code-v109')
work=Path('/tmp/spatial_scene_preflight_v109');work.mkdir()
for name,digest in expected.items():
 p=payload/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
 target=work/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
source=Path('/kaggle/input/notebooks/laqun0211/dacn-e4-output-republish-v087')
if not source.is_dir():source=Path('/kaggle/input/dacn-e4-output-republish-v087')
assert json.loads((source/'transport_verification.json').read_text())['status']=='ORIGINAL_OUTPUT_BYTES_REPUBLISHED_AND_HASH_VERIFIED'
out=Path('/kaggle/working/results');out.mkdir();(out/'input_hashes.json').write_text(json.dumps(expected,indent=2))
env={**os.environ,'PYTHONPATH':str(work),'CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'2'}
with (out/'pip.log').open('x') as log:
 installed=subprocess.run([sys.executable,'-m','pip','install','--no-deps','-r',str(work/'requirements.txt')],cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT)
if installed.returncode:raise RuntimeError('Pinned dependencies unavailable; no local fallback')
command=[sys.executable,'-u',str(work/'scripts/maintenance/kaggle_spatial_scene_preflight.py'),'--input','/kaggle/input','--source',str(source/'results/full'),'--manifest',str(work/'spatial_pilot_manifest.json'),'--protected',str(work/'protected_sources.json'),'--device','cuda:0','--out',str(out/'preflight')]
with (out/'preflight.log').open('x') as log:
 process=subprocess.Popen(command,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 if process.wait():raise RuntimeError('Spatial GPU preflight blocked; preserve logs, no automatic fitting/local fallback')
'''
    code='expected='+repr(expected)+'\n'+boot;tree=ast.parse(code);assert ast.literal_eval(tree.body[0].value)==expected
    kernel=STAGE/'kernel';kernel.mkdir();write_new(kernel/'run.ipynb',dict(cells=[dict(cell_type='code',id='spatial-scene-preflight-v109',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5))
    log(ROOT,'v109 spatialP3 engineeringcode đãAST/hash kiểm:41633paramhead, PixelLayerNorm(channels từngô,khôngglobal/batchstats), fullmapvs2x2control×640/960, actualpastD/history18/no18warmupblind. Source4TRAIN/f59/authorROI/P3shape64×H/8×W/8 phảiquaactualcloudtests. Chưafitbenchmark; chỉsẽxin1freeT4pilot<=900s saukiểmquota, noCPU/localfallbacktựđộng.')


def submit():
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    if (OUT/'submission_intent.json').exists():raise FileExistsError('Inspect remote before retry')
    kaggle.api.authenticate();quota=json.loads(kaggle.api.quota_view().to_json());gpu=quota['gpuQuota'];duration=lambda v:float(re.match(r'[0-9]+(?:\.[0-9]+)?',str(v))[0]);remaining=duration(gpu['totalTimeAllowed'])-duration(gpu.get('timeUsed','0s'))-duration(gpu.get('timeReserved','0s'))
    if gpu.get('isPayToScaleEnabled',False) or remaining<1200:raise RuntimeError('Insufficient freeGPUmargin, no paid/local fallback')
    original=json.loads((ROOT/'outputs/system_evidence/v079_kaggle_full_pipeline/main_submission_intent.json').read_text(encoding='utf-8'));image=original['docker_image']
    r=ApiSaveKernelRequest();r.slug='laqun0211/dacn-e4-spatial-scene-preflight-v109';r.new_title='DACN E4 spatial scene preflight v109';r.text=(STAGE/'kernel/run.ipynb').read_text();r.language='python';r.kernel_type='notebook';r.is_private=True;r.enable_gpu=True;r.enable_tpu=False;r.enable_internet=True;r.machine_shape='NvidiaTeslaT4';r.docker_image=image;r.docker_image_pinning_type='original';r.dataset_data_sources=[DATASET,'laqun0211/dacn-e4-multimodal-full-code-v079','picekl/accident'];r.kernel_data_sources=['laqun0211/dacn-e4-output-republish-v087'];r.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL;r.session_timeout_seconds=900
    write_new(OUT/'submission_intent.json',dict(kernel=r.slug,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),quota=quota,free_gpu_seconds_before=remaining,notebook_sha256=sha(STAGE/'kernel/run.ipynb'),docker_image=image,platform='Requested freeKaggleT4, actualstatus/runtime notyetobserved',new_experiment_fits=0,protected_reads=0,max_session_seconds=900,new_local_heavy_computation=False))
    with kaggle.api.build_kaggle_client() as client:response=client.kernels.kernels_api_client.save_kernel(r)
    receipt=dict(requested=r.slug,actual_ref=response.ref,url=response.url,version=response.version_number,error=response.error,invalid_datasets=list(response.invalid_dataset_sources or []),invalid_kernels=list(response.invalid_kernel_sources or []));write_new(OUT/'submission_receipt.json',receipt);print(json.dumps(receipt),flush=True)
    if receipt['error'] or receipt['invalid_datasets'] or receipt['invalid_kernels']:raise RuntimeError('Rejected/uncertain, inspect receipt')
    log(ROOT,'Đãsubmit1freeT4 v109preflight tốiđa900s: '+response.url+'. QuotaGPUtrướcsend='+str(remaining)+'s, noPaid. Chưa biếtcapacity/actualrunning; chỉ4TRAIN/engineering8optimizersteps/0benchmarkfit/0Finalreads. Fullstudyphảichờresource/latency/correctness evidence; khôngtrainlaptop hoặc fallbackimlặng.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit']);a=p.parse_args();prepare() if a.action=='prepare' else submit()
