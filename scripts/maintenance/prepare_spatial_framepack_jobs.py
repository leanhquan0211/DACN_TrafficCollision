"""Metadata/code staging and four free Kaggle CPU frame-pair producers."""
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
from src.storage_paths import output_path,processed_release_path
OUT=output_path(ROOT,'system_evidence','v111_spatial_frame_preparation')
PREF=output_path(ROOT,'system_evidence','v112_spatial_frame_preflight')
STAGE=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/spatial_framepack_v111'
DATASET='laqun0211/dacn-e4-spatial-framepack-code-v111'


def prepare():
    if STAGE.exists():raise FileExistsError('Preserve existing capsule')
    base=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/spatial_scene_preflight_v109/bundle';bundle=STAGE/'bundle';shutil.copytree(base,bundle)
    for name in ['src/spatial_framepack.py','src/masked_generic_event.py','scripts/maintenance/kaggle_spatial_framepack.py','tests/test_spatial_framepack.py']:shutil.copyfile(ROOT/name,bundle/name)
    release=processed_release_path(ROOT,'v010_spatial_scene_supervision')
    for name in ['development_manifest.json','background_observations.json','spatial_annotations.json']:shutil.copyfile(release/name,bundle/name)
    items=json.loads((release/'development_manifest.json').read_text(encoding='utf-8'))['records'];batches=[];current=[];frames=0;volume=0
    for item in items:
        if current and (frames+item['declared_frames']>34000 or volume+item['size_bytes']>290_000_000):batches.append(dict(id='frameprep_'+str(len(batches)).zfill(2),video_ids=current,declared_native_frames=frames,declared_source_bytes=volume));current=[];frames=0;volume=0
        if item['declared_frames']>34000 or item['size_bytes']>290_000_000:raise ValueError('Individual source exceeds conservative prep cap')
        current.append(item['video_id']);frames+=item['declared_frames'];volume+=item['size_bytes']
    if current:batches.append(dict(id='frameprep_'+str(len(batches)).zfill(2),video_ids=current,declared_native_frames=frames,declared_source_bytes=volume))
    write_new(bundle/'preparation_batches.json',dict(batches=batches,operational_caps=dict(bytes=300_000_000,native_frames=35000),planning_margin=dict(bytes=290_000_000,native_frames=34000)))
    write_new(OUT/'preparation_batches.json',dict(batches=batches,worker_assignment={str(i):[b['id'] for b in batches[i::4]] for i in range(4)},videos=len(items)))
    for p in bundle.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    expected={p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file()};write_new(OUT/'code_capsule.json',dict(files=expected,status='AST_HASH_CHECKED_NOT_CLOUD_EXECUTED',source_release='v010_spatial_scene_supervision',local_operations='Metadata/AST/hash/copy only. No actual pixel processing or Torch locally.',scope='Fullcanonicaldecode andlosslessPNGroundtrip onlyonKaggleCPU. PNG payloads remain inKaggle, summary/hash metadata onlycollected.'))
    upload=STAGE/'upload';shutil.copytree(bundle,upload);write_new(upload/'dataset-metadata.json',dict(id=DATASET,title='DACN E4 spatial framepack code v111',licenses=[dict(name='other')],isPrivate=True));build('pilot',expected)
    log(ROOT,'v111/v112 code đãAST/hash chuẩn bị. Metadata860video chia '+str(len(batches))+'subbatches dưới290MB/34000nativeframes (runtimecap300MB/35000),4CPUworkers dựkiến. Geometry dùngFFmpeg6.1 actualround/pad (đọcsourceofficial), unit sẽđốichiếuvớifilterthật cảtỷlệlẻ. Pilot4TRAIN phảiPNG/pixel/native/sourcePASS trướcbulk. KhôngCNNfit hoặc xửlýảnhlocal.')


def build(mode,expected,gate_ref=None,gate_sha=None):
    kernel=STAGE/('kernel_'+mode);kernel.mkdir();boot='''import os,sys,json,hashlib,shutil,subprocess
from pathlib import Path
payload=Path('/kaggle/input/datasets/laqun0211/dacn-e4-spatial-framepack-code-v111')
if not payload.is_dir():payload=Path('/kaggle/input/dacn-e4-spatial-framepack-code-v111')
work=Path('/tmp/spatial_framepack_v111');work.mkdir()
for name,digest in expected.items():
 p=payload/name;assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,name
 target=work/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
source=Path('/kaggle/input/notebooks/laqun0211/dacn-e4-output-republish-v087')
if not source.is_dir():source=Path('/kaggle/input/dacn-e4-output-republish-v087')
assert json.loads((source/'transport_verification.json').read_text())['status']=='ORIGINAL_OUTPUT_BYTES_REPUBLISHED_AND_HASH_VERIFIED'
out=Path('/kaggle/working/results');out.mkdir();(out/'input_hashes.json').write_text(json.dumps(expected,indent=2))
env={**os.environ,'PYTHONPATH':str(work),'CUDA_VISIBLE_DEVICES':'-1','OMP_NUM_THREADS':'2'}
command=[sys.executable,'-u',str(work/'scripts/maintenance/kaggle_spatial_framepack.py'),'--input','/kaggle/input','--source',str(source/'results/full'),'--manifest',str(work/'development_manifest.json'),'--regions',str(work/'spatial_annotations.json'),'--background',str(work/'background_observations.json'),'--protected',str(work/'protected_sources.json'),'--batches',str(work/'preparation_batches.json'),'--out',str(out/'framepack')]
'''
    if mode=='pilot':boot+="command.append('--pilot-only')\n"
    else:
        shard=int(mode.removeprefix('shard'));boot+=f"gate=Path('/kaggle/input/notebooks/{gate_ref}')/'results/framepack/summary.json'\nif not gate.is_file():gate=Path('/kaggle/input/{gate_ref.split('/')[-1]}')/'results/framepack/summary.json'\nassert hashlib.sha256(gate.read_bytes()).hexdigest()=={gate_sha!r}\nassert json.loads(gate.read_text())['status']=='SPATIAL_FRAMEPACK_PILOT_PASS'\ncommand.extend(['--shard',{str(shard)!r},'--shards','4'])\n"
    boot+='''with (out/'preparation.log').open('x') as log:
 process=subprocess.Popen(command,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 if process.wait():raise RuntimeError('Spatial framepack blocked; preserve completed files, no local fallback or source/GT repair')
'''
    code='expected='+repr(expected)+'\n'+boot;tree=ast.parse(code);assert ast.literal_eval(tree.body[0].value)==expected
    write_new(kernel/'run.ipynb',dict(cells=[dict(cell_type='code',id='spatial-framepack-v111',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5))
    slug='dacn-e4-spatial-framepack-pilot-v112' if mode=='pilot' else 'dacn-e4-spatial-framepack-'+mode+'-v111';write_new(kernel/'kernel-metadata.json',dict(id='laqun0211/'+slug,title=slug.replace('-',' '),dataset_sources=[DATASET,'picekl/accident'],kernel_sources=['laqun0211/dacn-e4-output-republish-v087']+([] if mode=='pilot' else [gate_ref])))


def submit(mode):
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    out=PREF if mode=='pilot' else OUT;prefix='' if mode=='pilot' else mode+'_'
    if (out/(prefix+'submission_intent.json')).exists():raise FileExistsError('Inspect remote before retry')
    kaggle.api.authenticate();quota=json.loads(kaggle.api.quota_view().to_json())
    if quota['gpuQuota'].get('isPayToScaleEnabled',False):raise RuntimeError('Free only')
    kernel=STAGE/('kernel_'+mode);meta=json.loads((kernel/'kernel-metadata.json').read_text());r=ApiSaveKernelRequest();r.slug=meta['id'];r.new_title=meta['title'];r.text=(kernel/'run.ipynb').read_text();r.language='python';r.kernel_type='notebook';r.is_private=True;r.enable_gpu=False;r.enable_tpu=False;r.enable_internet=True;r.dataset_data_sources=meta['dataset_sources'];r.kernel_data_sources=meta['kernel_sources'];r.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL;r.session_timeout_seconds=1800 if mode=='pilot' else 14400
    write_new(out/(prefix+'submission_intent.json'),dict(kernel=r.slug,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),quota=quota,notebook_sha256=sha(kernel/'run.ipynb'),compute_platform='Kaggle CPU',new_fits=0,held_reads=0,payload_collection='Kaggle-to-Kaggle only; client metadata only',local_heavy_compute=False))
    with kaggle.api.build_kaggle_client() as client:response=client.kernels.kernels_api_client.save_kernel(r)
    receipt=dict(requested=r.slug,actual_ref=response.ref,url=response.url,version=response.version_number,error=response.error,invalid_datasets=list(response.invalid_dataset_sources or []),invalid_kernels=list(response.invalid_kernel_sources or []));write_new(out/(prefix+'submission_receipt.json'),receipt);print(json.dumps(receipt),flush=True)
    if receipt['error'] or receipt['invalid_datasets'] or receipt['invalid_kernels']:raise RuntimeError('Rejected/uncertain, inspect receipt')
    log(ROOT,'Đãsubmit '+mode+' framepack lênfreeKaggleCPU: '+response.url+'. Đâydata-preparationkhôngfit/heldreads, khôngtiêuGPU, bulkPNGPayloadkhôngvềlaptop.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit-pilot','submit-shards']);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='submit-pilot':submit('pilot')
    else:
        import kaggle
        receipt=json.loads((PREF/'submission_receipt.json').read_text());ref=receipt['actual_ref'].removeprefix('/code/');summary=PREF/'kaggle_outputs/results/framepack/summary.json'
        if json.loads(kaggle.api.kernels_status(ref+'/'+str(receipt['version'])).to_json()).get('status','QUEUED')!='COMPLETE' or json.loads(summary.read_text())['status']!='SPATIAL_FRAMEPACK_PILOT_PASS':raise ValueError('Verified pilot PASS required before bulk')
        expected=json.loads((OUT/'code_capsule.json').read_text())['files']
        for i in range(4):mode='shard'+str(i);build(mode,expected,ref,sha(summary));submit(mode)
