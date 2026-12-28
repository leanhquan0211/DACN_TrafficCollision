"""Prepare or submit the registered Kaggle-only visual scene head experiment."""
from __future__ import annotations
import argparse
import ast
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import reserve,write_new,sha,log


def locations():
    return ROOT/'outputs/shared_evaluations/v066_scene_visual_kaggle_training',Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/scene_visual_v066'


def prepare():
    out,stage=locations();features=ROOT/'outputs/system_evidence/v065_scene_visual_development_features'
    if (out/'preflight.json').exists():raise FileExistsError('Already prepared; do not rebuild immutable bundle')
    if any(not (features/f'full_shard{i}_summary.json').exists() for i in [0,1]):raise RuntimeError('Both development extraction shards must finish')
    manifest=json.loads((features/'development_manifest.json').read_text(encoding='utf-8'))['records']
    actual=list((features/'features').glob('*.jsonl.gz'))
    if {p.name[:-9] for p in actual}!={r['video_id'] for r in manifest}:raise ValueError('Incomplete or unexpected feature IDs')
    data=reserve(ROOT,'data_release','v007_scene_visual_point_null',source='v065 genericCOCO visual development caches, sparse nominated impact and author-normal labels, no test inputs; f16 features FP32 head')
    stage.mkdir(exist_ok=False);bundle=stage/'bundle';(bundle/'src').mkdir(parents=True);upload=stage/'upload';upload.mkdir()
    path=bundle/'visual_data.jsonl';counts={};cache_hashes={};targets=[]
    from src.scene_visual_model import unpack_record,target_index
    with path.open('x',encoding='utf-8') as output:
        for item in manifest:
            cache=features/'features'/(item['video_id']+'.jsonl.gz')
            with gzip.open(cache,'rt',encoding='utf-8') as handle:record=json.loads(handle.read())
            if record['declared_media_sha256']!=item['declared_media_sha256'] or record['imgsz']!=640:raise ValueError('Feature provenance mismatch')
            array=unpack_record(record);target=target_index(record)
            counts[item['role']+'/'+item['status']]=counts.get(item['role']+'/'+item['status'],0)+1
            targets.append(dict(video_id=item['video_id'],role=item['role'],source=item['source'],status=item['status'],point_timestamp_s=item.get('point_timestamp_s'),target_index=target,
                selected_frames=len(record['timestamps_s']),source_cache_path=cache.relative_to(ROOT).as_posix(),source_cache_sha256=sha(cache)))
            output.write(json.dumps(record,separators=(',',':'))+'\n');cache_hashes[item['video_id']]=sha(cache)
    # Shared release contains a single compressed derivative, never per-baseline data.
    with path.open('rb') as source,gzip.open(data/'visual_data.jsonl.gz','xb') as target:shutil.copyfileobj(source,target)
    write_new(data/'manifest.json',dict(counts=counts,records=targets,plaintext_sha256=sha(path),release_gzip_sha256=sha(data/'visual_data.jsonl.gz'),
        source_train_val_overlap=0,test_feature_reads=0,scope='Sparse nominated impact/null-class supervision; no dense positive-clip background or physical-pair labels; camera independence provisional'))
    config=dict(data_sha256=sha(path),modes=['visual_frame','visual_gru','visual_delta_gru','clock_gru'],seeds=[42,123,2026],epochs=40,early_stopping_start=21,patience=10,
        lr=.001,batch_size=32,hidden=32,gradient_clip_norm=5.,training_device='cpu',prefix_jitter_min_predecessors=18,normal_draws_per_batch=4,
        objective='Balanced point/null categorical CE per class; sparse nominated points and author-normal clips only',platform='Kaggle CPU free only')
    write_new(out/'config.json',config);write_new(bundle/'config.json',config)
    for relative in ['src/scene_visual_model.py','src/training_platform_guard.py']:shutil.copyfile(ROOT/relative,bundle/relative)
    (bundle/'src/__init__.py').write_text('',encoding='utf-8');shutil.copyfile(ROOT/'scripts/maintenance/train_scene_visual_heads.py',bundle/'worker.py')
    hashes={p.relative_to(bundle).as_posix():sha(p) for p in bundle.rglob('*') if p.is_file()}
    shutil.make_archive(str(upload/'bundle'),'zip',bundle)
    write_new(upload/'dataset-metadata.json',dict(id='laqun0211/dacn-scene-visual-data-v066',title='DACN scene visual data v066',licenses=[dict(name='other')]))
    # Separate import root models the Kaggle mount and never fits locally.
    snippet="""import sys,json,torch;from pathlib import Path
sys.path.insert(0,sys.argv[1])
from src.scene_visual_model import make_model,unpack_record,target_index,null_point_loss
root=Path(sys.argv[1]);records=[]
with (root/'visual_data.jsonl').open() as f:
 for line in f:
  r=json.loads(line)
  if r['video_id'] in ['-RE3XseZINA_00','-i9bRJWMtTo_00','20220518_acci-bg56','20220518_acci-bg6']:records.append(r)
assert len(records)==4
for r in records:
 x=torch.from_numpy(unpack_record(r))[None,:,:];target=target_index(r)
 for mode in ['visual_frame','visual_gru','visual_delta_gru','clock_gru']:
  with torch.inference_mode():scores=make_model(mode)(x)
  assert scores.shape==(1,len(r['timestamps_s']))
  assert torch.isfinite(null_point_loss(scores,torch.tensor([len(r['timestamps_s'])]),torch.tensor([target])))
print('ISOLATED_REAL_VIDEO_FEATURE_TO_CAUSAL_HEAD_SMOKE_PASS_NO_FITTING')
"""
    smoke=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-I','-X','utf8','-c',snippet,str(bundle)],capture_output=True,text=True,encoding='utf-8',env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1'})
    if smoke.returncode:raise RuntimeError(smoke.stderr)
    tests=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-X','utf8','-m','unittest','tests.test_scene_visual_features','tests.test_scene_visual_model','tests.test_training_platform_guard','-v'],capture_output=True,text=True,encoding='utf-8',env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1'})
    if tests.returncode:raise RuntimeError(tests.stderr)
    source=r'''import os,sys,json,hashlib,zipfile,shutil,subprocess
from pathlib import Path
expected=EXPECTED_FILES
work=Path('/tmp/scene_visual_v066');work.mkdir(exist_ok=False)
archives=list(Path('/kaggle/input').rglob('bundle.zip'))
if len(archives)>1:raise RuntimeError('Ambiguous input bundle')
if archives:
    if hashlib.sha256(archives[0].read_bytes()).hexdigest()!=EXPECTED_ARCHIVE:raise RuntimeError('Bundle SHA mismatch')
    with zipfile.ZipFile(archives[0]) as zipped:
        for name in expected:
            target=work/name;target.parent.mkdir(exist_ok=True,parents=True);target.write_bytes(zipped.read(name))
else:
    for name in expected:
        paths=[p for p in Path('/kaggle/input').rglob(Path(name).name) if p.as_posix().endswith(name)]
        if len(paths)!=1:raise RuntimeError('Missing/ambiguous '+name)
        target=work/name;target.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(paths[0],target)
for name,expected_sha in expected.items():
    if hashlib.sha256((work/name).read_bytes()).hexdigest()!=expected_sha:raise RuntimeError('Input SHA mismatch '+name)
export=Path('/kaggle/working/results');export.mkdir()
with (export/'training.log').open('w') as log:
    process=subprocess.Popen([sys.executable,'-u',str(work/'worker.py'),'--data',str(work/'visual_data.jsonl'),'--config',str(work/'config.json'),'--out',str(export/'models')],cwd=work,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
    if process.wait():raise RuntimeError('Visual scene worker failed; preserve log')
print((export/'models/summary.json').read_text())
'''
    source=source.replace('EXPECTED_FILES',repr(hashes)).replace('EXPECTED_ARCHIVE',repr(sha(upload/'bundle.zip')));ast.parse(source)
    kernel=stage/'kernel';kernel.mkdir()
    write_new(kernel/'run.ipynb',dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=[source])],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=4))
    write_new(kernel/'kernel-metadata.json',dict(id='laqun0211/dacn-scene-visual-train-v066',title='DACN scene visual train v066',code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=['laqun0211/dacn-scene-visual-data-v066']))
    write_new(out/'preflight.json',dict(status='PASS_BEFORE_KAGGLE_UPLOAD',test_log=tests.stderr,isolated_real_feature_smoke=smoke.stdout,source_files=hashes,
        zip_sha256=sha(upload/'bundle.zip'),kernel_sha256=sha(kernel/'run.ipynb'),feature_caches_sha256=cache_hashes,data_sha256=sha(path),counts=counts,training=False,
        feature_real_media_preflight_sha256=sha(features/'development_preflight.json')))
    log(ROOT,'v066 đã chuẩn bị releasevisual point/null '+str(counts)+';4modes×3seeds,40max/stop21pat10. Unit/isolatedrealfeature→head smoke đạt, khôngfitlocal. Uploadinputprivate vàtrainKaggleCPUfree làbướctiếp, test chưađọc.')
    print('PREPARED_VISUAL_TRAIN',stage,'ZIP_MB',round((upload/'bundle.zip').stat().st_size/1e6,2),flush=True)


def submit():
    out,stage=locations()
    if (out/'submission_intent.json').exists():raise FileExistsError('Submission attempted; inspect remote, never blindly retry')
    preflight=json.loads((out/'preflight.json').read_text(encoding='utf-8'))
    if sha(stage/'kernel/run.ipynb')!=preflight['kernel_sha256']:raise ValueError('Kernel changed after preflight')
    from scripts.kaggle_manager import _run_kaggle
    status=_run_kaggle(['datasets','status','laqun0211/dacn-scene-visual-data-v066'],check=False)
    if status.returncode or 'READY' not in status.stdout.upper():raise RuntimeError('Input dataset is not ready')
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    api=kaggle.api;api.authenticate();quota=json.loads(api.quota_view().to_json())
    if quota['gpuQuota'].get('isPayToScaleEnabled',False):raise RuntimeError('Free only')
    meta=json.loads((stage/'kernel/kernel-metadata.json').read_text())
    request=ApiSaveKernelRequest();request.slug=meta['id'];request.new_title=meta['title'];request.text=(stage/'kernel/run.ipynb').read_text()
    request.language='python';request.kernel_type='notebook';request.is_private=True;request.enable_gpu=False;request.enable_tpu=False;request.enable_internet=True
    request.dataset_data_sources=meta['dataset_sources'];request.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL;request.session_timeout_seconds=7200
    write_new(out/'submission_intent.json',dict(kernel=meta['id'],quota=quota,notebook_sha256=preflight['kernel_sha256'],training_platform='Kaggle CPU',max_models=12))
    try:
        with api.build_kaggle_client() as client:result=client.kernels.kernels_api_client.save_kernel(request)
        payload=json.loads(result.to_json());write_new(out/'submission_receipt.json',payload)
        if result.error:raise RuntimeError(result.error)
    except Exception as exc:
        response=getattr(exc,'response',None);write_new(out/'submission_failure.json',dict(type=type(exc).__name__,status=getattr(response,'status_code',None),body=getattr(response,'text','')[:4000]));raise
    log(ROOT,'v066 đã đượcKaggle chấpnhận PRIVATECPU,4heads×3seeds, khôngGPUlocal. Theo dõi đếnhoàn tất, rồivalidationlock trướcfinalfeature extraction. '+str(payload))
    print(json.dumps(payload),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','submit']);args=parser.parse_args();prepare() if args.action=='prepare' else submit()
