"""Run both matched B0 arms from COCO initialization; local fallback or free T4 only."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import reserve,write_new,sha,log
from scripts.kaggle_manager import _run_kaggle
from scripts.run_e4_extraction_queue import ready_dataset
from src.e4_active_scope import B0_STAGE,B0_RELEASE,B0_PREFLIGHT,B0_VERSIONS

STAGE=B0_STAGE
VERSIONS=B0_VERSIONS


def outputs():
    review=B0_RELEASE/'visual_review.json'
    if not review.exists() or json.loads(review.read_text(encoding='utf-8'))['status']!='SELECTED_IMAGES_VISUALLY_SCREENED':raise RuntimeError('Selected B0 negatives have not passed visual eligibility screening')
    result={}
    for arm,version in VERSIONS.items():
        path=ROOT/'outputs/baselines/01_b0_image_detection'/version
        if not path.exists():path=reserve(ROOT,'baseline',version,baseline='B0',source='Source-clean matched '+arm+' arm; COCO initialization, fixed validation, no new-test/protected sources')
        result[arm]=path
    return result


def finalize(source,targets,platform):
    import torch
    summaries={}
    for arm,out in targets.items():
        folder=source/arm;summary=json.loads((folder/'training_summary.json').read_text(encoding='utf-8'))
        if summary['status']!='TRAINING_COMPLETE' or summary['test_consumed']:raise ValueError('Incomplete/invalid B0 arm')
        if sha(folder/'best.pt')!=summary['best_checkpoint_sha256']:raise ValueError('B0 checkpoint SHA mismatch')
        if summary['epochs_completed']<31:raise ValueError('B0 training ended before delayed stopping minimum')
        actual_args={}
        for checkpoint_name in ['best.pt','last.pt']:
            checkpoint=torch.load(folder/checkpoint_name,map_location='cpu',weights_only=False)
            args=checkpoint.get('train_args',{})
            for key in ['batch','imgsz','amp','optimizer','seed']:
                if args.get(key)!=summary['recipe'][key]:
                    raise ValueError(f'B0 actual {key}={args.get(key)} differs from locked recipe; no silent resource adjustment accepted')
            actual_args[checkpoint_name]={key:args.get(key) for key in ['batch','imgsz','amp','optimizer','seed']}
            del checkpoint
        if not(out/'training_summary.json').exists():
            weights=out/'weights';weights.mkdir(exist_ok=False)
            for name in ['best.pt','last.pt']:shutil.copy2(folder/name,weights/name)
            for name in ['results.csv','epochs.jsonl']:
                if (out/name).exists():raise FileExistsError('Partial finalized B0 output; inspect before resume')
                shutil.copy2(folder/name,out/name)
            write_new(out/'training_summary.json',{**summary,'platform':platform,'verified_actual_train_args':actual_args})
        summaries[arm]=summary
    mining=source/'mining_summary.json'
    if mining.is_file():
        result=json.loads(mining.read_text(encoding='utf-8'))
        if result['teacher']['test_consumed'] or result['teacher']['smoke']:raise ValueError('Invalid main mining teacher')
        if result['teacher']['checkpoint_sha256']!=summaries['control']['best_checkpoint_sha256']:raise ValueError('Hard-negative teacher is not the trained clean control')
        write_new(targets['hardneg']/'negative_selection.json',result)
        write_new(B0_RELEASE/'selected_hardneg_source_manifest.json',result)
    log(ROOT,'B0 camera-safe control/hard-negative TRAINING_COMPLETE trên '+platform+'; cùng '+str(summaries['control']['train_images'])+' train/'+str(summaries['control']['val_images'])+' val, COCO initialization, 100 max epochs, stopping start=21/patience=10. 0 UA development; hardneg mine bằng clean control. Checkpoint versions '+str(VERSIONS)+'; image validation không phải metric sự kiện.')
    return summaries


def local():
    raise RuntimeError('KAGGLE_ONLY_TRAINING: local B0 fallback retired by user directive 2026-12-07; historical implementation below is retained for provenance.')
    targets=outputs()
    if all((p/'training_summary.json').exists() for p in targets.values()):print('B0_ALREADY_TRAINED');return
    if (STAGE/'submission_receipt.json').exists():raise RuntimeError('Cloud B0 submission already accepted; monitor it instead of duplicate local training')
    recovery_marker=STAGE/('training_source_'+VERSIONS['hardneg']+'.json')
    if recovery_marker.exists():
        from src.e4_active_scope import CONTEXT_CACHE
        batches=json.loads((CONTEXT_CACHE/'context_plan.json').read_text(encoding='utf-8'))['batches']
        if any(not(CONTEXT_CACHE/'batches'/b['batch_id']/'verified_summary.json').exists() for b in batches):raise RuntimeError('Exclusive B0 recovery waits for all context GPU work to finish')
    checked=json.loads((B0_PREFLIGHT/'preflight.json').read_text(encoding='utf-8'))
    if checked['status']!='PASSED' or sha(STAGE/'upload/b0_inputs.zip')!=checked['payload_sha256']:raise RuntimeError('Camera-safe B0 bundle missing/changed since preflight')
    import hashlib
    with zipfile.ZipFile(STAGE/'upload/b0_inputs.zip') as bundle:
        for name in ['scripts/kaggle_e4_b0_worker.py','src/e4_b0_mining.py','configs/b0_e4_recipe.json','yolov8s.pt']:
            if hashlib.sha256(bundle.read('code/'+name)).hexdigest()!=sha(STAGE/'code'/name):raise ValueError('Staged B0 code/recipe differs from tested bundle: '+name)
    if sha(ROOT/'src/e4_b0_mining.py')!=sha(STAGE/'code/src/e4_b0_mining.py'):raise ValueError('Local clean-teacher miner changed since bundle smoke')
    # Verify the fixed batch/precision on the actual local GPU before either full fit.
    smoke_prefix='gpu_recovery_preflight' if recovery_marker.exists() else 'gpu_preflight'
    gpu_preflight=STAGE/(smoke_prefix+'.json')
    if not gpu_preflight.exists():
        smoke_out=STAGE/(smoke_prefix+'_control')
        with (STAGE/(smoke_prefix+'.log')).open('xb') as stream:
            result=subprocess.run([sys.executable,'-X','utf8','-u','-B',str(STAGE/'code/scripts/kaggle_e4_b0_worker.py'),
                '--data-root',str(STAGE/'smoke_data'),'--out-dir',str(smoke_out),'--arm','control','--device','0','--smoke'],
                cwd=STAGE,env={**os.environ,'YOLO_VERBOSE':'False','YOLO_CONFIG_DIR':str(STAGE/'yolo_settings')},stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError('Actual-GPU B0 smoke failed; preserve log, do not start main fits')
        import torch
        checkpoint=torch.load(smoke_out/'last.pt',map_location='cpu',weights_only=False)
        recipe=json.loads((STAGE/'code/configs/b0_e4_recipe.json').read_text(encoding='utf-8'))
        actual=checkpoint.get('train_args',{})
        for key in ['batch','imgsz','amp','optimizer','seed']:
            if actual.get(key)!=recipe[key]:raise ValueError('GPU smoke silently adjusted '+key+'; no main training allowed')
        del checkpoint
        write_new(gpu_preflight,dict(status='PASSED',actual_recipe={k:actual[k] for k in ['batch','imgsz','amp','optimizer','seed']},
            smoke_only=True,checkpoint_reused_for_main=False,recovery_after_cuda_error=recovery_marker.exists()))
        log(ROOT,'B0 actual local GPU preflight 1 epoch trên ảnh thật đã đạt đúng batch/precision/recipe; cả hai main arms vẫn khởi tạo lại COCO, không dùng weights smoke.')
    # Extract only data; the already-tested code/COCO bytes stay unchanged.
    with zipfile.ZipFile(STAGE/'upload/b0_inputs.zip') as z:
        for name in z.namelist():
            if not name.startswith('dataset/') or name.endswith('/'):continue
            path=(STAGE/name).resolve()
            if not path.is_relative_to(STAGE.resolve()):raise ValueError('Unsafe portable B0 path')
            if path.exists():continue
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as f:f.write(z.read(name))
    source_manifest=STAGE/('training_source_'+VERSIONS['hardneg']+'.json')
    if source_manifest.exists():
        recovery=json.loads(source_manifest.read_text(encoding='utf-8'));source=Path(recovery['directory'])
        if not source.resolve().is_relative_to(STAGE.resolve()):raise ValueError('Invalid training recovery directory')
        if recovery['gpu_policy']!='exclusive_after_context_complete':raise ValueError('Unexpected recovery policy')
        from src.e4_active_scope import CONTEXT_CACHE
        plan=json.loads((CONTEXT_CACHE/'context_plan.json').read_text(encoding='utf-8'))['batches']
        if any(not(CONTEXT_CACHE/'batches'/b['batch_id']/'verified_summary.json').exists() for b in plan):raise RuntimeError('Serial recovery waits for context extraction completion')
    else:source=STAGE/'local_training'
    source.mkdir(exist_ok=True)
    for arm in ['control','hardneg']:
        if (source/arm/'training_summary.json').exists():continue
        extra=[]
        if arm=='hardneg':
            manifest=STAGE/'dataset/clean_teacher_manifest.json'
            if not manifest.exists():
                from src.e4_b0_mining import mine
                result=mine(STAGE/'dataset',source/'control/best.pt',source/'control/training_summary.json',manifest,device='0')
                write_new(source/'mining_summary.json',result)
            extra=['--manifest',str(manifest)]
        stream=STAGE/(arm+'_'+VERSIONS[arm]+'_local_training.log') if source_manifest.exists() else STAGE/(arm+'_local_training.log')
        env={**os.environ,'YOLO_VERBOSE':'False','YOLO_CONFIG_DIR':str(STAGE/'yolo_settings')}
        with stream.open('xb') as f:
            result=subprocess.run([sys.executable,'-X','utf8','-u','-B',str(STAGE/'code/scripts/kaggle_e4_b0_worker.py'),
                '--data-root',str(STAGE/'dataset'),'--out-dir',str(source/arm),'--arm',arm,'--device','0',*extra],cwd=STAGE,
                env=env,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError('Local B0 arm failed; preserve checkpoint/log and inspect '+str(stream))
    finalize(source,targets,'LOCAL_RTX_3050_TI_FALLBACK')


def cloud():
    targets=outputs()
    if all((p/'training_summary.json').exists() for p in targets.values()):print('B0_ALREADY_TRAINED');return
    pre=json.loads((B0_PREFLIGHT/'preflight.json').read_text(encoding='utf-8'))
    if pre['status']!='PASSED' or sha(STAGE/'upload/b0_inputs.zip')!=pre['payload_sha256']:raise ValueError('Unvalidated B0 bundle')
    ref=ready_dataset(STAGE/'upload','dacn-e4-b0-camera-safe-data-v003','DACN E4 B0 camera safe data v003')
    folder=STAGE/'kernel';folder.mkdir(exist_ok=True)
    source='''import os,sys,subprocess,zipfile,shutil,json
from pathlib import Path
os.environ['YOLO_VERBOSE']='False';os.environ['YOLO_CONFIG_DIR']='/tmp/e4_b0_settings'
work=Path('/tmp/e4_b0_inputs');work.mkdir(exist_ok=False)
files=list(Path('/kaggle/input').rglob('b0_inputs.zip'))
if len(files)==1:
    with zipfile.ZipFile(files[0]) as z:z.extractall(work)
else:
    manifests=list(Path('/kaggle/input').rglob('images_manifest.json'))
    if len(manifests)!=1:raise RuntimeError('Missing matched B0 data')
    base=manifests[0].parent.parent;shutil.copytree(base/'dataset',work/'dataset');shutil.copytree(base/'code',work/'code')
with Path('/kaggle/working/bootstrap.log').open('w') as log:
    subprocess.run([sys.executable,'-m','pip','install','-q','-r',str(work/'code/e4a_requirements.txt')],stdout=log,stderr=subprocess.STDOUT,check=True)
import torch
if not torch.cuda.is_available():raise RuntimeError('Requested GPU image has no CUDA; no CPU train fallback inside Kaggle')
for i,arm in enumerate(['control','hardneg']):
    extra=[]
    if arm=='hardneg':
        sys.path.insert(0,str(work/'code'))
        from src.e4_b0_mining import mine
        selected=mine(work/'dataset',Path('/kaggle/working/control/best.pt'),Path('/kaggle/working/control/training_summary.json'),work/'dataset/clean_teacher_manifest.json',device='0')
        Path('/kaggle/working/mining_summary.json').write_text(json.dumps(selected,indent=2))
        extra=['--manifest',str(work/'dataset/clean_teacher_manifest.json')]
    device='0';log=Path('/kaggle/working',arm+'.log').open('w')
    cmd=[sys.executable,'-X','utf8','-u','-B',str(work/'code/scripts/kaggle_e4_b0_worker.py'),
         '--data-root',str(work/'dataset'),'--out-dir','/kaggle/working/'+arm,'--arm',arm,'--device',device,*extra]
    child=subprocess.Popen(cmd,cwd=work,stdout=log,stderr=subprocess.STDOUT);rc=child.wait();log.close()
    if rc:raise RuntimeError('B0 arm failed; preserve model/logs')
print('MATCHED_B0_TRAINING_COMPLETE')
'''
    nb=dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=[source])],
        metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=4)
    (folder/'run.ipynb').write_text(json.dumps(nb,indent=2),encoding='utf-8')
    kernel='laqun0211/dacn-e4-b0-camera-safe-v003'
    (folder/'kernel-metadata.json').write_text(json.dumps(dict(id=kernel,title='DACN E4 B0 camera safe v003',code_file='run.ipynb',
        kernel_type='notebook',language='python',is_private=True,enable_gpu=True,enable_internet=True,dataset_sources=[ref]),indent=2),encoding='utf-8')
    receipt=STAGE/'submission_receipt.json'
    if not receipt.exists():
        checked=_run_kaggle(['kernels','push','-p',str(folder),'--no-run'],check=False)
        if checked.returncode or 'not valid dataset sources' in checked.stdout.lower():raise RuntimeError('B0 attachment preflight failed before execution: '+checked.stdout)
        # Actual free-session ceiling is enforced by Kaggle; confirmed rejections are not accepted runs.
        result=subprocess.run([str(ROOT/'.venv-kaggle/Scripts/python.exe'),'-X','utf8','-B',str(ROOT/'scripts/kaggle_manager.py'),
            'submit-explicit-gpu','--kernel-dir',str(folder)],capture_output=True,text=True,encoding='utf-8',errors='replace')
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
        write_new(receipt,dict(kernel=kernel,stdout=result.stdout,stderr=result.stderr))
    while True:
        state=_run_kaggle(['kernels','status',kernel],check=False)
        if state.returncode:time.sleep(30);continue
        if 'complete' in state.stdout.lower():break
        if 'error' in state.stdout.lower():raise RuntimeError('Kaggle B0 failed: '+state.stdout)
        time.sleep(45)
    download=STAGE/'download'
    _run_kaggle(['kernels','output',kernel,'-p',str(download),'--file-pattern',r'(best\.pt|last\.pt|results\.csv|epochs\.jsonl|training_summary\.json|mining_summary\.json|\.log)$','-q'])
    paths=list(download.rglob('training_summary.json'))
    if len(paths)!=2:raise RuntimeError('Missing matched B0 arm output')
    source=paths[0].parent.parent;finalize(source,targets,'KAGGLE_T4_MATCHED_CLEAN_TEACHER_SEQUENTIAL_ARMS')

def guarded_training(platform):
    if platform=='local':
        local()  # Reject before inspecting/removing locks or allocating outputs.
    import psutil
    lock=STAGE/'training.lock'
    def live(info):
        try:
            proc=psutil.Process(info['pid']);return proc.is_running() and abs(proc.create_time()-info['created'])<1
        except psutil.NoSuchProcess:return False
    if lock.exists():
        previous=json.loads(lock.read_text(encoding='utf-8'))
        if live(previous):
            print('WAITING_EXISTING_B0_TRAINING',previous['pid'],flush=True)
            while live(previous):time.sleep(15)
            if all((ROOT/'outputs/baselines/01_b0_image_detection'/version/'training_summary.json').exists() for version in VERSIONS.values()):
                print('EXISTING_B0_TRAINING_COMPLETED',flush=True);return
            raise RuntimeError('Existing B0 training stopped without both completed summaries; preserve checkpoints/logs and inspect before retry')
        lock.unlink()
    with lock.open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),created=psutil.Process().create_time(),platform=platform),f)
    try:local() if platform=='local' else cloud()
    finally:
        if lock.exists() and json.loads(lock.read_text())['pid']==os.getpid():lock.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--platform',choices=['local','kaggle','prepare-cloud'],required=True);a=p.parse_args()
    if a.platform=='prepare-cloud':print(ready_dataset(STAGE/'upload','dacn-e4-b0-camera-safe-data-v003','DACN E4 B0 camera safe data v003'))
    else:guarded_training(a.platform)
