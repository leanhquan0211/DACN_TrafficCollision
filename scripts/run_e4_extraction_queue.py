"""Resumable, free-only E4 GPU queue. State/staging/locks stay in LOCALAPPDATA."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha,log
from scripts.kaggle_manager import _run_kaggle

VERSION='v040_e4_shared_extraction'
RUNTIME=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution'/VERSION
OUT=ROOT/'outputs/system_evidence'/VERSION
PLAN=ROOT/'outputs/data_audits/v039_e4_corrected_data_plan'
OWNER='laqun0211'


def save_state(state):
    state['heartbeat_at']=time.time()
    p=RUNTIME/'execution_status.json';tmp=p.with_suffix('.tmp')
    for n in range(6):
        try:
            tmp.write_text(json.dumps(state,indent=2),encoding='utf-8');os.replace(tmp,p);return
        except PermissionError:
            if n==5:raise
            time.sleep(.3*(n+1))


def ready_dataset(folder,slug,title):
    ref=OWNER+'/'+slug;receipt=folder/'upload_receipt.json'
    if not(folder/'dataset-metadata.json').exists():write_new(folder/'dataset-metadata.json',dict(id=ref,title=title,licenses=[dict(name='other')]))
    if not receipt.exists():
        # Payload folder excludes receipts/runtime, so a retry cannot export state.
        state=_run_kaggle(['datasets','status',ref],check=False)
        if state.returncode:
            p=_run_kaggle(['datasets','create','-p',str(folder)],check=False)
            # Receipt is outside the upload folder, to avoid accidental future uploads.
            write_new(folder.parent/(slug+'_upload_receipt.json'),dict(ref=ref,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
            if p.returncode:raise RuntimeError('Dataset create failed/uncertain: '+(p.stdout+p.stderr)[-1200:])
        write_new(receipt,dict(ref=ref,acknowledged=True))
    for _ in range(40):
        state=_run_kaggle(['datasets','status',ref],check=False)
        if state.returncode==0 and state.stdout.strip().lower()=='ready':return ref
        time.sleep(15)
    raise RuntimeError('Dataset readiness wait expired: '+ref)


def notebook_source():
    return '''import os,sys,subprocess,shutil,json,zipfile,hashlib,time
from pathlib import Path
os.environ['YOLO_CONFIG_DIR']='/tmp/e4_yolo';os.environ['MPLCONFIGDIR']='/tmp/e4_mpl'
work=Path('/tmp/e4_runtime');work.mkdir(exist_ok=False)
def unpack(name,expected):
    archives=list(Path('/kaggle/input').rglob(name))
    if len(archives)==1:
        with zipfile.ZipFile(archives[0]) as z:z.extractall(work)
    else:
        candidates=list(Path('/kaggle/input').rglob(expected))
        if len(candidates)!=1:raise RuntimeError('Cannot resolve '+name)
        base=candidates[0].parents[2] if expected=='kaggle_e4_extract_worker.py' else candidates[0].parent
        if expected=='kaggle_e4_extract_worker.py':shutil.copytree(base/'code',work/'code') if (base/'code').exists() else shutil.copytree(candidates[0].parents[1],work/'code')
        else:
            for p in base.iterdir():
                if p.is_dir():shutil.copytree(p,work/p.name)
                elif p.name=='manifest.json':shutil.copy2(p,work/p.name)
unpack('code.zip','kaggle_e4_extract_worker.py');unpack('media.zip','manifest.json')
export=Path('/kaggle/working')
with (export/'bootstrap.log').open('w') as log:
    subprocess.run([sys.executable,'-m','pip','install','-q','-r',str(work/'code/e4a_requirements.txt')],stdout=log,stderr=subprocess.STDOUT,check=True)
import torch
manifest=json.loads((work/'manifest.json').read_text());n=min(2,max(1,torch.cuda.device_count()))
parts=[[] for _ in range(n)];loads=[0]*n
for item in sorted(manifest['videos'],key=lambda x:-x['frames']):
    i=min(range(n),key=lambda j:loads[j]);parts[i].append(item);loads[i]+=item['frames']
started=time.monotonic();children=[]
for i,items in enumerate(parts):
    sub={**manifest,'videos':items};mp=work/f'manifest_gpu{i}.json';mp.write_text(json.dumps(sub))
    dest=work/f'cache_gpu{i}';log=(export/f'worker_gpu{i}.log').open('w')
    cmd=[sys.executable,'-X','utf8','-u','-B',str(work/'code/scripts/kaggle_e4_extract_worker.py'),
         '--manifest',str(mp),'--media-roots',str(work/'media'),'--out-dir',str(dest),'--device',str(i)]
    children.append((subprocess.Popen(cmd,cwd=work,stdout=log,stderr=subprocess.STDOUT),log,dest))
for p,log,d in children:
    rc=p.wait();log.close()
    if rc:raise RuntimeError('GPU worker failed; see logs')
summaries=[json.loads((d/'extraction_summary.json').read_text()) for _,_,d in children]
summary={**summaries[0],'manifest_sha256':hashlib.sha256((work/'manifest.json').read_bytes()).hexdigest(),
    'videos':[v for s in summaries for v in s['videos']],'errors':[e for s in summaries for e in s['errors']],
    'elapsed_s':round(time.monotonic()-started,3),'gpu_devices':[s.get('gpu') for s in summaries]}
cache=export/'cache';cache.mkdir()
for _,_,d in children:
    for p in d.glob('*.jsonl.gz'):shutil.copy2(p,cache/p.name)
(cache/'extraction_summary.json').write_text(json.dumps(summary,indent=2))
print('COMPLETE',manifest['batch_id'],len(summary['videos']),sum(v['frames'] for v in summary['videos']))
'''


def prepare_job(batch,code_ref):
    bid=batch['batch_id'];job=RUNTIME/'jobs'/bid;job.mkdir(parents=True,exist_ok=True)
    media=job/'upload';media.mkdir(exist_ok=True)
    manifest={**batch,'b0_weights_sha256':sha(RUNTIME/'code/app_best.pt'),'rejection_detail_limit':128}
    cache_sources=json.loads((PLAN/'cache_sources.json').read_text())
    archive=media/'media.zip'
    if not archive.exists():
        with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
            for item in manifest['videos']:
                src=ROOT/item['rel_path']
                if sha(src)!=item['media_sha256']:raise ValueError('Media fingerprint changed')
                z.write(src,'media/'+src.name)
                if manifest['include_b0'] and item['video_id'] in cache_sources:
                    cached=ROOT/cache_sources[item['video_id']];temp=job/(item['video_id']+'.jsonl.gz')
                    with cached.open('rb') as fi,gzip.open(temp,'wb') as fo:shutil.copyfileobj(fi,fo)
                    rel='caches/'+temp.name;z.write(temp,rel);item['prior_cache_file']=rel
                # Held-out labels stay local; extraction consumes only media/role.
                if item['mode']=='unlabeled':
                    item.pop('accident_frame',None);item.pop('author_bbox_norm',None)
            z.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
        write_new(job/'manifest.json',manifest)
    else:manifest=json.loads((job/'manifest.json').read_text())
    slug='dacn-e4-v040-'+bid.replace('_','-')
    ref=ready_dataset(media,slug,'DACN E4 '+bid.replace('_',' ')+' v040')
    kernel=job/'kernel';kernel.mkdir(exist_ok=True)
    nb=dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=[notebook_source()])],
        metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=4)
    (kernel/'run.ipynb').write_text(json.dumps(nb,indent=2),encoding='utf-8')
    kernel_slug='dacn-e4-'+bid.replace('_','-')+'-v040'
    kid=OWNER+'/'+kernel_slug
    meta=dict(id=kid,title='DACN E4 '+bid.replace('_',' ')+' v040',code_file='run.ipynb',language='python',kernel_type='notebook',
        is_private=True,enable_gpu=True,enable_internet=True,dataset_sources=[code_ref,ref])
    (kernel/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    return dict(batch_id=bid,kernel=kid,kernel_dir=str(kernel),manifest_path=str(job/'manifest.json'),status='PREPARED')


def push(job):
    folder=Path(job['kernel_dir']);receipt=folder.parent/'push_receipt.json'
    if receipt.exists():
        p=json.loads(receipt.read_text())
        if p['returncode']==0 and 'not valid dataset sources' not in p['stdout'].lower():return True
        raise RuntimeError('Existing push failure/uncertainty; inspect before retry')
    # Save without execution first, so dataset attachment can be verified for free.
    check=_run_kaggle(['kernels','push','-p',str(folder),'--no-run'],check=False)
    if check.returncode or 'not valid dataset sources' in check.stdout.lower():raise RuntimeError('Input attachment preflight failed: '+check.stdout)
    p=subprocess.run([str(ROOT/'.venv-kaggle/Scripts/python.exe'),'-X','utf8','-B',
        str(ROOT/'scripts/kaggle_manager.py'),'submit-explicit-gpu','--kernel-dir',str(folder)],capture_output=True,text=True,encoding='utf-8',errors='replace')
    message=(p.stdout+p.stderr).lower()
    if p.returncode and ('maximum batch gpu' in message or 'session count' in message):
        job['slot_rejections']=job.get('slot_rejections',0)+1
        write_new(folder.parent/f'slot_rejection_{job["slot_rejections"]:02d}.json',dict(stdout=p.stdout,stderr=p.stderr))
        if job['slot_rejections']>=20:raise RuntimeError('GPU session wait exhausted; no paid fallback')
        return False
    write_new(receipt,dict(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr))
    if p.returncode or 'not valid dataset sources' in p.stdout.lower():
        msg=p.stdout+p.stderr
        if 'quota' in msg.lower():raise RuntimeError('FREE_GPU_QUOTA_EXHAUSTED: '+msg[-1200:])
        raise RuntimeError('Kernel push failed/uncertain: '+msg[-1200:])
    return True


def verify(job):
    stage=Path(job['kernel_dir']).parent/'download'
    _run_kaggle(['kernels','output',job['kernel'],'-p',str(stage),'--file-pattern',r'(extraction_summary\.json|\.jsonl\.gz|\.log)$','-q'])
    paths=list(stage.rglob('extraction_summary.json'))
    if len(paths)!=1:raise RuntimeError('Missing summary')
    summary=json.loads(paths[0].read_text());manifest=json.loads(Path(job['manifest_path']).read_text())
    if summary['errors'] or summary['manifest_sha256']!=sha(Path(job['manifest_path'])):raise RuntimeError('Failed/wrong batch')
    expected={v['video_id']:v for v in manifest['videos']}
    if {v['video_id'] for v in summary['videos']}!=set(expected):raise RuntimeError('Incomplete batch')
    for value in summary['videos']:
        files=list(stage.rglob(value['video_id']+'.jsonl.gz'))
        if len(files)!=1 or sha(files[0])!=value['cache_sha256']:raise RuntimeError('Cache SHA mismatch')
        if value['media_sha256']!=expected[value['video_id']]['media_sha256']:raise RuntimeError('Media SHA mismatch')
        prev=-1.;count=0
        with gzip.open(files[0],'rt',encoding='utf-8') as f:
            for line in f:
                row=json.loads(line)
                if row['frame_index']!=count or row['timestamp_s']<=prev:raise RuntimeError('Noncausal/discontinuous cache')
                if manifest['include_b0'] and not{'B0','B1'}<=row.keys():raise RuntimeError('Missing appearance cache')
                prev=row['timestamp_s'];count+=1
        if count!=value['frames']:raise RuntimeError('Frame count mismatch')
    target=OUT/'batches'/job['batch_id']
    if target.exists():
        marker=target/'verified_summary.json'
        if marker.is_file() and json.loads(marker.read_text())['videos']==len(expected):return str(target.relative_to(ROOT).as_posix())
        raise FileExistsError('Partial finalization needs inspection; never overwrite')
    target.mkdir(parents=True)
    for p in stage.rglob('*'):
        if p.is_file():
            dest=target/p.relative_to(stage);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    write_new(target/'verified_summary.json',dict(status='VERIFIED',kernel=job['kernel'],videos=len(expected),frames=sum(v['frames'] for v in summary['videos']),gpus=summary.get('gpu_devices')))
    return str(target.relative_to(ROOT).as_posix())


def initialize():
    if json.loads((OUT/'preflight.json').read_text())['status']!='PASSED':raise RuntimeError('Preflight gate not passed')
    code_upload=RUNTIME/'code_upload';code_upload.mkdir(exist_ok=True)
    archive=code_upload/'code.zip'
    if not archive.exists():
        expected=json.loads((OUT/'bundle_hashes.json').read_text())
        with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
            for rel,value in expected.items():
                p=RUNTIME/'code'/rel
                if sha(p)!=value:raise RuntimeError('Bundle changed after smoke')
                z.write(p,'code/'+rel)
    code_ref=ready_dataset(code_upload,'dacn-e4-code-v040','DACN E4 Shared Cache Code v040')
    pilot=json.loads((ROOT/'outputs/system_evidence/v038_e4a_extraction_pilot/pilot_manifest.json').read_text())
    for item in pilot['videos']:
        item['role']='development_smoke'
        # Metadata authors sometimes omit a terminal frame; use decoded local smoke counts.
        local=json.loads((OUT/'local_shared_smoke_summary.json').read_text())
        item['frames']=next(x['frames'] for x in local['videos'] if x['video_id']==item['video_id'])
    pilot.update(batch_id='pilot',include_b0=True)
    batches=json.loads((PLAN/'extraction_batches.json').read_text())['batches']
    # Validation gets shared B0+B2 in its own pass, not duplicate B2 extraction.
    val_ids={x['video_id'] for x in json.loads((PLAN/'validation.json').read_text())['videos']}
    for b in batches:
        if b['batch_id'].startswith('e4a_extract'):
            b['videos']=[x for x in b['videos'] if x['video_id'] not in val_ids]
            b['frames']=sum(x['frames'] for x in b['videos']);b['bytes']=sum(x['size_bytes'] for x in b['videos'])
    ordered=[b for b in batches if b['batch_id'].startswith(('e4a_extract','e4_validation_shared'))]+[b for b in batches if b['batch_id'].startswith(('e4_new_test','e4_cohort_c'))]
    return dict(status='RUNNING',code_ref=code_ref,jobs=[prepare_job(pilot,code_ref)],pending=ordered,pilot_verified=False)


def main():
    RUNTIME.mkdir(parents=True,exist_ok=True);lock=RUNTIME/'orchestrator.lock'
    with lock.open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),started=time.time()),f)
    try:
        path=RUNTIME/'execution_status.json';state=json.loads(path.read_text()) if path.exists() else initialize()
        if state.get('status')=='BLOCKED':state=state.get('previous_state') or initialize()
        if state.get('status')=='COMPLETE':print('ALREADY_COMPLETE',flush=True);return
        while True:
            claims_path=RUNTIME/'local_claims.json'
            if claims_path.exists():
                claims=json.loads(claims_path.read_text(encoding='utf-8'))['batches']
                local_ids={b['batch_id'] for b in claims}
                state['pending']=[b for b in state['pending'] if b['batch_id'] not in local_ids]
                for batch in claims:
                    found=next((j for j in state['jobs'] if j['batch_id']==batch['batch_id']),None)
                    if found is None:
                        found=dict(batch_id=batch['batch_id'],status='LOCAL_RUNNING',platform='LOCAL_GPU');state['jobs'].append(found)
                    marker=OUT/'batches'/batch['batch_id']/'verified_summary.json'
                    if marker.is_file():found.update(status='VERIFIED',output=str(marker.parent.relative_to(ROOT).as_posix()))
            for job in state['jobs']:
                if job['status'] not in ['SUBMITTED','RUNNING']:continue
                p=_run_kaggle(['kernels','status',job['kernel']],check=False)
                if p.returncode:continue
                low=p.stdout.lower()
                if 'complete' in low:
                    job['output']=verify(job);job['status']='VERIFIED'
                    log(ROOT,f'Kaggle {job["batch_id"]} VERIFIED, kết quả tại {job["output"]}.')
                    if job['batch_id']=='pilot':state['pilot_verified']=True
                elif 'error' in low:raise RuntimeError('Kernel failed: '+job['kernel']+' '+p.stdout)
                elif 'running' in low:job['status']='RUNNING'
            active=sum(j['status'] in ['SUBMITTED','RUNNING'] for j in state['jobs'])
            old=_run_kaggle(['kernels','status','laqun0211/dacn-e4a-pilot-v038'],check=False)
            old_active=int(old.returncode==0 and any(x in old.stdout.lower() for x in ['queued','running']))
            for prepared in state['jobs']:
                if prepared['status']=='PREPARED' and active+old_active<2:
                    if push(prepared):prepared['status']='SUBMITTED';active+=1
                    else:break
            while state['pilot_verified'] and state['pending'] and active+old_active<2 and not any(j['status']=='PREPARED' for j in state['jobs']):
                batch=state['pending'].pop(0)
                if not batch['videos']:continue
                ownership=RUNTIME/'ownership'/(batch['batch_id']+'.json');ownership.parent.mkdir(exist_ok=True)
                try:write_new(ownership,dict(owner='kaggle',batch_id=batch['batch_id']))
                except FileExistsError:
                    if json.loads(ownership.read_text(encoding='utf-8'))['owner']=='local':continue
                job=prepare_job(batch,state['code_ref']);state['jobs'].append(job);save_state(state)
                if not push(job):break
                job['status']='SUBMITTED';active+=1
                log(ROOT,'Submit T4 miễn phí '+job['batch_id']+f'; {len(batch["videos"])} video, {batch["frames"]} frame; tổng session đang tính cả pilot cũ <=2.')
            save_state(state)
            if state['pilot_verified'] and not state['pending'] and all(j['status']=='VERIFIED' for j in state['jobs']):
                state['status']='COMPLETE';save_state(state)
                write_new(OUT/'extraction_completion.json',dict(status='COMPLETE',jobs=state['jobs']))
                log(ROOT,'Toàn bộ shared extraction E4 đã VERIFIED; có thể dựng release/train và khóa validation trước Final.');return
            time.sleep(30)
    except Exception as exc:
        try:save_state(dict(status='BLOCKED',error=str(exc),previous_state=locals().get('state')))
        finally:log(ROOT,'Extraction queue dừng sạch: '+str(exc)+'. State/staging giữ tại LOCALAPPDATA; không tự chuyển dịch vụ trả phí.')
        raise
    finally:
        if lock.exists() and json.loads(lock.read_text()).get('pid')==os.getpid():lock.unlink()


if __name__=='__main__':main()
