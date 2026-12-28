"""Submit exactly one tested development-only E4a T4 pilot; no bulk dispatch."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.storage_paths import output_path
from scripts.kaggle_manager import _run_kaggle
from scripts.kaggle_extract_b2_batch import _sha256

VERSION='v038_e4a_extraction_pilot'
RUNTIME=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution'/VERSION
KERNEL='laqun0211/dacn-e4a-pilot-v038'
DATASET='laqun0211/dacn-e4a-pilot-v038-input'


def main():
    out=output_path(ROOT,'system_evidence',VERSION)
    receipt=out/'submission_receipt.json'
    if receipt.exists() or (RUNTIME/'submit_intent.json').exists():raise FileExistsError('Existing/uncertain submission; inspect status, never blindly resubmit')
    for n in ['preflight.json','local_smoke_summary.json','local_parity.json']:
        if not(out/n).is_file():raise RuntimeError(f'Missing preflight evidence {n}')
    parity=json.loads((out/'local_parity.json').read_text())
    if parity['status']!='PASSED' or not all(x['exact_frame_details_match'] for x in parity['videos']):raise RuntimeError('Parity gate failed')
    hashes=json.loads((out/'bundle_hashes.json').read_text())
    for p,digest in hashes.items():
        if _sha256(RUNTIME/'code'/p)!=digest:raise ValueError('Bundle changed after preflight: '+p)
    listing=_run_kaggle(['kernels','list','--mine','--page-size','100','--csv'])
    refs=[x['ref'] for x in csv.DictReader(io.StringIO(listing.stdout))]
    def status(ref):
        p=_run_kaggle(['kernels','status',ref],check=False)
        return dict(kernel=ref,returncode=p.returncode,text=(p.stdout+p.stderr).strip())
    with ThreadPoolExecutor(max_workers=4) as pool:statuses=list(pool.map(status,refs))
    active=[s for s in statuses if any(x in s['text'].lower() for x in ['running','queued'])]
    with (out/'kaggle_pre_submit_status.json').open('x',encoding='utf-8') as f:json.dump(statuses,f,indent=2)
    if len(active)>=2:raise RuntimeError('Free Kaggle session ceiling reached; no submit')
    # Kaggle itself enforces its two-session ceiling at push. Old deleted kernels
    # may not expose status; record that uncertainty and make only one push attempt.
    print('Known active:',len(active),'unavailable historical states:',sum(bool(s['returncode']) for s in statuses),flush=True)
    upload=RUNTIME/'upload';upload.mkdir()
    with zipfile.ZipFile(upload/'payload.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for folder in ['code','media']:
            for p in (RUNTIME/folder).rglob('*'):
                if p.is_file():z.write(p,p.relative_to(RUNTIME).as_posix())
    (upload/'dataset-metadata.json').write_text(json.dumps(dict(title='DACN E4a Pilot v038 Input',id=DATASET,
        licenses=[dict(name='other')]),indent=2),encoding='utf-8')
    res=_run_kaggle(['datasets','create','-p',str(upload)],check=False)
    with (out/'dataset_upload_receipt.json').open('x',encoding='utf-8') as f:
        json.dump(dict(dataset=DATASET,returncode=res.returncode,stdout=res.stdout,stderr=res.stderr,payload_sha256=_sha256(upload/'payload.zip')),f,indent=2)
    if res.returncode:raise RuntimeError('Dataset upload failed; inspect receipt before retry')
    # Creation acknowledgement is asynchronous: kernels push can silently omit
    # an input that is still processing, despite returning exit code zero.
    dataset_ready=False
    for _ in range(20):
        state=_run_kaggle(['datasets','status',DATASET],check=False)
        if state.returncode==0 and state.stdout.strip().lower()=='ready':
            dataset_ready=True;break
        time.sleep(10)
    if not dataset_ready:raise RuntimeError('Dataset not ready; no kernel pushed')
    kernel=RUNTIME/'kernel';kernel.mkdir()
    code='''import os, sys, shutil, subprocess, zipfile
from pathlib import Path
os.environ['YOLO_CONFIG_DIR']='/tmp/e4_yolo_settings'
work=Path('/tmp/e4a_pilot_v038');work.mkdir(exist_ok=False)
archives=list(Path('/kaggle/input').rglob('payload.zip'))
if len(archives)==1:
    with zipfile.ZipFile(archives[0]) as z:z.extractall(work)
else:
    manifests=list(Path('/kaggle/input').rglob('pilot_manifest.json'))
    if len(manifests)!=1:raise RuntimeError('Cannot resolve input payload')
    src=manifests[0].parent.parent
    shutil.copytree(src/'code',work/'code');shutil.copytree(src/'media',work/'media')
subprocess.run([sys.executable,'-m','pip','install','-q','-r',str(work/'code/e4a_requirements.txt')],check=True)
export=Path('/kaggle/working')
with (export/'e4a_pilot.log').open('w') as log:
    cmd=[sys.executable,'-X','utf8','-u','-B',str(work/'code/scripts/kaggle_e4_extract_worker.py'),
         '--manifest',str(work/'code/pilot_manifest.json'),'--media-roots',str(work/'media'),
         '--out-dir',str(export/'e4a_pilot'),'--device','0']
    proc=subprocess.run(cmd,cwd=work,stdout=log,stderr=subprocess.STDOUT)
if proc.returncode:raise RuntimeError('Worker failed; inspect e4a_pilot.log')
for p in export.rglob('*'):
    if p.is_file() and not(p.name.endswith(('.jsonl','.jsonl.gz','.log')) or p.name=='extraction_summary.json'):
        raise RuntimeError('Unexpected export file: '+str(p))
print('E4A_PILOT_COMPLETE', [str(p.relative_to(export)) for p in export.rglob('*') if p.is_file()])
'''
    nb=dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=[code])],
        metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=4)
    (kernel/'run.ipynb').write_text(json.dumps(nb,indent=2),encoding='utf-8')
    meta=dict(id=KERNEL,title='DACN E4a Pilot v038',code_file='run.ipynb',language='python',kernel_type='notebook',
        is_private=True,enable_gpu=True,enable_internet=True,dataset_sources=[DATASET])
    (kernel/'kernel-metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    intent=dict(kernel=KERNEL,dataset=DATASET,accelerator='NvidiaTeslaT4',
        status='SUBMIT_INTENT_NO_AUTOMATIC_RETRY',scope='4 development videos only; no train/tuning; full E4 blocked on governance clarification')
    with (RUNTIME/'submit_intent.json').open('x',encoding='utf-8') as f:json.dump(intent,f,indent=2)
    pushed=_run_kaggle(['kernels','push','-p',str(kernel),'--accelerator','NvidiaTeslaT4','-t','1800'],check=False)
    with receipt.open('x',encoding='utf-8') as f:
        json.dump({**intent,'status':'PUSH_RESPONSE_RECEIVED','returncode':pushed.returncode,'stdout':pushed.stdout,'stderr':pushed.stderr},f,indent=2)
    print(pushed.stdout,pushed.stderr,flush=True)
    if pushed.returncode:raise RuntimeError('Push rejected/uncertain; inspect receipt, do not repeat blindly')
    if 'not valid dataset sources' in pushed.stdout.lower():
        raise RuntimeError('Kernel accepted without required dataset; inspect terminal state before repair')


if __name__=='__main__':main()
