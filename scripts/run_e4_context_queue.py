"""One-shot verified runtime-context cache refresh; no fitting or appearance reruns."""
from pathlib import Path
import gzip,json,os,psutil,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_active_scope import CONTEXT_CACHE,CONTEXT_PREPARATION
from src.e4_artifacts import sha,write_new,log
RUNTIME=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/runtime_context'

def status(phase,**extra):
    p=RUNTIME/'context_status.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(phase=phase,pid=os.getpid(),heartbeat=time.time(),**extra),indent=2),encoding='utf-8');os.replace(tmp,p)

def main():
    preflight=json.loads((CONTEXT_PREPARATION/'preflight.json').read_text(encoding='utf-8'))
    if preflight['status']!='PASSED':raise ValueError('Context preflight not passed')
    code=RUNTIME/'code'
    for relative,digest in preflight['staged_files'].items():
        if sha(code/relative)!=digest:raise ValueError('Tested context bundle changed: '+relative)
    lock=RUNTIME/'context.lock'
    if lock.exists():
        info=json.loads(lock.read_text(encoding='utf-8'))
        try:live=psutil.Process(info['pid']).is_running() and abs(psutil.Process(info['pid']).create_time()-info['created'])<1
        except psutil.NoSuchProcess:live=False
        if live:raise RuntimeError('Context extraction is already active')
        lock.unlink()
    with lock.open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),created=psutil.Process().create_time()),f)
    try:
        batches=json.loads((CONTEXT_CACHE/'context_plan.json').read_text(encoding='utf-8'))['batches']
        for batch in batches:
            bid=batch['batch_id'];target=CONTEXT_CACHE/'batches'/bid
            if (target/'verified_summary.json').exists():continue
            stage=RUNTIME/'batches'/bid;stage.mkdir(parents=True,exist_ok=True)
            manifest=stage/'manifest.json'
            if not manifest.exists():write_new(manifest,batch)
            elif json.loads(manifest.read_text(encoding='utf-8'))!=batch:raise ValueError('Context manifest changed')
            output=stage/'cache';stream=stage/'worker.log'
            if not(output/'extraction_summary.json').exists():
                with stream.open('xb') as f:
                    env={**os.environ,'YOLO_CONFIG_DIR':str(RUNTIME/'yolo_settings'),'MPLCONFIGDIR':str(RUNTIME/'mpl')}
                    worker=subprocess.Popen([sys.executable,'-X','utf8','-u','-B',str(code/'scripts/kaggle_e4_context_worker.py'),
                        '--manifest',str(manifest),'--out-dir',str(output),'--device','0'],cwd=RUNTIME,env=env,stdout=f,stderr=subprocess.STDOUT)
                    while worker.poll() is None:status('EXTRACTING_CONTEXT',batch_id=bid,worker_pid=worker.pid,log=str(stream));time.sleep(10)
                if worker.returncode:raise RuntimeError('Context worker failed: '+stream.read_text(encoding='utf-8',errors='replace')[-1800:])
            report=json.loads((output/'extraction_summary.json').read_text(encoding='utf-8'))
            if report['errors'] or report['effective_context_coco_ids']!=[1,2,3,5,7] or report['manifest_sha256']!=sha(manifest):raise ValueError('Context summary invalid')
            if {x['video_id'] for x in report['videos']}!={x['video_id'] for x in batch['videos']}:raise ValueError('Context batch incomplete')
            frames=0
            for item in report['videos']:
                path=output/(item['video_id']+'.jsonl.gz')
                if sha(path)!=item['cache_sha256']:raise ValueError('Context cache SHA mismatch')
                count=0;previous=-1.
                with gzip.open(path,'rt',encoding='utf-8') as f:
                    for line in f:
                        row=json.loads(line)
                        if row['frame_index']!=count or row['timestamp_s']<=previous or not all(k in row for k in ['B0','B1','b2_details']):raise ValueError('Context cache schema/frame/PTS failure')
                        previous=row['timestamp_s'];count+=1
                if count!=item['frames']:raise ValueError('Context decoded frame mismatch')
                frames+=count
            target.mkdir(parents=True,exist_ok=False)
            for path in output.iterdir():shutil.copy2(path,target/path.name)
            shutil.copy2(stream,target/'worker.log')
            verified=dict(status='VERIFIED',effective_context_coco_ids=[1,2,3,5,7],videos=len(report['videos']),frames=frames,
                elapsed_s=report['elapsed_s'],platform=report['platform'],gpu=report['gpu'],appearance_reused_exactly=True)
            write_new(target/'verified_summary.json',verified);log(ROOT,'Runtime-context '+bid+' VERIFIED v051: '+json.dumps(verified)+'. B0 training/data/weights untouched; this restores historical detector class scope, not a new test-tuned factor.')
            print(bid+' VERIFIED',flush=True)
        status('COMPLETE');log(ROOT,'Context cache correction complete: all validation/C/new-test use historical effective context ids1,2,3,5,7; no appearance rerun, no label/model/parameter-grid changes.')
    except Exception as exc:status('BLOCKED',error=str(exc));log(ROOT,'Runtime-context queue stopped without completion: '+str(exc));raise
    finally:
        if lock.exists() and json.loads(lock.read_text())['pid']==os.getpid():lock.unlink()

if __name__=='__main__':main()
