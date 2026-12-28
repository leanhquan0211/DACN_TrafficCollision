"""One-shot end-to-end E4 pipeline using verified caches and explicit source/selection locks."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import log
from src.e4_active_scope import PLAN,FINAL,EXTRACT,TEMPORAL_RELEASE,E4A_VERSION,VALIDATION,B0_STAGE,B0_VERSIONS,CONTEXT_CACHE

RUNTIME=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution'


def status(phase,**extra):
    value=dict(phase=phase,pid=os.getpid(),heartbeat=time.time(),**extra)
    path=RUNTIME/'pipeline_status.json';tmp=path.with_suffix('.tmp')
    for n in range(6):
        try:tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');os.replace(tmp,path);return
        except PermissionError:
            if n==5:raise
            time.sleep(.2*(n+1))


def run_stage(name,script,*args):
    log(ROOT,'Bắt đầu '+name+'; dữ liệu/test/selector giữ các chốt nguồn đã ghi.');status(name)
    file=RUNTIME/(name.lower()+'.log')
    with file.open('ab') as stream:
        child=subprocess.Popen([sys.executable,'-X','utf8','-u','-B',str(ROOT/'scripts'/script),*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        while child.poll() is None:status(name,child_pid=child.pid,log=str(file));time.sleep(10)
    if child.returncode:
        tail=file.read_text(encoding='utf-8',errors='replace')[-2500:]
        raise RuntimeError(name+' failed: '+tail)
    log(ROOT,'Hoàn tất '+name+'. Log thực tế ở LOCALAPPDATA/'+file.name+'.')


def local_worker_live():
    path=RUNTIME/'v040_e4_shared_extraction/local_worker.lock'
    if not path.exists():return False
    info=json.loads(path.read_text(encoding='utf-8'))
    try:p=psutil.Process(info['pid']);return p.is_running() and abs(p.create_time()-info.get('created',p.create_time()))<1
    except psutil.NoSuchProcess:return False


def extraction_ready(trainval_only=False):
    batches=json.loads((PLAN/'extraction_batches.json').read_text(encoding='utf-8'))['batches']
    required=[b['batch_id'] for b in batches if not trainval_only or b['batch_id'].startswith(('e4a_extract','e4_validation_shared'))]
    return [bid for bid in required if not(EXTRACT/'batches'/bid/'verified_summary.json').exists()]


def ensure_local_worker():
    if not local_worker_live():
        path=RUNTIME/'local_cache_supervisor.log'
        with path.open('ab') as stream:
            child=subprocess.Popen([sys.executable,'-X','utf8','-u','-B',str(ROOT/'scripts/run_e4_local_claims.py')],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        time.sleep(3)
        if child.poll() is not None and child.returncode:
            raise RuntimeError('Local cache supervisor failed: '+path.read_text(encoding='utf-8',errors='replace')[-1500:])

def context_missing(validation_only=False):
    batches=json.loads((CONTEXT_CACHE/'context_plan.json').read_text(encoding='utf-8'))['batches']
    return [b['batch_id'] for b in batches if (not validation_only or b['batch_id'].startswith('e4_validation_shared')) and not(CONTEXT_CACHE/'batches'/b['batch_id']/'verified_summary.json').exists()]

def ensure_context_worker():
    lock=RUNTIME/'runtime_context/context.lock';live=False
    if lock.exists():
        info=json.loads(lock.read_text(encoding='utf-8'))
        try:live=psutil.Process(info['pid']).is_running() and abs(psutil.Process(info['pid']).create_time()-info['created'])<1
        except psutil.NoSuchProcess:pass
    if live:return
    checkpoint=RUNTIME/'runtime_context/context_status.json'
    if checkpoint.exists() and json.loads(checkpoint.read_text(encoding='utf-8'))['phase']=='BLOCKED':raise RuntimeError('Context extractor blocked; preserve outputs and inspect '+str(checkpoint))
    with (RUNTIME/'runtime_context/context_supervisor.log').open('ab') as f:
        proc=subprocess.Popen([sys.executable,'-X','utf8','-u','-B',str(ROOT/'scripts/run_e4_context_queue.py')],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
    time.sleep(3)
    if proc.poll() is not None and proc.returncode:raise RuntimeError('Context extractor did not start')


def main():
    lock=RUNTIME/'pipeline.lock'
    if lock.exists():raise FileExistsError('Pipeline lock exists; inspect PID before resume')
    with lock.open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),created=psutil.Process().create_time()),f)
    try:
        while missing:=extraction_ready(True):
            status('EXTRACTING_TRAIN_VALIDATION',missing_batches=missing);ensure_local_worker();time.sleep(30)
        data=TEMPORAL_RELEASE/'release.json'
        if not data.exists():run_stage('BUILD_TEMPORAL_RELEASE','build_e4_temporal_release.py')
        t0=ROOT/'outputs/baselines/04_t0_mlp'/E4A_VERSION/'experiment.json'
        if not t0.exists():run_stage('TRAIN_TEMPORAL_3SEED_CONTROLS','train_e4_temporal.py')
        while missing:=context_missing(True):
            status('EXTRACTING_LOCKED_RUNTIME_VALIDATION',missing_batches=missing);ensure_context_worker();time.sleep(30)
        selected=VALIDATION/'selection_lock.json'
        if not selected.exists():run_stage('VALIDATION_FACTOR_SELECTION','evaluate_e4_factors.py','select')
        while missing:=context_missing(False):
            status('EXTRACTING_LOCKED_RUNTIME_TEST',missing_batches=missing);ensure_context_worker();time.sleep(30)
        # All test feature access stays below the immutable validation selection lock.
        while missing:=extraction_ready(False):
            status('EXTRACTING_LOCKED_TEST',missing_batches=missing);ensure_local_worker();time.sleep(30)
        if not(FINAL/'temporal_final_metrics.json').exists():run_stage('LOCKED_TEMPORAL_FINAL','evaluate_e4_factors.py','final')
        # CPU replay above overlaps remaining cache extraction; local GPU training begins only after that worker exits.
        while local_worker_live():status('WAITING_LOCAL_GPU_FOR_B0');time.sleep(15)
        trained=ROOT/'outputs/baselines/01_b0_image_detection'/B0_VERSIONS['hardneg']/'training_summary.json'
        if not trained.exists():
            from scripts.kaggle_manager import _run_kaggle
            accepted=B0_STAGE/'submission_receipt.json'
            probe=_run_kaggle(['kernels','status','laqun0211/dacn-e4-pilot-v040'],check=False)
            # Prefer the requested free T4 once a valid GPU pilot has actually completed.
            recovery=(B0_STAGE/('training_source_'+B0_VERSIONS['hardneg']+'.json')).exists()
            use_cloud=not recovery and (accepted.exists() or (probe.returncode==0 and 'complete' in probe.stdout.lower()))
            run_stage('B0_MATCHED_TRAINING','run_e4_b0_training.py','--platform','kaggle' if use_cloud else 'local')
        if not(FINAL/'b0_retrained_final_metrics.json').exists():run_stage('LOCKED_B0_FACTOR_FINAL','evaluate_e4_b0_retrained.py')
        if not(FINAL/'completion.json').exists():run_stage('FINAL_ERROR_ANALYSIS_AND_REPORT','finalize_e4_report.py')
        status('COMPLETE_WITH_DOCUMENTED_LOCAL_GPU_FALLBACK',completion=str(FINAL/'completion.json'))
        log(ROOT,'Chuỗi E4/source-control/B0 matched arms/Final đã hoàn tất và có completion.json; các số đo chỉ lấy từ kết quả thực chạy. Hai pilot cloud được báo trạng thái riêng, không giả nhận COMPLETE hoặc FPS T4.')
    except Exception as exc:
        status('BLOCKED',error=str(exc));log(ROOT,'Pipeline dừng tại lỗi thực tế, không đánh dấu hoàn tất: '+str(exc)[-2000:]);raise
    finally:
        if lock.exists() and json.loads(lock.read_text())['pid']==os.getpid():lock.unlink()


if __name__=='__main__':main()
