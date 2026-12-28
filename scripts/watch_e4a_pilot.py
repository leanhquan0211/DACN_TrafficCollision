"""Bounded one-shot supervisor for the explicitly requested current E4a pilot only."""
from __future__ import annotations
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.storage_paths import output_path

STAGE=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/v038_e4a_extraction_pilot'
KERNEL='laqun0211/dacn-e4a-pilot-v038'


def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).isoformat()


def state(value):
    value={**value,'updated_at':now(),'pid':os.getpid(),'scope':'current four-video pilot only; no bulk/train/tuning/final'}
    path=STAGE/'watch_status.json';tmp=STAGE/'watch_status.tmp'
    for attempt in range(5):
        try:
            tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');os.replace(tmp,path);return
        except PermissionError:
            if attempt==4:raise
            time.sleep(.2*(attempt+1))


def command(args,timeout=60):
    p=subprocess.run(args,cwd=ROOT,capture_output=True,timeout=timeout)
    return p.returncode,(p.stdout+p.stderr).decode('utf-8',errors='replace')


def finish(status,detail):
    state(dict(status=status,detail=detail))
    out=output_path(ROOT,'system_evidence','v038_e4a_extraction_pilot')
    with (out/'pilot_watch_result.json').open('x',encoding='utf-8') as f:
        json.dump(dict(status=status,detail=detail,finished_at=now()),f,indent=2)
    note=f'\n- **{now()} — giám sát pilot độc lập:** {status}. {detail}. Tiến trình này chỉ xử lý pilot, không điều khiển bulk extraction/train/tuning/Final. Runtime/log ở `%LOCALAPPDATA%/DACN_E4_execution/v038_e4a_extraction_pilot`.\n'
    for attempt in range(5):
        try:
            with (ROOT/'WORKLOG.md').open('a',encoding='utf-8') as f:f.write(note)
            break
        except PermissionError:
            if attempt==4:raise
            time.sleep(attempt+1)


def main():
    lock=STAGE/'watcher.lock'
    with lock.open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),started_at=now()),f)
    start=time.monotonic();network_errors=0
    try:
        while time.monotonic()-start<45*60:
            try:
                rc,txt=command([str(ROOT/'.venv-kaggle/Scripts/python.exe'),'-X','utf8','-m','kaggle','kernels','status',KERNEL],45)
            except subprocess.TimeoutExpired:
                rc,txt=1,'Kaggle status request timed out'
            with (STAGE/'watcher.log').open('a',encoding='utf-8') as f:f.write(now()+' '+txt.strip()+'\n')
            if rc:
                network_errors+=1;state(dict(status='STATUS_RETRY',errors=network_errors,detail=txt[-1200:]))
                if network_errors>=5:finish('STATUS_UNAVAILABLE',txt[-1200:]);return
            else:
                network_errors=0;lower=txt.lower()
                if 'kernelworkerstatus.complete' in lower:
                    rc,detail=command([sys.executable,'-X','utf8','-B','scripts/verify_e4a_pilot_output.py'],240)
                    if rc:finish('OUTPUT_VERIFICATION_FAILED',detail[-2000:]);return
                    out=output_path(ROOT,'system_evidence','v038_e4a_extraction_pilot')
                    result=json.loads((out/'kaggle_pilot_verification.json').read_text())
                    finish('PILOT_VERIFIED_COMPLETE',f'{len(result["videos"])}/4 videos, {result["frames"]} frames, schema/SHA/PTS kiểm đạt; parity chi tiết tại v038_e4a_extraction_pilot/kaggle_pilot_verification.json');return
                if 'kernelworkerstatus.error' in lower:
                    if not(STAGE/'repair_intent.json').exists():
                        rc,detail=command([sys.executable,'-X','utf8','-B','scripts/repair_e4a_pilot_input.py'],120)
                        if rc:finish('PILOT_REPAIR_FAILED',detail[-2000:]);return
                        state(dict(status='INPUT_REPAIR_SUBMITTED',detail=detail[-1200:]))
                    else:
                        finish('PILOT_KERNEL_ERROR_AFTER_REPAIR',txt.strip());return
                elif 'kernelworkerstatus.cancel' in lower:
                    finish('PILOT_CANCELLED_EXTERNALLY',txt.strip());return
                else:state(dict(status='WAITING_KAGGLE',detail=txt.strip()))
            time.sleep(25)
        finish('PILOT_WAIT_BUDGET_EXPIRED','45 phút theo dõi đã hết; giữ task Kaggle nguyên trạng, không hủy hoặc push lại')
    except Exception as exc:
        state(dict(status='WATCHER_ERROR',detail=str(exc)));raise
    finally:
        # Only delete our known runtime lock, never a project artifact.
        if lock.exists() and json.loads(lock.read_text()).get('pid')==os.getpid():lock.unlink()


if __name__=='__main__':main()
