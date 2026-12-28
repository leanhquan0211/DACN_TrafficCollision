"""Monitor the single accepted free pilot; verify compact outputs without resubmission."""
from __future__ import annotations
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile
import psutil

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha,log
from scripts.kaggle_manager import _run_kaggle


def main():
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/kaggle_pilot_recovery_v056'
    evidence=ROOT/'outputs/system_evidence/v056_e4_kaggle_pilot_recovery'
    kernel='laqun0211/dacn-e4-pilot-v056'
    if (evidence/'gpu_verification.json').exists():print('GPU_PILOT_ALREADY_VERIFIED');return
    receipt=json.loads((evidence/'submission_receipt.json').read_text(encoding='utf-8'))
    if receipt['returncode']!=0:raise RuntimeError('No confirmed accepted pilot to monitor')
    lock=stage/'watcher.lock'
    if lock.exists():
        old=json.loads(lock.read_text(encoding='utf-8'))
        try:alive=abs(psutil.Process(old['pid']).create_time()-old['created'])<1
        except psutil.NoSuchProcess:alive=False
        if alive:raise RuntimeError('Pilot watcher already alive')
        lock.unlink()
    write_new(lock,dict(pid=os.getpid(),created=psutil.Process().create_time()))
    def state(value,**extra):
        path=stage/'watcher_status.json';tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(status=value,pid=os.getpid(),heartbeat=time.time(),**extra),indent=2),encoding='utf-8');os.replace(tmp,path)
    try:
        last=None
        while True:
            response=_run_kaggle(['kernels','status',kernel],check=False)
            if response.returncode:state('STATUS_READ_RETRY',message=response.stdout[-400:]);time.sleep(45);continue
            current=response.stdout.strip()
            state('POLLING',remote_status=current)
            if current!=last:
                log(ROOT,'Kaggle pilot recovery v056 remote: '+current+'; watcher chỉ đọc, không resubmit.');last=current
            if 'complete' in current.lower():break
            if 'error' in current.lower() or 'cancel' in current.lower():
                state('REMOTE_FAILED',remote_status=current)
                write_new(evidence/'gpu_failure.json',dict(kernel=kernel,status=current,claim_complete=False))
                return
            time.sleep(45)
        state('DOWNLOADING_COMPLETE_PILOT')
        download=stage/'gpu_download'
        _run_kaggle(['kernels','output',kernel,'-p',str(download),'--file-pattern',r'.*(\.jsonl\.gz|\.log|extraction_summary\.json)$','-q'])
        summaries=list(download.rglob('extraction_summary.json'))
        if len(summaries)!=1:raise ValueError('Missing unique GPU extraction summary')
        summary=json.loads(summaries[0].read_text(encoding='utf-8'))
        preflight=json.loads((evidence/'preflight.json').read_text(encoding='utf-8'))
        original=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/v040_e4_shared_extraction/jobs/pilot/upload/media.zip'
        with zipfile.ZipFile(original) as z:
            manifest=json.loads(z.read('manifest.json'))
            expected_plain={name:gzip.decompress(z.read(name)) for name in preflight['expected_plain_cache_sha256']}
        if summary['errors'] or summary['manifest_sha256']!=preflight['input_manifest_byte_sha256']:raise ValueError('GPU pilot failed/wrong actual archive manifest')
        for key in ['config_sha256','weights_sha256','b0_weights_sha256']:
            if summary[key]!=preflight['summary'][key]:raise ValueError('GPU changed frozen '+key)
        devices=summary.get('gpu_devices',[])
        if not devices or any('T4' not in name.upper() for name in devices):raise ValueError('No actual T4 device evidence')
        norm_files=list(download.rglob('input_normalization.log'))
        if len(norm_files)!=1:raise ValueError('Missing normalization evidence')
        normalization=json.loads(norm_files[0].read_text(encoding='utf-8'))
        if {x['path']:x['plain_sha256'] for x in normalization}!=preflight['expected_plain_cache_sha256']:raise ValueError('GPU plaintext inputs differ')
        seen={x['video_id']:x for x in summary['videos']};expected={x['video_id']:x for x in manifest['videos']}
        if set(seen)!=set(expected):raise ValueError('GPU pilot membership changed')
        checks=[];total=0
        for vid,item in expected.items():
            files=list(download.rglob(vid+'.jsonl.gz'))
            if len(files)!=1 or sha(files[0])!=seen[vid]['cache_sha256']:raise ValueError('GPU output checksum mismatch')
            with gzip.open(files[0],'rt',encoding='utf-8') as f:rows=[json.loads(x) for x in f]
            if len(rows)!=item['frames'] or seen[vid]['media_sha256']!=item['media_sha256']:raise ValueError('GPU frame/media mismatch')
            previous=-1.
            for frame,row in enumerate(rows):
                if row['frame_index']!=frame or row['timestamp_s']<=previous or not {'B0','B1','b2_details'}<=row.keys():raise ValueError('GPU schema/clock/frame failure')
                previous=row['timestamp_s']
            with gzip.open(stage/'cpu_smoke_attempt3_outputs'/(vid+'.jsonl.gz'),'rt',encoding='utf-8') as f:cpu=[json.loads(x) for x in f]
            legacy_equal=None
            if item.get('prior_cache_file'):
                prior=[json.loads(x) for x in expected_plain[item['prior_cache_file']].decode('utf-8').splitlines()]
                for row in prior:
                    row['b2_details'].setdefault('pair_rejections',[]);row['b2_details'].setdefault('pair_rejection_schema','legacy_cache_no_rejections')
                legacy_equal=all(a['b2_details']==b['b2_details'] and a['timestamp_s']==b['timestamp_s'] for a,b in zip(prior,rows))
                if len(prior)!=len(rows) or not legacy_equal:raise ValueError('Reused motion cache parity failed')
            checks.append(dict(video_id=vid,frames=len(rows),cache_sha256=sha(files[0]),legacy_motion_exact=legacy_equal,
                cpu_gpu_max_abs_timestamp_diff=max(abs(a['timestamp_s']-b['timestamp_s']) for a,b in zip(cpu,rows)),
                cpu_gpu_exact_motion_frames=sum(a['b2_details']==b['b2_details'] for a,b in zip(cpu,rows)),
                cpu_gpu_max_abs_B0_confidence_diff=max(abs(a['B0']['max_confidence']-b['B0']['max_confidence']) for a,b in zip(cpu,rows)),
                cpu_gpu_B1_gate_disagreement_frames=sum(a['B1']['kofn_on']!=b['B1']['kofn_on'] for a,b in zip(cpu,rows))))
            total+=len(rows)
        target=evidence/'gpu_outputs';target.mkdir(exist_ok=False)
        exported=[]
        for path in download.rglob('*'):
            if not path.is_file():continue
            if not(path.name.endswith('.jsonl.gz') or path.suffix=='.log' or path.name=='extraction_summary.json'):raise ValueError('Unexpected export type')
            out=target/path.relative_to(download);out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,out)
            exported.append(dict(path=out.relative_to(evidence).as_posix(),sha256=sha(out)))
        report=dict(status='COMPLETE_VERIFIED_INPUT_SCHEMA_AND_LEGACY_MOTION_PARITY',kernel=kernel,
            notebook_version=json.loads(receipt['stdout'])['version'],actual_gpu_devices=devices,videos=4,frames=total,
            manifest_sha256=summary['manifest_sha256'],normalization=normalization,parity_checks=checks,exported_files=exported,
            cross_device_limit='CPU/T4 numeric and detector/tracker differences are measured here, not asserted bitwise equal. Exact parity is required for the two reused immutable motion caches. No GPU pilot cache replaces the completed authoritative local extraction or final evaluation.',
            no_bulk_resubmission=True,no_training_rerun=True)
        if total!=1363:raise ValueError('Incomplete pilot total')
        write_new(evidence/'gpu_verification.json',report);state('COMPLETE_VERIFIED',frames=total,videos=4)
        log(ROOT,'Kaggle recovery pilot v056 COMPLETE và verify thực4/4 video,1363frame,T4='+str(devices)+': schema/frame/clock/media/weights/config/input SHA đạt; 2 legacy motion caches parity exact. Cross CPU/T4 differences được ghi trong gpu_verification.json, không giả bitwise parity. Chỉ export JSONL.gz/log/summary; không thay nguồn cache/train/Final local hoặc chạy lại full batch.')
    except Exception as exc:
        state('BLOCKED',error=str(exc));log(ROOT,'Pilot recovery watcher dừng tại lỗi kiểm chứng: '+str(exc));raise
    finally:
        if lock.exists() and json.loads(lock.read_text(encoding='utf-8'))['pid']==os.getpid():lock.unlink()


if __name__=='__main__':main()
