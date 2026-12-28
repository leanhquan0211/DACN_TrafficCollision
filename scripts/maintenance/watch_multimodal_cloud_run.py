"""Read-only Kaggle monitor; runtime files stay in LOCALAPPDATA, no model imports."""
from __future__ import annotations
import datetime
import argparse
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

KERNEL='laqun0211/dacn-e4-multimodal-full-v079/1'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--kernel',default=KERNEL,choices=[KERNEL,'laqun0211/dacn-e4-multimodal-continuation-v079/1','laqun0211/dacn-e4-verified-final-continuation-v088/1']);parser.add_argument('--continuation',action='store_true');args=parser.parse_args();kernel=args.kernel
    if args.continuation!=(kernel!=KERNEL):raise ValueError('Wrong monitor kernel/continuation mode')
    import kaggle
    api=kaggle.api;api.authenticate()
    root=Path(__file__).resolve().parents[2]
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/kaggle_full_pipeline_v079'
    if args.continuation:stage=stage/('verified_continuation_monitor_v088' if 'v088' in kernel else 'continuation_monitor');stage.mkdir(exist_ok=True)
    events=queue.Queue();seen=set();started=time.monotonic()
    def reader():
        attempt=0
        while time.monotonic()-started<14400:
            fresh=0
            try:
                for event in api.kernels_logs_stream(kernel):
                    digest=hashlib.sha256(json.dumps(event,sort_keys=True).encode()).hexdigest()
                    if digest in seen:continue
                    seen.add(digest);events.put(event);fresh+=1;attempt=0
                status=json.loads(api.kernels_status(kernel).to_json()).get('status','QUEUED')
                if status in ['COMPLETE','ERROR','CANCEL_ACKNOWLEDGED']:
                    events.put(dict(monitor='stream_ended',status=status));return
                events.put(dict(monitor='stream_ended_early_reconnecting'));time.sleep(3)
            except Exception as exc:
                attempt=0 if fresh else attempt+1
                events.put(dict(monitor='stream_retry',attempt=attempt+1,error=type(exc).__name__))
                time.sleep(min(5*(attempt+1),30))
        events.put(dict(monitor='bounded_log_reader_ended'))
    reader_thread=threading.Thread(target=reader,daemon=True);reader_thread.start()
    last_status_at=0.;last_status=None;counts={};runs=set();last_feature_at=None
    raw=stage/'filtered_watcher_events.jsonl';state=stage/'filtered_watcher_state.json'
    while time.monotonic()-started<14400:
        try:
            event=events.get(timeout=1)
            with raw.open('a',encoding='utf-8') as handle:handle.write(json.dumps(event)+'\n')
            if 'monitor' in event:print('READ_ONLY_LOG_STREAM',json.dumps(event),flush=True)
            data=event.get('data','')
            if isinstance(data,str) and data.startswith('{'):
                try:
                    nested=json.loads(data)
                    if isinstance(nested,dict) and 'stream_name' in nested:data=nested.get('data','')
                except ValueError:pass
            for line in str(data).splitlines():
                if ' EPOCH {' in line:
                    entry=json.loads(line[line.index('{'):])
                    if entry['epoch']==1 or entry['epoch']%10==0:print(line,flush=True)
                elif line.startswith('CLOUD_FEATURE_PROGRESS '):
                    parts=line.split();phase=parts[4];worker=parts[1];count=int(parts[2]);counts[phase+'/'+worker]=count
                    last_feature_at=datetime.datetime.now(datetime.timezone.utc).isoformat()
                    print(line,flush=True)
                elif line.startswith(('CLOUD_WORKER ','CLOUD_WORKER_FAILED','VALIDATION_LOCKED','FINAL_COMPLETE','PILOT_REAL_VIDEO_PASS')):
                    print(line,flush=True)
                    if ' RUN_COMPLETE {' in line:
                        entry=json.loads(line[line.index('{'):]);runs.add((entry['mode'],entry['seed']))
                elif any(word in line for word in ['Traceback','Error:','Exception:']):print(line,flush=True)
        except queue.Empty:pass
        if time.monotonic()-last_status_at>=45:
            last_status_at=time.monotonic()
            try:
                response=json.loads(api.kernels_status(kernel).to_json());status=response.get('status','QUEUED')
                snapshot=dict(kernel=kernel,status=status,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),features=counts,completed_fits=len(runs),reader_alive=reader_thread.is_alive(),last_feature_observed_at=last_feature_at)
                state.write_text(json.dumps(snapshot,indent=2),encoding='utf-8')
                print('MONITOR',json.dumps(snapshot),flush=True);last_status=status
                if status in ['COMPLETE','ERROR','CANCEL_ACKNOWLEDGED']:
                    command=[str(root/'.venv/Scripts/python.exe'),'-X','utf8',str(root/'scripts/maintenance/collect_multimodal_cloud_run.py')]
                    if args.continuation:command.extend(['--kernel',kernel,'--continuation'])
                    if status!='COMPLETE':command.append('--allow-partial')
                    with (stage/'automatic_collection.log').open('x',encoding='utf-8') as handle:
                        result=subprocess.run(command,cwd=root,stdout=handle,stderr=subprocess.STDOUT)
                    print('CLOUD_TERMINAL_COLLECTION',status,result.returncode,str(stage/'automatic_collection.log'),flush=True)
                    return
            except Exception as exc:print('MONITOR_READ_ERROR',type(exc).__name__,flush=True)
    print('BOUNDED_MONITOR_ENDED',last_status,'remote job not cancelled or restarted',flush=True)


if __name__=='__main__':main()
