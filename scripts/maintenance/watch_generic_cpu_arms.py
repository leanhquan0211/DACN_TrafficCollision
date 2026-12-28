"""Bounded read-only monitoring/byte collection of three free Kaggle CPU arms."""
from __future__ import annotations
import datetime
import json
import os
from pathlib import Path
import queue
import threading
import time


def main():
    import kaggle
    root=Path(__file__).resolve().parents[2];base=root/'outputs/shared_evaluations/v096_generic_confirmed_camera_fix'
    jobs=json.loads((base/'parallel_cpu_submission_summary.json').read_text(encoding='utf-8'))['arms'];stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/generic_camera_fix_v096';runtime=stage/'parallel_monitor';runtime.mkdir(exist_ok=True)
    mapping={j['arm']:j['actual_ref'].removeprefix('/code/')+'/'+str(j['version']) for j in jobs};events=queue.Queue();started=time.monotonic();seen={a:set() for a in mapping};counts={a:set() for a in mapping};statuses={};collected=set();kaggle.api.authenticate()
    def reader(arm,kernel):
        attempts=0
        while time.monotonic()-started<14400:
            try:
                for event in kaggle.api.kernels_logs_stream(kernel):
                    key=json.dumps(event,sort_keys=True)
                    if key in seen[arm]:continue
                    seen[arm].add(key);events.put((arm,event));attempts=0
                state=json.loads(kaggle.api.kernels_status(kernel).to_json()).get('status','QUEUED')
                if state in ['COMPLETE','ERROR','CANCEL_ACKNOWLEDGED']:return
                time.sleep(3)
            except Exception as exc:
                attempts+=1;events.put((arm,dict(reader_retry=attempts,error=type(exc).__name__)));time.sleep(min(5*attempts,30))
    for arm,kernel in mapping.items():threading.Thread(target=reader,args=(arm,kernel),daemon=True).start()
    last=0.
    while time.monotonic()-started<14400:
        try:
            arm,event=events.get(timeout=1)
            with (runtime/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(arm=arm,event=event))+'\n')
            data=event.get('data','')
            if isinstance(data,str) and data.startswith('{'):
                try:data=json.loads(data).get('data',data)
                except (ValueError,AttributeError):pass
            for line in str(data).splitlines():
                if ' EPOCH {' in line:
                    r=json.loads(line[line.index('{'):])
                    if r['epoch']==1 or r['epoch']%10==0:print(arm,line,flush=True)
                elif ' RUN_COMPLETE {' in line:
                    r=json.loads(line[line.index('{'):]);counts[arm].add((r['arm'],r['mode'],r['seed']));print(arm,line,flush=True)
                elif any(t in line for t in ['GENERIC_ARM_TRAINING_COMPLETE','Traceback','Error:','Exception:']):print(arm,line,flush=True)
        except queue.Empty:pass
        if time.monotonic()-last<45:continue
        last=time.monotonic()
        for arm,kernel in mapping.items():
            try:
                status=json.loads(kaggle.api.kernels_status(kernel).to_json()).get('status','QUEUED');statuses[arm]=status
                if status in ['COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'] and arm not in collected:
                    target=stage/('cpu_'+arm+'_download');target.mkdir(exist_ok=True)
                    with (runtime/(arm+'_collection.log')).open('a',encoding='utf-8') as log:
                        import contextlib
                        token=None
                        with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                            while True:
                                _,token=kaggle.api.kernels_output(kernel,path=str(target),force=True,quiet=True,page_size=200,page_token=token)
                                if not token:break
                    collected.add(arm);print('ARM_TERMINAL_BYTE_COLLECTED',arm,status,str(target),flush=True)
            except Exception as exc:print('READ_ONLY_STATUS_COLLECTION_ERROR',arm,type(exc).__name__,flush=True)
        state=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),statuses=statuses,observed_fit_logs_lower_bound={a:len(v) for a,v in counts.items()},byte_collected=sorted(collected),no_training_or_inference_local=True)
        (runtime/'state.json').write_text(json.dumps(state,indent=2),encoding='utf-8');print('PARALLEL_CPU_MONITOR',json.dumps(state),flush=True)
        if len(collected)==len(mapping):return
    print('BOUNDED_MONITOR_ENDED_REMOTE_JOBS_UNCHANGED',flush=True)


if __name__=='__main__':main()
