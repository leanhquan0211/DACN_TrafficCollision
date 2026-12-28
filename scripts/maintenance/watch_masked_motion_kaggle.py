"""Bounded network/log monitoring only; no local tensors, decoding or fitting."""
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
    root=Path(__file__).resolve().parents[2];out=root/'outputs/shared_evaluations/v101_masked_motion_background_calibration';stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/masked_motion_v101';runtime=stage/'monitor';runtime.mkdir(exist_ok=True);events=queue.Queue();started=time.monotonic();statuses={};epochs={};fits={};collected=set();seen=set()
    receipts={c:json.loads((out/(c+'_submission_receipt.json')).read_text(encoding='utf-8')) for c in ['a_bg0','a_bg1','ad_bg0','ad_bg1','time_only']};refs={c:r['actual_ref'].removeprefix('/code/')+'/'+str(r['version']) for c,r in receipts.items()}
    def reader(c,ref):
        while time.monotonic()-started<14400:
            try:
                for event in kaggle.api.kernels_logs_stream(ref):events.put((c,event))
                state=json.loads(kaggle.api.kernels_status(ref).to_json()).get('status','QUEUED')
                if state in ['COMPLETE','ERROR','CANCEL_ACKNOWLEDGED']:return
                time.sleep(5)
            except Exception as e:events.put((c,dict(reader_error=type(e).__name__)));time.sleep(15)
    for c,ref in refs.items():threading.Thread(target=reader,args=(c,ref),daemon=True).start()
    last=0
    while time.monotonic()-started<14400:
        try:
            c,event=events.get(timeout=1);key=(c,json.dumps(event,sort_keys=True))
            if key in seen:continue
            seen.add(key)
            with (runtime/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(condition=c,event=event))+'\n')
            text=event.get('data','')
            if isinstance(text,str) and text.startswith('{'):
                try:text=json.loads(text).get('data',text)
                except (ValueError,AttributeError):pass
            for line in str(text).splitlines():
                if 'EPOCH {' in line or 'RUN_COMPLETE {' in line:
                    row=json.loads(line[line.index('{'):]);identity=c+'_'+str(row['seed']);epochs[identity]=max(epochs.get(identity,0),row.get('epoch',row.get('epochs',0)))
                    if 'RUN_COMPLETE {' in line:fits[identity]=row;print('FIT_COMPLETE',c,json.dumps(row),flush=True)
                    elif row['epoch']==1 or row['epoch']%10==0:print('EPOCH_PROGRESS',c,json.dumps(row),flush=True)
                elif any(x in line for x in ['Traceback','Error:','Exception:','MASKED_PREFLIGHT_PASS']):print('WORKER_MESSAGE',c,line,flush=True)
        except queue.Empty:pass
        if time.monotonic()-last<45:continue
        last=time.monotonic()
        for c,ref in refs.items():
            try:
                status=json.loads(kaggle.api.kernels_status(ref).to_json()).get('status','QUEUED');statuses[c]=status
                if status in ['COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'] and c not in collected:
                    destination=stage/('download_'+c);destination.mkdir(exist_ok=True)
                    kaggle.api.kernels_output(ref,path=str(destination),file_pattern=r'^(?!.*recovery/).*',force=False,quiet=True,page_size=200)
                    collected.add(c);print('TERMINAL_OUTPUT_BYTE_COLLECTED',c,status,flush=True)
            except Exception as e:print('NETWORK_MONITOR_ERROR',c,type(e).__name__,flush=True)
        state=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),statuses=statuses,epochs=epochs,completed_fits=list(fits.values()),collected=sorted(collected),local_heavy_computation=False)
        (runtime/'state.json').write_text(json.dumps(state,indent=2),encoding='utf-8');print('KAGGLE_PROGRESS',json.dumps(dict(statuses=statuses,epochs=epochs,completed_fits=len(fits))),flush=True)
        if len(collected)==5:return


if __name__=='__main__':main()
