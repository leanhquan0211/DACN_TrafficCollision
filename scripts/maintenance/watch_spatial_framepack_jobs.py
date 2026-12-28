"""Bounded read-only Kaggle monitoring; collect metadata, never bulk PNG on laptop."""
from __future__ import annotations
import datetime
import json
import os
from pathlib import Path
import queue
import shutil
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha,log
from src.storage_paths import output_path,processed_release_path


def main():
    import kaggle
    out=output_path(ROOT,'system_evidence','v111_spatial_frame_preparation');stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/spatial_framepack_v111';runtime=stage/'monitor';runtime.mkdir(exist_ok=True);receipts={i:json.loads((out/('shard'+str(i)+'_submission_receipt.json')).read_text()) for i in range(4)};refs={i:r['actual_ref'].removeprefix('/code/')+'/'+str(r['version']) for i,r in receipts.items()};events=queue.Queue();seen=set();counts={i:0 for i in refs};statuses={};collected=set();started=time.monotonic()
    def reader(i,ref):
        while time.monotonic()-started<14400:
            try:
                for event in kaggle.api.kernels_logs_stream(ref):events.put((i,event))
                status=json.loads(kaggle.api.kernels_status(ref).to_json()).get('status','QUEUED')
                if status in ['COMPLETE','ERROR','CANCEL_ACKNOWLEDGED']:return
                time.sleep(10)
            except Exception as e:events.put((i,dict(reader_retry=type(e).__name__)));time.sleep(15)
    for i,ref in refs.items():threading.Thread(target=reader,args=(i,ref),daemon=True).start()
    last=0
    while time.monotonic()-started<14400:
        try:
            i,event=events.get(timeout=1);key=(i,json.dumps(event,sort_keys=True))
            if key in seen:continue
            seen.add(key)
            with (runtime/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(shard=i,event=event))+'\n')
            data=event.get('data','')
            if isinstance(data,str) and data.startswith('{'):
                try:data=json.loads(data).get('data',data)
                except (ValueError,AttributeError):pass
            for line in str(data).splitlines():
                if 'FRAMEPACK_PROGRESS {' in line:
                    row=json.loads(line[line.index('{'):]);counts[i]=max(counts[i],row['complete'])
                    if row['complete']==1 or row['complete']%50==0:print('PREP_PROGRESS',i,row['complete'],row['video_id'],flush=True)
                elif any(s in line for s in ['Traceback','Error:','Exception:','FRAMEPACK_COMPLETE']):print('WORKER_MESSAGE',i,line,flush=True)
        except queue.Empty:pass
        if time.monotonic()-last<45:continue
        last=time.monotonic()
        for i,ref in refs.items():
            try:
                status=json.loads(kaggle.api.kernels_status(ref).to_json()).get('status','QUEUED');statuses[i]=status
                if status in ['COMPLETE','ERROR','CANCEL_ACKNOWLEDGED'] and i not in collected:
                    destination=stage/('metadata_shard'+str(i));destination.mkdir(exist_ok=True);kaggle.api.kernels_output(ref,path=str(destination),file_pattern=r'^(?!.*packs/).*',quiet=True,page_size=200);target=out/'kaggle_metadata'/('shard'+str(i));shutil.copytree(destination,target);collected.add(i);print('METADATA_COLLECTED',i,status,flush=True)
            except Exception as e:print('NETWORK_MONITOR_ERROR',i,type(e).__name__,flush=True)
        (runtime/'state.json').write_text(json.dumps(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),statuses=statuses,completed_video_log_lower_bounds=counts,metadata_collected=sorted(collected),bulk_payload_downloaded=False,local_heavy_compute=False),indent=2));print('FRAMEPACK_STATUS',json.dumps(dict(statuses=statuses,observed_videos=counts)),flush=True)
        if len(collected)==4:break
    if statuses!={i:'COMPLETE' for i in refs}:raise RuntimeError('At least one producer incomplete/failed; preserve metadata, do not admit partial release')
    release=processed_release_path(ROOT,'v010_spatial_scene_supervision');expected={i['video_id']:i for i in json.loads((release/'development_manifest.json').read_text())['records']};seen_videos=set();sources=[];counts={role:{group:0 for group in ['positive','author_normal','reviewed_background']} for role in ['training','validation']};png=0;bytes_out=0
    for i,receipt in receipts.items():
        path=out/'kaggle_metadata'/('shard'+str(i))/'results/framepack/summary.json';summary=json.loads(path.read_text())
        if summary['status']!='SPATIAL_FRAMEPACK_SHARD_COMPLETE' or summary['protected_feature_or_media_reads']!=0:raise ValueError('Invalid data producer')
        for key,name in [('source_manifest_sha256','development_manifest.json'),('background_sha256','background_observations.json'),('regions_sha256','spatial_annotations.json')]:
            if summary[key]!=sha(release/name):raise ValueError('Producer source release hash differs')
        for row in summary['records']:
            vid=row['video_id']
            if vid in seen_videos or vid not in expected or row['role']!=expected[vid]['role'] or row['source_media_sha256']!=expected[vid]['declared_media_sha256'] or not row['pixel_binding_exact']:raise ValueError('Duplicate/wrong source/pixel producer output')
            seen_videos.add(vid);png+=row['frames'];bytes_out+=row['output_bytes']
            for group,n in row['examples_by_group'].items():counts[row['role']][group]+=n
        sources.append(dict(shard=i,kernel=receipt['actual_ref'].removeprefix('/code/'),version=receipt['version'],summary_sha256=sha(path),videos=len(summary['records'])))
    if seen_videos!=set(expected) or counts!={'training':dict(positive=709,author_normal=136,reviewed_background=48),'validation':dict(positive=124,author_normal=80,reviewed_background=30)}:raise ValueError('Source/example populations differ')
    manifest=dict(status='ALL860_LOSSLESS_FRAMEPACKS_READY',sources=sources,videos=860,example_counts=counts,unique_png_frames=png,kaggle_output_bytes=bytes_out,source_event_sha256=sha(release/'development_manifest.json'),source_regions_sha256=sha(release/'spatial_annotations.json'),source_background_sha256=sha(release/'background_observations.json'),local_payload_downloaded=False,scope='Only metadata/hash manifests collected. Shared losslessPNGpacks remain in completed privateKaggleNotebookoutputs; no training or held data read.')
    write_new(out/'verified_framepack_sources.json',manifest);write_new(release/'framepack_sources.json',manifest);log(ROOT,'v111 ALL860losslessframepacks COMPLETE/metadataSHAverified trên4KaggleCPUworkers. Trainmatrix709point+136authornormalobs+48BG; VAL124point+80normalobs+30BG. TổngPNGframes='+str(png)+', outputbytes='+str(bytes_out)+'. BulkpayloadchỉởKaggle, laptopmetadataonly;0fit/0heldreads. Giữ3user-correctedpointfallback vàtoànbộmedia/native/pixelbinding, khôngđổilabel/split.');print('ALL_FRAMEPACKS_READY',json.dumps(dict(videos=860,counts=counts,png_frames=png,bytes=bytes_out)),flush=True)


if __name__=='__main__':main()
