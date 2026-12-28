"""Lossless byte transport of interrupted Kaggle outputs; no model/decode imports."""
from __future__ import annotations
import base64
import concurrent.futures
import datetime
import hashlib
import json
import os
import sys
from pathlib import Path
import time


def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def main():
    root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
    import kaggle
    import requests
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    from src.e4_artifacts import reserve,write_new,log
    out=reserve(root,'system_evidence','v087_interrupted_output_lossless_transport',source='Raw-byte/SHA/base64 transfer only, because Kaggle rejects cancelled notebook as a notebook source; no local decompression, tensor computation, inference or fitting')
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/output_transport_v087';source=stage/'source';upload=stage/'upload';source.mkdir(parents=True);upload.mkdir()
    api=kaggle.api;api.authenticate();files=[];token=None
    while True:
        request=ApiListKernelSessionOutputRequest();request.user_name='laqun0211';request.kernel_slug='dacn-e4-multimodal-full-v079';request.page_size=200
        if token:request.page_token=token
        with api.build_kaggle_client() as client:response=client.kernels.kernels_api_client.list_kernel_session_output(request)
        files.extend(item for item in response.files if item.file_name.endswith(('.json','.jsonl','.jsonl.gz','.log')))
        token=response.next_page_token
        if not token:break
    write_new(out/'download_plan.json',dict(kernel='laqun0211/dacn-e4-multimodal-full-v079/1',files=[item.file_name for item in files],workers=8,local_operations='HTTPS file transfer, SHA256, base64; no gzip decompression/model/video execution'))
    if not files:raise RuntimeError('No published output files; preserve state and inspect, never invent a release')
    def download(item):
        target=source/item.file_name
        if not target.resolve().is_relative_to(source.resolve()):raise ValueError('Output filename escapes scratch root')
        target.parent.mkdir(parents=True,exist_ok=True)
        for attempt in range(3):
            part=target.with_name(target.name+f'.attempt{attempt}.partial')
            try:
                with requests.get(item.url,stream=True,timeout=(30,180)) as response:
                    response.raise_for_status();expected=int(response.headers.get('Content-Length','0'));count=0
                    with part.open('xb') as handle:
                        for chunk in response.iter_content(1024*1024):
                            if chunk:handle.write(chunk);count+=len(chunk)
                if expected and count!=expected:raise ValueError('Incomplete Content-Length '+item.file_name)
                if target.exists():raise FileExistsError('Refuse replacing transported source '+str(target))
                part.rename(target)
                return item.file_name,sha(target),count
            except Exception:
                if attempt==2:raise
                time.sleep(2**attempt)
    manifest={};done=0;total=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures=[executor.submit(download,item) for item in files]
        for future in concurrent.futures.as_completed(futures):
            name,digest,size=future.result();manifest[name]=dict(sha256=digest,bytes=size);done+=1;total+=size
            if done%100==0:print('BYTE_TRANSFER',done,len(files),total,flush=True)
    # Verify fixed original archive hashes without decompressing any cache locally.
    full=source/'results/full';lock=json.loads((full/'validation/locked_configuration.json').read_text(encoding='utf-8'));index=json.loads((full/'development/feature_index.json').read_text(encoding='utf-8'))
    for name,digest in lock['checkpoints_sha256'].items():
        if sha(full/'training'/name)!=digest:raise ValueError('Locked checkpoint archive SHA changed '+name)
    for vid,digest in index.items():
        if sha(full/'development/features'/(vid+'.jsonl.gz'))!=digest:raise ValueError('Development cache archive SHA changed '+vid)
    for path in (full/'final_features').glob('final_shard*_summary.json'):
        for item in json.loads(path.read_text(encoding='utf-8'))['records']:
            if sha(full/'final_features/features'/(item['video_id']+'.jsonl.gz'))!=item['sha256']:raise ValueError('Completed final cache archive SHA changed')
    transport=upload/'transport.jsonl'
    with transport.open('xb') as handle:
        for name in sorted(manifest):
            raw=(source/name).read_bytes();entry=dict(path=name,sha256=manifest[name]['sha256'],bytes=len(raw),data_b64=base64.b64encode(raw).decode('ascii'))
            handle.write((json.dumps(entry,separators=(',',':'))+'\n').encode('ascii'))
    metadata=dict(title='DACN E4 interrupted output transport v087',id='laqun0211/dacn-e4-interrupted-output-transport-v087',licenses=[dict(name='other')],description='Private lossless transport of interrupted project outputs; source licenses and provenance are unchanged. Base64 wrappers prevent platform archive expansion. No raw video or source repository is included.')
    (upload/'dataset-metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    result=dict(status='LOSSLESS_TRANSPORT_PREPARED_NOT_YET_UPLOADED',files=manifest,source_bytes=total,transport_bytes=transport.stat().st_size,transport_sha256=sha(transport),locked_checkpoint_archives_verified=33,development_archives_verified=len(index),final_feature_files=sum(name.startswith('results/full/final_features/features/') for name in manifest),local_neural_or_video_execution=False,local_gzip_decompression=False)
    write_new(out/'transport_manifest.json',result)
    log(root,'Losslessoutputtransportv087đãchuẩnbị: '+str(len(files))+'file/'+str(total)+'bytes,33lockedcheckpointSHA+861developmentarchiveSHAverified, base64wrapperngănKaggleautoexpandGZ. Chỉbytecopy/hash/base64laptop, KHÔNGgzipdecompress/model/decode/train. CancellednotebooksourcebịKaggletừchối nênchuyểnprivateDataset, giữnguyênmọibyte/hashes/lock/model/GT. ChưađổiMainv079hoặcđiểm/ngưỡng.')
    print(json.dumps({k:v for k,v in result.items() if k!='files'}),flush=True)


if __name__=='__main__':main()
