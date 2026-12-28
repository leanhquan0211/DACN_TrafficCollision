"""Kaggle CPU: fetch exact signed output objects and republish verified data bytes."""
from __future__ import annotations
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import shutil
import time
from urllib.parse import urlparse


def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def republish(manifest_path,expected_manifest_sha):
    if os.name!='posix' or not os.environ.get('KAGGLE_KERNEL_RUN_TYPE') or not Path('/kaggle/working').is_dir():raise RuntimeError('KAGGLE_ONLY_REPUBLISH')
    import requests
    if sha(manifest_path)!=expected_manifest_sha:raise ValueError('Private transfer manifest changed')
    manifest=json.loads(Path(manifest_path).read_text());root=Path('/kaggle/working');scratch=Path('/tmp/verified_output_fetch');scratch.mkdir()
    def download(row):
        name=PurePosixPath(row['path']);host=urlparse(row['url']).hostname
        if name.is_absolute() or '..' in name.parts or name.parts[0]!='results' or host not in manifest['allowed_hosts']:raise ValueError('Unexpected object destination/host')
        target=root/row['path']
        if not target.resolve().is_relative_to(root) or target.exists():raise ValueError('Refuse escaping/replacing republished output')
        part=scratch/(hashlib.sha256(row['path'].encode()).hexdigest()+'.part')
        for attempt in range(3):
            try:
                with requests.get(row['url'],stream=True,timeout=(30,120),headers={'Accept-Encoding':'identity'}) as response:
                    if response.status_code!=200:raise RuntimeError('OBJECT_HTTP_STATUS_'+str(response.status_code))
                    digest=hashlib.sha256();size=0
                    with part.open('wb') as handle:
                        for chunk in response.raw.stream(1024*1024,decode_content=False):
                            handle.write(chunk);digest.update(chunk);size+=len(chunk)
                if size!=row['bytes'] or digest.hexdigest()!=row['sha256']:raise ValueError('Object byte length/SHA differs')
                target.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(part),str(target));return size
            except Exception as exc:
                if attempt==2:raise RuntimeError('Opaque download failed for '+row['path']+'; '+type(exc).__name__) from None
                time.sleep(2**attempt)
    done=0;total=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(download,row) for row in manifest['files']]
        for future in concurrent.futures.as_completed(futures):
            total+=future.result();done+=1
            if done%200==0:print('VERIFIED_OPAQUE_OBJECTS',done,total,flush=True)
    full=root/'results/full';lock=json.loads((full/'validation/locked_configuration.json').read_text());index=json.loads((full/'development/feature_index.json').read_text())
    if lock['status']!='LOCKED_BEFORE_FINAL_MEDIA_READ' or lock['test_feature_reads_for_selection']!=0 or len(lock['checkpoints_sha256'])!=33 or len(index)!=861:raise ValueError('Original source/decision scope incomplete')
    for name,digest in lock['checkpoints_sha256'].items():
        if sha(full/'training'/name)!=digest:raise ValueError('Original checkpoint archive changed')
    for vid,digest in index.items():
        if sha(full/'development/features'/(vid+'.jsonl.gz'))!=digest:raise ValueError('Original development archive changed')
    result=dict(status='ORIGINAL_OUTPUT_BYTES_REPUBLISHED_AND_HASH_VERIFIED',original_kernel=manifest['original_kernel'],files=done,bytes=total,locked_checkpoints=33,development_archives=861,final_cache_files=len(list((full/'final_features/features').glob('*.jsonl.gz'))),original_lock_sha256=sha(full/'validation/locked_configuration.json'),neural_training=False,model_inference=False,video_decode=False,gzip_decompression=False,original_artifacts_modified=False,private_transfer_manifest_sha256=expected_manifest_sha,scope='Byte-for-byte opaque republish only; original GPU model/data/label/decision provenance retained. Signed object URLs are not copied to outputs/logs.')
    with (root/'transport_verification.json').open('x',encoding='utf-8') as handle:json.dump(result,handle,indent=2)
    print(json.dumps(result),flush=True);return result
