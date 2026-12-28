"""Kaggle-only lossless republishing of opaque output bytes, never model execution."""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path,PurePosixPath


def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def restore(transport,destination,expected_sha256):
    if os.name!='posix' or not os.environ.get('KAGGLE_KERNEL_RUN_TYPE') or not Path('/kaggle/input').is_dir() or not Path('/kaggle/working').is_dir():raise RuntimeError('KAGGLE_ONLY_RESTORE: no bulk restoration/decompression/model work on laptop')
    destination=Path(destination).resolve()
    if not any(destination==p or destination.is_relative_to(p) for p in [Path('/kaggle/working'),Path('/tmp')]):raise ValueError('Restoration destination must be fresh Kaggle scratch/output')
    if sha(transport)!=expected_sha256:raise ValueError('Transport file bytes changed')
    destination.mkdir(parents=True,exist_ok=True);count=0;size=0
    with Path(transport).open(encoding='ascii') as handle:
        for line in handle:
            row=json.loads(line);name=PurePosixPath(row['path'])
            if name.is_absolute() or '..' in name.parts or name.parts[0]!='results' or not row['path'].endswith(('.json','.jsonl','.jsonl.gz','.log')):raise ValueError('Unexpected transport filename')
            target=destination/row['path']
            if not target.resolve().is_relative_to(destination):raise ValueError('Transport path escapes destination')
            raw=base64.b64decode(row['data_b64'],validate=True)
            if len(raw)!=row['bytes'] or hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError('Transport payload SHA/length changed '+row['path'])
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as output:output.write(raw)
            count+=1;size+=len(raw)
            if count%200==0:print('OPAQUE_BYTE_RESTORE',count,size,flush=True)
    full=destination/'results/full';lock=json.loads((full/'validation/locked_configuration.json').read_text())
    if lock['status']!='LOCKED_BEFORE_FINAL_MEDIA_READ' or lock['test_feature_reads_for_selection']!=0 or len(lock['checkpoints_sha256'])!=33:raise ValueError('Original model/decision lock invalid')
    for name,digest in lock['checkpoints_sha256'].items():
        if sha(full/'training'/name)!=digest:raise ValueError('Locked original checkpoint archive SHA changed')
    index=json.loads((full/'development/feature_index.json').read_text())
    if len(index)!=861:raise ValueError('Original development scope incomplete')
    for vid,digest in index.items():
        if sha(full/'development/features'/(vid+'.jsonl.gz'))!=digest:raise ValueError('Original development cache archive SHA changed')
    for summary in (full/'final_features').glob('final_shard*_summary.json'):
        for item in json.loads(summary.read_text())['records']:
            if sha(full/'final_features/features'/(item['video_id']+'.jsonl.gz'))!=item['sha256']:raise ValueError('Completed original final-cache archive SHA changed')
    result=dict(status='ORIGINAL_OUTPUT_BYTES_REPUBLISHED_AND_HASH_VERIFIED',original_kernel='laqun0211/dacn-e4-multimodal-full-v079/1',transport_sha256=expected_sha256,files=count,source_bytes=size,locked_models=33,development_archives=861,final_cache_files=len(list((full/'final_features/features').glob('*.jsonl.gz'))),original_lock_sha256=sha(full/'validation/locked_configuration.json'),model_training=False,model_inference=False,video_decode=False,gzip_decompression=False,original_artifact_mutation=False,scope='Raw opaque bytes only; even interrupted partial caches remain unchanged for guarded recovery. Original GPU training/source/decision provenance is retained, not relabeled as CPU training.')
    with (destination/'transport_verification.json').open('x',encoding='utf-8') as output:json.dump(result,output,indent=2)
    print(json.dumps(result),flush=True);return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--transport',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);p.add_argument('--sha256',required=True);args=p.parse_args();restore(args.transport,args.destination,args.sha256)
