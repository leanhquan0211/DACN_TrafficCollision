"""Normalize Kaggle's expanded gzip inputs without changing cache contents."""
from pathlib import Path
import gzip
import hashlib


def normalize_prior_caches(work,expected_plain_sha256):
    result=[]
    for relative,expected in expected_plain_sha256.items():
        path=(Path(work)/relative).resolve()
        if not path.is_relative_to(Path(work).resolve()) or not relative.endswith('.jsonl.gz'):
            raise ValueError('Unsafe prior-cache path')
        if path.exists():
            with gzip.open(path,'rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
            action='existing_gzip_verified'
        else:
            plain=path.with_suffix('')
            if not plain.is_file():raise FileNotFoundError('Missing compressed and expanded prior cache: '+relative)
            with plain.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
            if actual!=expected:raise ValueError('Expanded prior cache SHA mismatch: '+relative)
            with plain.open('rb') as src,path.open('xb') as dst:
                with gzip.GzipFile(fileobj=dst,mode='wb',mtime=0) as zipped:
                    while chunk:=src.read(1024*1024):zipped.write(chunk)
            action='expanded_jsonl_recompressed'
        if actual!=expected:raise ValueError('Prior cache SHA mismatch: '+relative)
        result.append(dict(path=relative,action=action,plain_sha256=actual))
    return result
