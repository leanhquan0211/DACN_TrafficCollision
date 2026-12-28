"""Whitelist-only source media resolution inside Kaggle. No laptop download."""
from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path
import re
import time
import urllib.request
import urllib.error
import zipfile

from src.training_platform_guard import require_kaggle_compute

TAD_URL='https://drive.usercontent.google.com/download?id=14GNlNcWLzN-sbzvmrMuSbAg_rZZ5yd26&export=download&confirm=t'


def attached_roots(input_root,owner,slug):
    root=Path(input_root)
    return [p for p in [root/'datasets'/owner/slug,root/slug] if p.is_dir()]


def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


class BoundedRange(io.RawIOBase):
    def __init__(self,url,budget):
        require_kaggle_compute();self.url=url;self.budget=budget;self.transferred=0;self.requested=0;self.position=0;self.size=None;self.fetch(0,1)
    def fetch(self,start,count):
        for attempt in range(3):
            try:return self._fetch_once(start,count)
            except urllib.error.HTTPError as exc:
                if exc.code not in [429,500,502,503,504] or attempt==2:raise
            except (urllib.error.URLError,TimeoutError):
                if attempt==2:raise
            time.sleep(2**attempt)
    def _fetch_once(self,start,count):
        if self.requested+count>self.budget:raise ValueError('Source Range budget exhausted')
        self.requested+=count  # Include failed requests conservatively.
        request=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{start+count-1}','User-Agent':'DACN-Kaggle-source-whitelist'})
        with urllib.request.urlopen(request,timeout=90) as response:
            match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
            if response.status!=206 or not match:raise ValueError('Refuse whole archive response')
            first,last,total=map(int,match.groups())
            if first!=start or last!=start+count-1 or (self.size is not None and total!=self.size):raise ValueError('Source Range changed')
            self.size=total;raw=response.read(count+1)
        self.transferred+=len(raw)
        if len(raw)!=count:raise ValueError('Incomplete Range')
        return raw
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        if not 0<=self.position<=self.size:raise ValueError('Invalid source seek')
        return self.position
    def read(self,size=-1):
        count=self.size-self.position if size<0 else min(size,self.size-self.position)
        if count<=0:return b''
        raw=self.fetch(self.position,count);self.position+=count;return raw


class MediaResolver:
    def __init__(self,input_root,scratch):
        require_kaggle_compute();self.input_root=Path(input_root);self.scratch=Path(scratch);self.scratch.mkdir(parents=True,exist_ok=True)
        self.files={};self.verified={};self.remote=None;self.archive=None
        # Never walk the public dataset's image/annotation trees for every asset.
        roots=[p/'real_videos' for p in attached_roots(self.input_root,'picekl','accident')]
        roots+=attached_roots(self.input_root,'laqun0211','dacn-e4-ua-source-v075')
        for directory in roots:
            for path in directory.glob('*.mp4'):self.files.setdefault(path.name,[]).append(path)
    def get(self,item):
        require_kaggle_compute()
        name=item['video_id']+'.mp4';expected=item['declared_media_sha256']
        for path in self.files.get(name,[]):
            if str(path) not in self.verified:self.verified[str(path)]=sha(path)
            actual=self.verified[str(path)]
            if actual==expected:return path
        if item['source'][0]!='TAD':raise FileNotFoundError('Whitelisted media absent from attached inputs: '+name)
        if self.remote is None:self.remote=BoundedRange(TAD_URL,2*1024**3);self.archive=zipfile.ZipFile(self.remote)
        member=item.get('source_member')
        if not member:
            paths=[i for i in self.archive.namelist() if Path(i).name==name]
            if len(paths)!=1:raise ValueError('Ambiguous TAD member '+name)
            member=paths[0]
        info=self.archive.getinfo(member)
        if info.file_size>300*1024**2:raise ValueError('Single source exceeds batch byte budget')
        raw=self.archive.read(info)  # zipfile verifies CRC before training use.
        if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Remote TAD bytes differ '+name)
        target=self.scratch/name
        with target.open('xb') as handle:handle.write(raw)
        self.files.setdefault(name,[]).append(target);self.verified[str(target)]=expected
        return target


def get_asset(name,expected,input_root,scratch):
    require_kaggle_compute()
    # The exact-hash capsule already materialized both model assets in cwd.
    candidate=Path.cwd()/name
    if candidate.is_file() and sha(candidate)==expected:return candidate
    roots=attached_roots(input_root,'laqun0211','dacn-e4-multimodal-full-code-v079')
    for path in [p/name for p in roots]:
        if path.is_file() and sha(path)==expected:return path
    for archive in [a for p in roots for a in p.glob('*.zip')]:
        with zipfile.ZipFile(archive) as zipped:
            for info in zipped.infolist():
                if Path(info.filename).name!=name:continue
                raw=zipped.read(info)
                if hashlib.sha256(raw).hexdigest()!=expected:continue
                target=Path(scratch)/name
                if not target.exists():target.write_bytes(raw)
                return target
    raise FileNotFoundError('Required immutable asset '+name)
