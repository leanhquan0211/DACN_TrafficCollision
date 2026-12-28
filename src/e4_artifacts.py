"""Explicit artifact reservation and UTF-8 worklog updates for current E4 runs."""
from __future__ import annotations
import datetime
import hashlib
import json
from pathlib import Path
import time
from src.storage_paths import output_path, processed_release_path


def sha(path: Path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write_new(path: Path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')


def reserve(root: Path, category: str, version: str, *, baseline=None, source: str):
    path=processed_release_path(root,version) if category=='data_release' else output_path(root,category,version,baseline=baseline)
    if path.exists():raise FileExistsError(path)
    rp=root/'data/registries/project_explorer.json';before=rp.read_bytes();reg=json.loads(before)
    relative=path.relative_to(root).as_posix()
    if any(a.get('actual_path')==relative for a in reg['artifacts']+reg['runs']):raise FileExistsError('Artifact already reserved')
    identity=dict(id=(baseline+'_' if baseline else '')+version,version=version,category=category,
        name=version,baseline=baseline,actual_path=relative,storage_state='CANONICAL',source=source)
    if baseline:
        identity['run_id']=baseline.lower()+'_'+version
        reg['runs'].append(identity)
    else:reg['artifacts'].append(identity)
    if rp.read_bytes()!=before:raise RuntimeError('Concurrent registry modification')
    rp.write_text(json.dumps(reg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    path.mkdir(parents=True);write_new(path/'artifact_identity.json',identity)
    return path


def log(root: Path, note: str):
    stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).isoformat(timespec='seconds')
    for n in range(5):
        try:
            with (root/'WORKLOG.md').open('a',encoding='utf-8') as f:f.write(f'\n- **{stamp} · E4:** {note}\n')
            return
        except PermissionError:
            if n==4:raise
            time.sleep(.25*(n+1))
