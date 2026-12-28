"""Stage an immutable, tested 4-video E4a Kaggle pilot outside OneDrive."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.storage_paths import output_path
from scripts.kaggle_extract_b2_batch import _sha256

VERSION='v038_e4a_extraction_pilot'
RUNTIME=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution'/VERSION


def write_new(p,value):
    with p.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False)


def stage():
    out=output_path(ROOT,'system_evidence',VERSION)
    if out.exists() or RUNTIME.exists():raise FileExistsError('Pilot version/staging already exists')
    rp=ROOT/'data/registries/project_explorer.json';reg=json.loads(rp.read_text(encoding='utf-8'))
    if any(a.get('version')==VERSION for a in reg['artifacts']):raise FileExistsError('Version already reserved')
    identity=dict(id=VERSION,version=VERSION,name='E4a four-video extraction pilot',category='system_evidence',
        actual_path=out.relative_to(ROOT).as_posix(),storage_state='CANONICAL',
        source='v036 pilot development videos; enriched from public author metadata; no training/tuning')
    reg['artifacts'].append(identity);rp.write_text(json.dumps(reg,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    out.mkdir();write_new(out/'artifact_identity.json',identity)
    code=RUNTIME/'code';code.mkdir(parents=True)
    shutil.copytree(ROOT/'src',code/'src',ignore=shutil.ignore_patterns('__pycache__'))
    (code/'scripts').mkdir();(code/'configs').mkdir()
    for n in ['kaggle_e4_extract_worker.py','kaggle_extract_b2_batch.py']:
        shutil.copy2(ROOT/'scripts'/n,code/'scripts'/n)
    shutil.copy2(ROOT/'configs/b2_motion_v2.json',code/'configs/b2_motion_v2.json')
    shutil.copy2(ROOT/'yolov8n.pt',code/'yolov8n.pt')
    req=ROOT/'outputs/research_planning/v036_parity_and_e4_preparation/e4a_requirements.txt'
    shutil.copy2(req,code/'e4a_requirements.txt')
    mp=ROOT/'outputs/research_planning/v036_parity_and_e4_preparation/manifests/e4a_pilot_manifest.json'
    m=json.loads(mp.read_text());rows=list(csv.DictReader((ROOT/'data_raw/accident/public_selected/metadata-real.csv').open(encoding='utf-8')))
    meta={Path(x['path']).stem:x for x in rows};items=[]
    media=RUNTIME/'media';media.mkdir()
    for original in m['positives']+m['negatives']:
        x=dict(original);x['mode']='positive' if x['dataset']=='ACCIDENT' else 'negative'
        if x['mode']=='positive':
            row=meta[x['video_id']];x['accident_frame']=int(row['accident_frame'])
            x['author_bbox_norm']=[float(row[k]) for k in ['x1','y1','x2','y2']]
        p=ROOT/x['rel_path'];x['media_sha256']=_sha256(p)
        shutil.copy2(p,media/p.name);items.append(x)
    manifest=dict(batch_id='e4a_pilot',videos=items,source_manifest_sha256=_sha256(mp),
        author_metadata_sha256=_sha256(ROOT/'data_raw/accident/public_selected/metadata-real.csv'))
    write_new(code/'pilot_manifest.json',manifest);write_new(out/'pilot_manifest.json',manifest)
    hashes={p.relative_to(code).as_posix():_sha256(p) for p in code.rglob('*') if p.is_file()}
    write_new(out/'bundle_hashes.json',hashes)
    # Tests must import from the actual portable bundle and an unrelated cwd.
    tests=subprocess.run([sys.executable,'-X','utf8','-B','-m','unittest','tests.test_e4_governance','tests.test_e4_extraction','-v'],cwd=ROOT,capture_output=True)
    (out/'unit_tests.log').write_bytes(tests.stdout+tests.stderr)
    if tests.returncode:raise RuntimeError('Unit tests failed')
    isolated=subprocess.run([sys.executable,'-X','utf8','-B',str(code/'scripts/kaggle_e4_extract_worker.py'),'--help'],
        cwd=RUNTIME,capture_output=True,env={k:v for k,v in os.environ.items() if k!='PYTHONPATH'})
    (out/'isolated_import.log').write_bytes(isolated.stdout+isolated.stderr)
    if isolated.returncode:raise RuntimeError('Isolated bundle import failed')
    write_new(out/'preflight.json',dict(unit_tests_passed=True,isolated_import_passed=True,
        requirements_sha256=_sha256(req),bundle_files=len(hashes),runtime=str(RUNTIME)))
    print(str(RUNTIME),flush=True)


def smoke():
    code=RUNTIME/'code';out=output_path(ROOT,'system_evidence',VERSION)
    p=subprocess.run([sys.executable,'-X','utf8','-u','-B',str(code/'scripts/kaggle_e4_extract_worker.py'),
        '--manifest',str(code/'pilot_manifest.json'),'--media-roots',str(RUNTIME/'media'),
        '--out-dir',str(RUNTIME/'smoke_outputs'),'--device','0'],cwd=RUNTIME,capture_output=True,
        env={k:v for k,v in os.environ.items() if k!='PYTHONPATH'})
    (out/'isolated_video_smoke.log').write_bytes(p.stdout+p.stderr)
    print(p.stdout.decode('utf-8',errors='replace')[-2500:],flush=True)
    if p.returncode:raise RuntimeError(p.stderr.decode('utf-8',errors='replace')[-2500:])
    summary=json.loads((RUNTIME/'smoke_outputs/extraction_summary.json').read_text())
    write_new(out/'local_smoke_summary.json',summary)
    print('LOCAL_SMOKE_PASSED',len(summary['videos']),sum(x['frames'] for x in summary['videos']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['stage','smoke'])
    a=p.parse_args();stage() if a.action=='stage' else smoke()
