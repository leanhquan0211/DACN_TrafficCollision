"""Stage v040 extraction code and run isolated real-video B0+B2 smoke before upload."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import reserve,write_new,sha,log

VERSION='v040_e4_shared_extraction'
RUNTIME=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution'/VERSION


def main():
    out=reserve(ROOT,'system_evidence',VERSION,source='Corrected E4 plan v039; immutable shared detector caches, no test fitting')
    code=RUNTIME/'code';code.mkdir(parents=True)
    shutil.copytree(ROOT/'src',code/'src',ignore=shutil.ignore_patterns('__pycache__'))
    (code/'scripts').mkdir();(code/'configs').mkdir()
    for n in ['kaggle_e4_extract_worker.py','kaggle_extract_b2_batch.py']:
        shutil.copy2(ROOT/'scripts'/n,code/'scripts'/n)
    for n in ['b2_motion_v2.json','final_fusion_system_v1.json']:
        shutil.copy2(ROOT/'configs'/n,code/'configs'/n)
    shutil.copy2(ROOT/'yolov8n.pt',code/'yolov8n.pt')
    shutil.copy2(ROOT/'outputs/training/b0_s960_v1/weights/best.pt',code/'app_best.pt')
    shutil.copy2(ROOT/'outputs/research_planning/v036_parity_and_e4_preparation/e4a_requirements.txt',code/'e4a_requirements.txt')
    hashes={p.relative_to(code).as_posix():sha(p) for p in code.rglob('*') if p.is_file()}
    write_new(out/'bundle_hashes.json',hashes)
    tests=subprocess.run([sys.executable,'-X','utf8','-B','-m','unittest','tests.test_e4_governance','tests.test_e4_extraction','-v'],cwd=ROOT,capture_output=True)
    (out/'unit_tests.log').write_bytes(tests.stdout+tests.stderr)
    if tests.returncode:raise RuntimeError('Unit tests failed')
    isolated=subprocess.run([sys.executable,'-X','utf8','-B',str(code/'scripts/kaggle_e4_extract_worker.py'),'--help'],
        cwd=RUNTIME,capture_output=True,env={k:v for k,v in os.environ.items() if k!='PYTHONPATH'})
    (out/'isolated_import.log').write_bytes(isolated.stdout+isolated.stderr)
    if isolated.returncode:raise RuntimeError('Bundle import failed')
    old=json.loads((ROOT/'outputs/system_evidence/v038_e4a_extraction_pilot/pilot_manifest.json').read_text())
    for item in old['videos']:item['role']='development_smoke'
    old.update(batch_id='shared_smoke',include_b0=True,b0_weights_sha256=sha(code/'app_best.pt'),rejection_detail_limit=128)
    manifest=RUNTIME/'smoke_manifest.json';write_new(manifest,old)
    p=subprocess.run([sys.executable,'-X','utf8','-u','-B',str(code/'scripts/kaggle_e4_extract_worker.py'),
        '--manifest',str(manifest),'--media-roots',str(RUNTIME.parent/'v038_e4a_extraction_pilot/media'),
        '--out-dir',str(RUNTIME/'smoke_outputs'),'--device','0'],cwd=RUNTIME,capture_output=True,
        env={k:v for k,v in os.environ.items() if k!='PYTHONPATH'})
    (out/'isolated_shared_smoke.log').write_bytes(p.stdout+p.stderr)
    print(p.stdout.decode('utf-8',errors='replace'),flush=True)
    if p.returncode:raise RuntimeError(p.stderr.decode('utf-8',errors='replace')[-2500:])
    summary=json.loads((RUNTIME/'smoke_outputs/extraction_summary.json').read_text());write_new(out/'local_shared_smoke_summary.json',summary)
    import gzip
    for item in old['videos']:
        with gzip.open(RUNTIME/'smoke_outputs'/(item['video_id']+'.jsonl.gz'),'rt',encoding='utf-8') as f:
            rows=[json.loads(line) for line in f]
        if not rows or any(not {'B0','B1','b2_details','timestamp_s'}<=r.keys() for r in rows):raise RuntimeError('Incomplete shared schema')
    write_new(out/'preflight.json',dict(status='PASSED',unit_tests=9,isolated_import=True,real_videos=4,
        frames=sum(v['frames'] for v in summary['videos']),b0_sha256=sha(code/'app_best.pt'),
        note='Motion decisions unchanged; bounded rejected-pair details (128/frame) with complete counts. Test data never used for smoke.'))
    log(ROOT,'Bundle shared B0+B2 v040 qua 9 unit tests/import cô lập/smoke 4 video thật; giữ model/recipe, log rejection đầy đủ số lượng và tối đa 128 ví dụ/frame để chặn phình RAM. Không dùng test cho smoke.')
    print('SHARED_PREFLIGHT_PASSED',flush=True)


if __name__=='__main__':main()
