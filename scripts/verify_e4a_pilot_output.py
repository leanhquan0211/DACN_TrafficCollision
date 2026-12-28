"""Fetch only minimal E4a pilot outputs, verify completeness/schema/provenance."""
from __future__ import annotations
import gzip
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.kaggle_manager import _run_kaggle
from scripts.kaggle_extract_b2_batch import _sha256
from src.storage_paths import output_path


def main():
    kernel='laqun0211/dacn-e4a-pilot-v038'
    state=_run_kaggle(['kernels','status',kernel])
    if 'kernelworkerstatus.complete' not in state.stdout.lower():
        print('NOT_COMPLETE',state.stdout,flush=True);return
    out=output_path(ROOT,'system_evidence','v038_e4a_extraction_pilot')
    if (out/'kaggle_pilot_verification.json').exists():raise FileExistsError('Already verified; do not overwrite')
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/v038_e4a_extraction_pilot'
    download=stage/'verified_download'
    result=_run_kaggle(['kernels','output',kernel,'-p',str(download),'--file-pattern',r'(extraction_summary\.json|\.jsonl\.gz|\.log)$','-q'])
    summaries=list(download.rglob('extraction_summary.json'))
    if len(summaries)!=1:raise RuntimeError('Missing/ambiguous summary')
    summary=json.loads(summaries[0].read_text());manifest=json.loads((stage/'code/pilot_manifest.json').read_text())
    expected={x['video_id'] for x in manifest['videos']}
    if summary['errors'] or {x['video_id'] for x in summary['videos']}!=expected:raise RuntimeError('Incomplete/failed pilot')
    if summary['manifest_sha256']!=_sha256(stage/'code/pilot_manifest.json'):raise RuntimeError('Wrong manifest')
    for key in ['config_sha256','weights_sha256']:
        if summary[key]!=json.loads((out/'local_smoke_summary.json').read_text())[key]:raise RuntimeError('Wrong frozen config/weights')
    results=[]
    for x in summary['videos']:
        paths=list(download.rglob(x['video_id']+'.jsonl.gz'))
        if len(paths)!=1 or _sha256(paths[0])!=x['cache_sha256']:raise RuntimeError('Cache SHA mismatch')
        with gzip.open(paths[0],'rt',encoding='utf-8') as f:rows=[json.loads(line) for line in f]
        if len(rows)!=x['frames'] or not rows:raise RuntimeError('Frame count mismatch')
        if [row['frame_index'] for row in rows]!=list(range(len(rows))):raise RuntimeError('Frame discontinuity')
        if any(b['timestamp_s']<=a['timestamp_s'] for a,b in zip(rows,rows[1:])):raise RuntimeError('Invalid timestamp order')
        if any(not {'tracks','candidates','pair_rejections'}<=row['b2_details'].keys() for row in rows):raise RuntimeError('Missing frame/pair evidence')
        with gzip.open(stage/'smoke_outputs'/(x['video_id']+'.jsonl.gz'),'rt',encoding='utf-8') as f:local=[json.loads(line) for line in f]
        exact=sum(a==b for a,b in zip(local,rows));candidate_match=sum([c['track_ids'] for c in a['b2_details']['candidates']]==[c['track_ids'] for c in b['b2_details']['candidates']] for a,b in zip(local,rows))
        if len(local)!=len(rows):raise RuntimeError('Local/Kaggle decoded frame count differs')
        results.append(dict(video_id=x['video_id'],frames=len(rows),exact_local_frame_matches=exact,
            candidate_identity_frame_matches=candidate_match,media_sha256=x['media_sha256']))
    # Copy verified immutable evidence only; runtime/download state stays local.
    target=out/'kaggle_outputs';target.mkdir(exist_ok=False)
    for p in download.rglob('*'):
        if p.is_file():
            if not(p.name.endswith(('.jsonl.gz','.log')) or p.name=='extraction_summary.json'):raise RuntimeError('Unexpected fetched output')
            dest=target/p.relative_to(download);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    report=dict(status='SCHEMA_AND_PROVENANCE_PASSED',kernel_status=state.stdout,videos=results,
        frames=sum(x['frames'] for x in results),errors=summary['errors'],elapsed_s=summary['elapsed_s'],
        note='Numeric parity and candidate identity counts reported explicitly; do not infer bitwise equivalence across GPU/library environments.')
    with (out/'kaggle_pilot_verification.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
