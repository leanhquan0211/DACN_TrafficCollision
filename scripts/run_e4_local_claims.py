"""Run specifically claimed E4 cache batches on tested local GPU, never overlap Kaggle jobs."""
from __future__ import annotations
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha,log
RUNTIME=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/v040_e4_shared_extraction'
OUT=ROOT/'outputs/system_evidence/v040_e4_shared_extraction'


def run():
    batches=json.loads((RUNTIME/'local_claims.json').read_text(encoding='utf-8'))['batches']
    prior_appearance={}
    for part in [1,2]:
        path=Path(os.environ['LOCALAPPDATA'])/f'DACN_v036_parity/outputs/part{part}/b0_b1_frame_scores_part{part}.jsonl.gz'
        if path.exists():
            with gzip.open(path,'rt',encoding='utf-8') as f:
                for line in f:
                    value=json.loads(line);prior_appearance[value['video_id']]=value
    for batch in batches:
        bid=batch['batch_id'];target=OUT/'batches'/bid
        if (target/'verified_summary.json').exists():continue
        local=RUNTIME/'local_runs'/bid;local.mkdir(parents=True,exist_ok=True)
        manifest=local/'manifest.json'
        payload={**batch,'rejection_detail_limit':128,'b0_weights_sha256':sha(RUNTIME/'code/app_best.pt')}
        reuse_appearance=all(x.get('role')=='cohort_c' and x['video_id'] in prior_appearance for x in batch['videos'])
        if reuse_appearance:payload['include_b0']=False
        if payload.get('include_b0'):
            old=json.loads((ROOT/'outputs/data_audits/v039_e4_corrected_data_plan/cache_sources.json').read_text(encoding='utf-8'))
            for item in payload['videos']:
                if item['video_id'] in old:
                    dest=RUNTIME/'legacy_input_cache'/(item['video_id']+'.jsonl.gz');dest.parent.mkdir(exist_ok=True)
                    if not dest.exists():
                        with (ROOT/old[item['video_id']]).open('rb') as fi,gzip.open(dest,'wb') as fo:shutil.copyfileobj(fi,fo)
                    item['prior_cache_file']='legacy_input_cache/'+dest.name
        if not manifest.exists():write_new(manifest,payload)
        else:
            if json.loads(manifest.read_text(encoding='utf-8'))!=payload:raise ValueError('Local claim changed')
        for x in batch['videos']:
            if sha(ROOT/x['rel_path'])!=x['media_sha256']:raise ValueError('Media changed')
        parents=sorted({str((ROOT/x['rel_path']).parent) for x in batch['videos']})
        cache=local/'cache'
        if not(cache/'extraction_summary.json').exists():
            with (local/'worker.log').open('xb') as stream:
                p=subprocess.run([sys.executable,'-X','utf8','-u','-B',str(RUNTIME/'code/scripts/kaggle_e4_extract_worker.py'),
                    '--manifest',str(manifest),'--media-roots',*parents,'--out-dir',str(cache),'--device','0'],cwd=RUNTIME,
                    stdout=stream,stderr=subprocess.STDOUT)
            if p.returncode:raise RuntimeError('Local cache worker failed; inspect '+str(local/'worker.log'))
        summary=json.loads((cache/'extraction_summary.json').read_text(encoding='utf-8'))
        if summary['errors'] or summary['manifest_sha256']!=sha(manifest):raise ValueError('Failed/wrong local output')
        if {x['video_id'] for x in summary['videos']}!={x['video_id'] for x in batch['videos']}:raise ValueError('Incomplete local batch')
        total=0
        for item in summary['videos']:
            p=cache/(item['video_id']+'.jsonl.gz')
            if sha(p)!=item['cache_sha256']:raise ValueError('Bad local cache SHA')
            previous=-1.;count=0
            with gzip.open(p,'rt',encoding='utf-8') as f:
                for line in f:
                    row=json.loads(line)
                    if row['frame_index']!=count or row['timestamp_s']<=previous:raise ValueError('Noncausal local cache')
                    previous=row['timestamp_s'];count+=1
            if count!=item['frames']:raise ValueError('Local frame mismatch')
            total+=count
        target.mkdir(parents=True,exist_ok=False)
        if reuse_appearance:
            for item in summary['videos']:
                old=prior_appearance[item['video_id']];original=old['frames'];source=cache/(item['video_id']+'.jsonl.gz')
                if len(original)!=item['frames']:raise ValueError('Frozen v036 appearance frame count mismatch')
                with gzip.open(source,'rt',encoding='utf-8') as f,gzip.open(target/source.name,'xt',encoding='utf-8') as dest:
                    for n,line in enumerate(f):
                        row=json.loads(line);a=original[n]
                        if a['frame_index']!=row['frame_index'] or abs(a['timestamp_s']-row['timestamp_s'])>1e-5:raise ValueError('Frozen appearance PTS mismatch')
                        row['B0']=dict(active=a['b0_active'],max_confidence=a['b0_max_conf'],boxes=[])
                        row['B1']=dict(active=a['b1_kofn_on'],kofn_on=a['b1_kofn_on'],ema_score=a['b1_ema'],boxes_at_frame=[])
                        dest.write(json.dumps(row,separators=(',',':'))+'\n')
                item['cache_sha256']=sha(target/source.name)
            summary['appearance_reuse']='locked v036 Phase A per-frame B0/B1; no appearance re-inference; no bbox exports available'
            write_new(target/'extraction_summary.json',summary)
        else:
            for p in cache.iterdir():shutil.copy2(p,target/p.name)
        shutil.copy2(local/'worker.log',target/'worker.log')
        report=dict(status='VERIFIED',platform='LOCAL_GPU',gpu=summary['gpu'],videos=len(batch['videos']),frames=total,
            elapsed_s=summary['elapsed_s'],fps=total/summary['elapsed_s'],manifest_sha256=sha(manifest))
        if reuse_appearance:report['appearance_reused_from']='v036 Phase A locked frame scores'
        write_new(target/'verified_summary.json',report)
        log(ROOT,'Local fallback '+bid+' VERIFIED: '+json.dumps(report,ensure_ascii=False)+'. Cùng bundle/recipe đã smoke, không gọi đây là phép đo T4 hoặc benchmark streaming.')
        print(json.dumps(report),flush=True)


def main():
    import psutil
    lock=RUNTIME/'local_worker.lock'
    if lock.exists():
        old=json.loads(lock.read_text(encoding='utf-8'))
        try:
            proc=psutil.Process(old['pid'])
            live=proc.is_running() and abs(proc.create_time()-old.get('created',proc.create_time()))<1
        except psutil.NoSuchProcess:live=False
        if live:raise RuntimeError('An E4 local worker is already active; no duplicate inference')
        lock.unlink()
    with lock.open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),created=psutil.Process().create_time()),f)
    try:run()
    finally:
        if lock.exists() and json.loads(lock.read_text())['pid']==os.getpid():lock.unlink()


if __name__=='__main__':main()
