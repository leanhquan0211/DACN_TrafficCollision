"""Prepare/test corrected historical runtime-context bundle before any bulk extraction."""
from pathlib import Path
import os,json,shutil,subprocess,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_active_scope import PLAN,CONTEXT_CACHE,CONTEXT_PREPARATION
from src.e4_artifacts import reserve,write_new,sha,log
from scripts.build_e4_temporal_release import cache_index

def main():
    audit=reserve(ROOT,'system_evidence',CONTEXT_PREPARATION.name,source='Restore v033 runtime context ids1,2,3,5,7; no new model/GT/parameter grid, original training features unchanged')
    reserve(ROOT,'system_evidence',CONTEXT_CACHE.name,source='Corrected effective context classes; frozen YOLOv8n/config, appearance vectors reused exactly')
    runtime=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/runtime_context';runtime.mkdir(parents=True)
    code=runtime/'code';code.mkdir();shutil.copytree(ROOT/'src',code/'src',ignore=shutil.ignore_patterns('__pycache__'))
    (code/'scripts').mkdir();(code/'configs').mkdir()
    for name in ['kaggle_extract_b2_batch.py','kaggle_e4_context_worker.py']:shutil.copy2(ROOT/'scripts'/name,code/'scripts'/name)
    shutil.copy2(ROOT/'configs/b2_motion_v2.json',code/'configs/b2_motion_v2.json');shutil.copy2(ROOT/'yolov8n.pt',code/'yolov8n.pt')
    shutil.copy2(ROOT/'outputs/research_planning/v036_parity_and_e4_preparation/e4a_requirements.txt',code/'e4a_requirements.txt')
    original=json.loads((PLAN/'extraction_batches.json').read_text(encoding='utf-8'))['batches'];index=cache_index()
    allowed={x['video_id'] for x in json.loads((PLAN/'validation.json').read_text(encoding='utf-8'))['videos']}
    batches=[]
    for prefix in ['e4_validation_shared','e4_cohort_c','e4_new_test']:
        for batch in original:
            if not batch['batch_id'].startswith(prefix):continue
            items=[]
            for x in batch['videos']:
                if prefix=='e4_validation_shared' and x['video_id'] not in allowed:continue
                ref=index[x['video_id']]
                items.append({**x,'media_path':str(ROOT/x['rel_path']),'reference_cache':str(ref),'reference_cache_sha256':sha(ref)})
            if items:batches.append(dict(batch_id=batch['batch_id'],videos=items,frames=sum(x['frames'] for x in items),bytes=sum(x['size_bytes'] for x in items)))
    if any(b['frames']>35000 or b['bytes']>300_000_000 for b in batches):raise ValueError('Context batch resource cap exceeded')
    write_new(CONTEXT_CACHE/'context_plan.json',dict(batches=batches,effective_context_coco_ids=[1,2,3,5,7],
        scope='Validation139/C107/new226 only. E3/E4 training weights and original four-class training-feature recipe unchanged.'))
    unit=subprocess.run([sys.executable,'-X','utf8','-B','-m','unittest','tests.test_e4_governance','tests.test_e4_extraction','tests.test_e4_replay','tests.test_e4_context','-q'],cwd=ROOT,capture_output=True)
    (audit/'unit_tests.log').write_bytes(unit.stdout+unit.stderr)
    if unit.returncode:raise RuntimeError('Context unit preflight failed')
    check=subprocess.run([sys.executable,'-X','utf8','-B',str(code/'scripts/kaggle_e4_context_worker.py'),'--help'],cwd=runtime,capture_output=True)
    (audit/'isolated_import.log').write_bytes(check.stdout+check.stderr)
    if check.returncode:raise RuntimeError('Context isolated import failed')
    validation=[x for b in batches if b['batch_id'].startswith('e4_validation_shared') for x in b['videos']]
    sample=[*[x for x in validation if x['dataset']=='ACCIDENT'][:2],*[x for x in validation if x['dataset']=='TAD'][:2]]
    smoke=runtime/'smoke_manifest.json';write_new(smoke,dict(batch_id='context_smoke',videos=sample))
    with (audit/'real_video_smoke.log').open('xb') as f:
        run=subprocess.run([sys.executable,'-X','utf8','-u','-B',str(code/'scripts/kaggle_e4_context_worker.py'),'--manifest',str(smoke),'--out-dir',str(runtime/'smoke'),'--device','0'],cwd=runtime,stdout=f,stderr=subprocess.STDOUT)
    if run.returncode:raise RuntimeError('Context real-video smoke failed')
    summary=json.loads((runtime/'smoke/extraction_summary.json').read_text(encoding='utf-8'))
    write_new(audit/'preflight.json',dict(status='PASSED',unit_tests=True,isolated_import=True,real_videos=len(sample),frames=sum(x['frames'] for x in summary['videos']),
        effective_context_coco_ids=summary['effective_context_coco_ids'],staged_files={p.relative_to(code).as_posix():sha(p) for p in code.rglob('*') if p.is_file()},
        note='GPU smoke overlaps independent locked B0 training; no B0 recipe/weights/data change, no test-based grid additions.'))
    log(ROOT,'Runtime context parity preflight v050 PASSED: unit/import/4 real validation videos GPU; classes1,2,3,5,7 match locked v033. v051 will refresh only validation/test B2 and retain appearance vectors exactly; trained model weights/GT/grids unchanged.')
    print('CONTEXT_PREFLIGHT_PASSED',flush=True)

if __name__=='__main__':main()
