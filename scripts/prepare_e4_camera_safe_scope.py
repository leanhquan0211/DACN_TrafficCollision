"""Exclude uncertain/protected-camera UA development data before any final test scoring."""
from pathlib import Path
import json
import sys
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import reserve,write_new,sha,log
from src.e4_active_scope import PLAN
from src.e4_governance import source_key

def main():
    old=ROOT/'outputs/data_audits/v039_e4_corrected_data_plan'
    audit=reserve(ROOT,'data_audit','v045_e4_legacy_camera_governance',source='Direct atlas review before final scoring; distinguish source-video IDs from camera identity')
    write_new(audit/'camera_decision.json',dict(status='EXCLUDE_ALL_UA_DEVELOPMENT_CONSERVATIVELY',
        evidence=[dict(path=f'outputs/data_audits/v037_e4_screening_and_split/camera_atlas_{n:02d}.jpg',sha256=sha(ROOT/f'outputs/data_audits/v037_e4_screening_and_split/camera_atlas_{n:02d}.jpg')) for n in range(1,6)],
        confirmed='MVI_20032 training and MVI_20033 Cohort C show the same road/median/camera view. MVI_20011/20012 share the bus-stop corridor with other protected sequences.',
        uncertainty='New 39271/39311/39361/39401 show bus-stop/roundabout/intersection scenes that cannot be certified independent of protected PTZ camera sites from sequence IDs or sampled views alone. Do not assert that every pair is proven identical.',
        decision='Exclude every UA-DETRAC video from new training and validation, including inherited curated negatives and both B0 arms. Keep the originally planned two UA test videos. Other six screened new sequences remain unused for model development.',
        tradeoff='No independent UA validation camera available in the checked pool. UA validation FP/hour is NA; selection uses TAD negatives. UA test remains locked for final generalization measurement.',
        preserved=['v039','processed/v001_e4_temporal_data_scaling','T0/B3 v004 and v005','v041'],test_metrics_read=0))
    out=reserve(ROOT,'data_audit',PLAN.name,source='Camera-safe successor to v039; all UA development sources excluded, original test unchanged')
    counts={};removed=[];splits={}
    for role in ['training','validation','new_test']:
        value=json.loads((old/(role+'.json')).read_text(encoding='utf-8'))
        items=value['videos'];kept=items if role=='new_test' else [x for x in items if x['dataset']!='UA-DETRAC']
        removed.extend(dict(role=role,video_id=x['video_id'],reason='camera_independence_not_certified_against_protected_cohorts') for x in items if x not in kept)
        value.update(videos=kept,governance='v045 conservative camera decision; no UA train/validation')
        write_new(out/(role+'.json'),value);splits[role]=kept
        counts[role]=dict(videos=len(kept),datasets=dict(Counter(x['dataset'] for x in kept)))
    for name in ['cache_sources.json','extraction_batches.json']:
        write_new(out/name,json.loads((old/name).read_text(encoding='utf-8')))
    keys={role:{source_key(x) for x in values} for role,values in splits.items()}
    assert not(keys['training']&keys['validation'] or keys['training']&keys['new_test'] or keys['validation']&keys['new_test'])
    write_new(out/'removed_development_videos.json',removed)
    write_new(out/'plan_summary.json',dict(status='LOCKED_CAMERA_SAFE_DEVELOPMENT_SPLITS',counts=counts,
        strict_temporal_new_test_videos=sum(x['strict_temporal_independent_eligible'] for x in splits['new_test']),
        previous_plan_sha256=sha(old/'plan_summary.json'),camera_decision_sha256=sha(audit/'camera_decision.json'),
        train_val_test_source_overlaps=0,ua_train_validation_videos=0,ua_validation_fp_per_hour=None,
        extraction_note='Reuse immutable v040 caches/21 original transport batches. Cache presence never authorizes inclusion in training; only the filtered training/validation manifests do.',
        exposure_note='Frozen B0/E3 historical exposure remains disclosed; corrected clean-source models do not rewrite historical results.'))
    log(ROOT,'Khóa camera-safe scope mới v046: '+json.dumps(counts,ensure_ascii=False)+'. Loại 6 UA train + 1 UA val; new test 226 giữ nguyên. Giữ nguyên 32 protected và các run chuẩn bị; dữ liệu/weights/selection cuối dùng version mới, không ghi đè. UA FP/giờ validation là NA, chọn bằng TAD; chưa chấm test.')
    print(json.dumps(counts,indent=2))

if __name__=='__main__':main()
