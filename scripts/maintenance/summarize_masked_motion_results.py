"""Summarize already-computed scalar reports; never re-score or fit locally."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import argparse
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import sha,write_new,log
from src.storage_paths import output_path


def main(version='v101'):
    out=output_path(ROOT,'shared_evaluation','v104_regularized_scene_linear_probe' if version=='v104' else 'v101_masked_motion_background_calibration')
    latest_path=out/('kaggle_outputs/results/study/final/final_report.json' if version=='v104' else 'final_kaggle_outputs/results/study/final/final_report.json');latest=json.loads(latest_path.read_text(encoding='utf-8'))
    old_path=ROOT/'outputs/shared_evaluations/v053_e4_locked_context_final/final_comparison_report.json';old=json.loads(old_path.read_text(encoding='utf-8'))
    reports={'v096':ROOT/'outputs/shared_evaluations/v096_generic_confirmed_camera_fix/final_kaggle_outputs/results/study/final/final_report.json','v098':ROOT/'outputs/shared_evaluations/v098_causal_local_salience_study/kaggle_outputs/results/study/final/final_report.json','v101':ROOT/'outputs/shared_evaluations/v101_masked_motion_background_calibration/final_kaggle_outputs/results/study/final/final_report.json'}
    if version=='v104':reports['v104']=latest_path
    fields=['tp','fp','fn','precision','recall','f1','false_alerts_per_hour','labeled_negative_seconds'];tables={}
    for cohort in ['v033_cohort_c_strict','e4_new_test_full']:
        table={}
        for name in ['E3_v033_original_reference','E3','E4a','E4b','E4c','E4d','B0_control','B0_hardneg']:
            if name in old['tables'][cohort]:table[name]={k:old['tables'][cohort][name][k] for k in fields}
        for version,path in reports.items():
            r=json.loads(path.read_text(encoding='utf-8'))
            for profile in ['Primary','Secondary']:table[version+'_'+profile]={k:r['cohorts'][cohort][profile][k] for k in fields}
        tables[cohort]=table
    final=latest['cohorts'];selection=latest['validation'];factors={}
    for cohort in ['v033_cohort_c_strict','e4_new_test_full']:
        factors[cohort]={name:{k:m[k] for k in fields} for name,m in final[cohort].items() if name.startswith('diagnostic__')}
    summary=dict(status='COMPARISON_OF_ACTUALLY_COMPUTED_RESULTS',target_met=latest['target_met'],tables=tables,all_val_selected_factor_profiles=factors,selection=selection,sources_sha256={str(p.relative_to(ROOT)):sha(p) for p in [old_path,*reports.values()]},comparability='Preserve raw historical results. Original v033 vs replay differs in runtime and slight exposure rounding; new pipelines/caches/data/head recipes differ. Only withinv101 paired2x2 contrasts isolate derivative/BG factors. No test-best diagnostic profile promoted.',platform='v096/v098/v101 heads and evaluations Kaggle CPU, original immutable cache Kaggle T4. Historical B0 control/hardneg training LOCAL; never relabel as Kaggle.',camera_scope='Knownbg41/Cbg1 overlap affects historical B0/E3-derived comparisons. v101 dropsbg41 and allB0 input/gates; global camera/pretraining independence provisional. Cohorts already consumed.',quality_scope='Strict eventF1>.50 on BOTH full requested cohorts for a validation-locked Primary or Secondary. No accuracy/220subset/diagnostic best-row substitution. Sparse outside-point frames unknown; originalGT/+0.50/fullnormalexposure/uncappedFSM preserved.')
    write_new(out/'comparison_with_previous_runs.json',summary)
    for cohort,rows in tables.items():
        print(cohort)
        for name,m in rows.items():print(name,m['tp'],m['fp'],m['fn'],round(m['f1']*100,4),round(m['false_alerts_per_hour'],4))
    log(ROOT,version+' đã tổng hợp bảng scalar E3/E4a/b/c/d+B0control/hardneg và các lượt Kaggle mới trên C102/new226, từ report thực nguyên trạng: comparison_with_previous_runs.json. Target_met='+str(latest['target_met'])+'. Không chạy lại evaluator/tensor/training tại laptop; không đổi tên kết quả B0 LOCAL lịch sử thành Kaggle. Từng factor/control giữ diagnostic với cấu hình chọn trên VAL, không chọn hàng test-best làm Final.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--version',choices=['v101','v104'],default='v101');main(p.parse_args().version)
