"""Verify frozen B0/B1 strict C scoring matches the immutable corrected v036 protocol."""
from pathlib import Path
import json
import gzip
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_active_scope import FINAL
from src.e4_artifacts import write_new,sha,log
from src.e4_replay import score_video,metrics
from scripts.evaluate_e4_factors import baseline_predictions

def main():
    base=ROOT/'outputs/final_evaluation/v033_locked_final_results/locked_manifests'
    c=json.loads((base/'cohort_c_independent_car_to_car.json').read_text(encoding='utf-8'))
    ids={x['video_id'] for x in c['positives_video_level']+c['negatives']}
    items=[x for x in json.loads((base/'unique_eval_videos_manifest.json').read_text(encoding='utf-8'))['videos']
        if x['video_id'] in ids and (x['scope_class']!='car_to_car_collision' or x.get('strict_event_eligible'))]
    reference=ROOT/'outputs/research_planning/v036_parity_and_e4_preparation/phase_a_corrected_b0_b1_results.json'
    expected=json.loads(reference.read_text(encoding='utf-8'))['corrected'];scored={k:[] for k in ['B0','B1']}
    for item in items:
        rows=[]
        with gzip.open(FINAL/'final_scores'/(item['video_id']+'.jsonl.gz'),'rt',encoding='utf-8') as f:
            for line in f:
                row=json.loads(line);rows.append({k:row[k] for k in ['frame_index','timestamp_s','B0','B1']})
        for method in scored:scored[method].append(score_video(item,rows,baseline_predictions(rows,method)))
    result={};ok=True
    for method,values in scored.items():
        actual=metrics(values);old=expected[method+'_scene_quiet30']['cohort_c_strict_combined_neg_76']
        keys=['tp','fp','fn','censored','duplicates','evaluable_events']
        counts={key:dict(actual=actual[key],expected=old[key],matched=actual[key]==old[key]) for key in keys}
        delta=actual['false_alerts_per_hour']-old['false_alerts_per_hour']
        matched=all(v['matched'] for v in counts.values()) and abs(delta)<1e-4;ok=ok and matched
        result[method]=dict(matched=matched,counts=counts,fp_per_hour_delta=delta,
            negative_seconds_delta=actual['labeled_negative_seconds']-old['labeled_negative_seconds'],actual=actual)
    report=dict(status='PASSED' if ok else 'PARITY_MISMATCH',strict_videos=len(items),reference_sha256=sha(reference),
        rate_tolerance=1e-4,reason_for_rate_tolerance='Stored cache PTS rounded to six decimals versus original exact source-FPS times; event counts must match exactly.',methods=result)
    write_new(FINAL/'v036_baseline_protocol_parity.json',report)
    log(ROOT,'Đối soát frozen B0/B1 evaluator C với v036 Phase A: '+report['status']+'; '+json.dumps({k:dict(counts=v['counts'],fp_per_hour_delta=v['fp_per_hour_delta']) for k,v in result.items()})+'. Không thay model/threshold hoặc kết quả v036.')
    print(json.dumps(report,indent=2),flush=True)
    if not ok:raise RuntimeError('Protocol parity requires investigation before final completion')

if __name__=='__main__':main()
