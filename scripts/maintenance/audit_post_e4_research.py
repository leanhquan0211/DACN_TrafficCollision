"""Read-only CPU diagnostics for the post-E4 research decision; never trains."""
from __future__ import annotations

from collections import Counter, defaultdict
import datetime
import gzip
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.e4_artifacts import sha, write_new
from src.e4_active_scope import VALIDATION, PLAN, TEMPORAL_RELEASE
from src.e4_replay import CandidateGate, replay, score_video, metrics
from scripts.evaluate_e4_factors import validation_items

OUT = ROOT / 'outputs/data_audits/v057_post_e4_research_audit'


def distribution(values):
    values = sorted(values)
    if not values:
        return {'n': 0}
    return dict(n=len(values), minimum=values[0], median=statistics.median(values),
                p10=values[int((len(values)-1)*.1)], p90=values[int((len(values)-1)*.9)], maximum=values[-1])


def main():
    if not (OUT/'artifact_identity.json').is_file():
        raise RuntimeError('Reserve research audit through storage_paths/registry first')
    target = OUT/'validation_pipeline_diagnostics.json'
    if target.exists():
        raise FileExistsError(target)
    lock = json.loads((VALIDATION/'selection_lock.json').read_text(encoding='utf-8'))
    items = validation_items()
    original = {x['video_id']:x for x in json.loads((PLAN/'validation.json').read_text(encoding='utf-8'))['videos']}
    scored = []; cases = []; counters = Counter(); dt_by_dataset = defaultdict(list)
    inputs = {}; total_frames = 0
    for number, item in enumerate(items, 1):
        path = VALIDATION/'validation_scores'/(item['video_id']+'.jsonl.gz')
        inputs[path.relative_to(ROOT).as_posix()] = sha(path)
        with gzip.open(path, 'rt', encoding='utf-8') as handle:
            rows = [json.loads(line) for line in handle]
        total_frames += len(rows)
        assert [r['frame_index'] for r in rows] == list(range(len(rows))), item['video_id']
        pts = [r['timestamp_s'] for r in rows]
        assert all(b > a for a,b in zip(pts,pts[1:])), item['video_id']
        dt_by_dataset[item['dataset']].extend(b-a for a,b in zip(pts,pts[1:]))
        prediction = replay(rows, **lock['primary'])
        result = score_video(item, rows, prediction)
        scored.append(result)
        for row in rows:
            for flag in ['candidate_cap_reached','track_cap_reached']:
                counters[flag+'_frames'] += bool(row['b2_details'].get(flag))
        if result['label'] == 'negative':
            continue
        onset = result['onset']; end = pts[onset]+.5
        window = [r for r in rows if pts[onset] <= r['timestamp_s'] <= end+1e-8]
        gate = CandidateGate(lock['primary']['candidate'])
        eligible = {r['frame_index']:gate.step(r) for r in rows}
        spec = dict(video_id=item['video_id'], dataset=item['dataset'], onset_frame=onset,
                    public_onset_frame=original[item['video_id']].get('accident_frame'),
                    onset_s=pts[onset], censored=bool(result['methods']['m']['censored']),
                    strict_tp=bool(result['methods']['m']['matches']),
                    at_least_two_observed_tracks=any(sum(t.get('observed',True) for t in r['b2_details']['tracks'])>=2 for r in window),
                    any_B2_candidate=any(r['b2_details']['candidates'] for r in window),
                    any_model_score=any(r['model_scores'][lock['primary']['tag']] for r in window))
        spec['any_eligible_score'] = any(any(tuple(s['track_ids']) in eligible[r['frame_index']] for s in r['model_scores'][lock['primary']['tag']]) for r in window)
        spec['any_raw_high_score'] = any(any(s['score']>=lock['primary']['high'] for s in r['model_scores'][lock['primary']['tag']]) for r in window)
        spec['any_eligible_high_score'] = any(any(s['score']>=lock['primary']['high'] and tuple(s['track_ids']) in eligible[r['frame_index']] for s in r['model_scores'][lock['primary']['tag']]) for r in window)
        spec['any_F0_high_score'] = any(r['B1']['kofn_on'] and any(s['score']>=lock['primary']['high'] and tuple(s['track_ids']) in eligible[r['frame_index']] for s in r['model_scores'][lock['primary']['tag']]) for r in window)
        spec['preimpact_events'] = sum(e['timestamp_s']<pts[onset] for e in prediction['events'])
        spec['unknown_alerts'] = sum(a['classification']=='unknown' for a in result['methods']['m']['alerts'])
        cases.append(spec)
        if number%20 == 0:
            print(f'VALIDATION_DIAGNOSTIC {number}/{len(items)}', flush=True)
    observed = metrics(scored)
    expected = lock['primary_validation_metrics']
    for key in ['tp','fp','fn','duplicates','false_alerts','unknown_alerts','evaluable_events','censored']:
        assert observed[key] == expected[key], (key, observed[key], expected[key])
    for key in ['precision','recall','f1','false_alerts_per_hour','labeled_negative_seconds']:
        assert math.isclose(observed[key],expected[key],abs_tol=1e-10), key
    evaluable = [c for c in cases if not c['censored']]
    names = ['at_least_two_observed_tracks','any_B2_candidate','any_model_score','any_eligible_score',
             'any_raw_high_score','any_eligible_high_score','any_F0_high_score','strict_tp']
    coverage = {key:sum(c[key] for c in evaluable) for key in names}
    changes = [c for c in cases if c['public_onset_frame'] is not None and c['onset_frame']!=c['public_onset_frame']]
    provenance = defaultdict(Counter); times = defaultdict(list); conflicts = []; mask_lengths = defaultdict(list)
    records_path = TEMPORAL_RELEASE/'temporal_data.json'
    records = json.loads(records_path.read_text(encoding='utf-8'))['records']
    for r in records:
        key = r['split']+'/'+str(r['label'])
        provenance[key][r['label_provenance']] += 1
        ts = r.get('window_pts_s') or []
        ts = [x for x in ts if x is not None]
        if len(ts)>1:
            times[key].append(ts[-1]-ts[0])
        mask_lengths[key].append(sum(r['observation_mask']))
        if r.get('label_status')=='verified' and r['label_provenance'] in ['pseudo_label','weak_same_source_negative','near_miss_negative','sampled_negative']:
            conflicts.append(dict(video_id=r['video_id'],frame=r['frame'],split=r['split'],label=r['label'],provenance=r['label_provenance']))
    output = dict(created_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7))).isoformat(),
        status='VALIDATION_REPLAY_REPRODUCED',training_executed=False,device='CPU only; cached outputs, no model fitting',
        unique_videos=len(items),frames=total_frames,selection_lock_sha256=sha(VALIDATION/'selection_lock.json'),
        primary_metrics=observed,evaluable_positive_videos=len(evaluable),coverage_counts=coverage,
        coverage_interpretation='Optimistic routing availability only: candidates/tracks may belong to unrelated vehicles. This is NOT correct-pair recall, a GT oracle, achievable model performance or evidence of physical collision.',
        caps=dict(counters),runtime_dt_seconds_by_dataset={k:distribution(v) for k,v in dt_by_dataset.items()},
        source_onset_overrides=changes,
        onset_override_limit='Existing v026 verified interval starts were used historically as validation onset. Overrides need semantic review against public impact; no GT or thresholds modified here.',
        positive_cases=cases,input_sha256=inputs)
    write_new(target, output)
    write_new(OUT/'label_and_timebase_audit.json',dict(records_sha256=sha(records_path),
        provenance_by_split_label={k:dict(v) for k,v in provenance.items()},
        eight_frame_window_span_seconds={k:distribution(v) for k,v in times.items()},
        observed_steps={k:distribution(v) for k,v in mask_lengths.items()},
        verified_status_with_weak_provenance=len(conflicts),status_conflict_records=conflicts,
        interpretation='Provenance is preserved and explicit; generic verified status overstates weak/pseudo review. Audit flags metadata; no historical records or trained artifacts changed. Different FPS changes eight-frame physical duration; compare within source before claiming train/serve mismatch.'))
    print(json.dumps(dict(status=output['status'],frames=total_frames,coverage=coverage,onset_overrides=len(changes),status_conflicts=len(conflicts)),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
