"""Verify full development pilot pixels, inference tolerances and causal alerts."""
from __future__ import annotations
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha,log
from src.e4_replay import score_rows,replay
from scripts.evaluate_e4_factors import adapters,baseline_predictions

OUT=ROOT/'outputs/system_evidence/v059_e4_decoder_pin_validation'
STAGE=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/decoder_pin_v059'


def read_rows(path):
    with gzip.open(path,'rt',encoding='utf-8') as handle:return [json.loads(line) for line in handle]


def event_identity(events):
    return [(e['frame_index'],tuple(e.get('track_ids',[]))) for e in events]


def main(download):
    import torch
    torch.set_num_threads(1)
    if (OUT/'verification.json').exists():raise FileExistsError('Completed verification is immutable')
    summary=json.loads((download/'cache/extraction_summary.json').read_text(encoding='utf-8'))
    old_root=STAGE.parent/'kaggle_pilot_recovery_v056'
    original=json.loads((ROOT/'outputs/system_evidence/v056_e4_kaggle_pilot_recovery/preflight.json').read_text(encoding='utf-8'))
    assert summary['errors']==[] and len(summary['videos'])==4
    for key in ['config_sha256','weights_sha256','b0_weights_sha256']:
        assert summary[key]==original['summary'][key],key
    assert summary['manifest_sha256']==original['manifest_sha256']
    assert summary['gpu_devices'] and all('T4' in x for x in summary['gpu_devices'])
    pixel_ref=json.loads((OUT/'cpu_pixel_reference.json').read_text(encoding='utf-8'))
    pixel_checks=[]
    for path in download.glob('decoder_gpu*.json'):
        decoder=json.loads(path.read_text(encoding='utf-8'))
        assert decoder['opencv']=='5.0.0' and decoder['opencv_module'].startswith('/tmp/e4_opencv_pin/')
        for video in decoder['checks']:
            vid=video['video_id'];expected=pixel_ref['pixel_sha256'][vid]
            assert video['frames']==len(expected)
            actual_bad=[i for i,(a,b) in enumerate(zip(video['pixel_sha256'],expected)) if a!=b]
            assert actual_bad==video['mismatching_frames']
            pixel_checks.append(dict(video_id=vid,frames=len(expected),mismatching_frames=actual_bad))
    assert len(pixel_checks)==4 and sum(x['frames'] for x in pixel_checks)==1363
    ads=adapters(include_e4=False);checks=[]
    for item in summary['videos']:
        vid=item['video_id'];path=download/'cache'/(vid+'.jsonl.gz');assert sha(path)==item['cache_sha256']
        assert item['media_sha256']==pixel_ref['media_sha256'][vid]
        cpu=read_rows(old_root/'cpu_smoke_attempt3_outputs'/(vid+'.jsonl.gz'));gpu=read_rows(path)
        assert len(cpu)==len(gpu)==item['frames']
        assert all(row['frame_index']==i for i,row in enumerate(gpu))
        assert all(b['timestamp_s']>a['timestamp_s'] for a,b in zip(gpu,gpu[1:]))
        conf=max(abs(a['B0']['max_confidence']-b['B0']['max_confidence']) for a,b in zip(cpu,gpu))
        ema=max(abs(a['B1']['ema_score']-b['B1']['ema_score']) for a,b in zip(cpu,gpu))
        track_bad=[];candidate_bad=[]
        for a,b in zip(cpu,gpu):
            tracks=lambda row:sorted(t['track_id'] for t in row['b2_details']['tracks'])
            pairs=lambda row:sorted(tuple(c['track_ids']) for c in row['b2_details']['candidates'])
            if tracks(a)!=tracks(b):track_bad.append(a['frame_index'])
            if pairs(a)!=pairs(b):candidate_bad.append(a['frame_index'])
        temporal=[];score_delta={}
        cscore=score_rows(vid,cpu,ads);gscore=score_rows(vid,gpu,ads)
        for tag in ads:
            deltas=[];unmatched=0
            for a,b in zip(cscore,gscore):
                aa={tuple(p['track_ids']):p['score'] for p in a['model_scores'][tag]}
                bb={tuple(p['track_ids']):p['score'] for p in b['model_scores'][tag]}
                unmatched+=len(set(aa)^set(bb));deltas.extend(abs(aa[k]-bb[k]) for k in aa.keys()&bb.keys())
            score_delta[tag]=dict(maximum_absolute_delta=max(deltas,default=0.),unmatched_pair_scores=unmatched)
        specs={'B2':dict(tag='B2_rule',high=.5),
            'Primary_F0':dict(tag='E3_b3_gru',fusion='F0',high=.6),
            'Secondary_F3':dict(tag='E3_t0_last',fusion='F3',high=.7)}
        for name,spec in specs.items():
            a=replay(cscore,**spec);b=replay(gscore,**spec)
            temporal.append(dict(method=name,cpu_events=len(a['events']),gpu_events=len(b['events']),
                emitted_frame_pair_identity_equal=event_identity(a['events'])==event_identity(b['events']),
                active_flags_equal=a['active_flags']==b['active_flags']))
        for name in ['B0','B1']:
            a=baseline_predictions(cpu,name);b=baseline_predictions(gpu,name)
            temporal.append(dict(method=name,cpu_events=len(a['events']),gpu_events=len(b['events']),
                emitted_frame_pair_identity_equal=event_identity(a['events'])==event_identity(b['events']),
                active_flags_equal=a['active_flags']==b['active_flags']))
        checks.append(dict(video_id=vid,frames=len(gpu),timestamp_max_delta=max(abs(a['timestamp_s']-b['timestamp_s']) for a,b in zip(cpu,gpu)),
            B0_max_confidence_delta=conf,B1_max_EMA_delta=ema,
            B0_active_disagreements=sum(a['B0']['active']!=b['B0']['active'] for a,b in zip(cpu,gpu)),
            B1_gate_disagreements=sum(a['B1']['kofn_on']!=b['B1']['kofn_on'] for a,b in zip(cpu,gpu)),
            track_identity_mismatch_frames=track_bad,candidate_pair_mismatch_frames=candidate_bad,
            learned_pair_score_differences=score_delta,event_checks=temporal,
            legacy_motion_exact=all(a['b2_details']==b['b2_details'] for a,b in zip(cpu,gpu)) if vid.startswith('202') else None))
    pixel_ok=all(not x['mismatching_frames'] for x in pixel_checks)
    numeric_ok=all(x['B0_max_confidence_delta']<=1e-5+1e-12 and x['B1_max_EMA_delta']<=1e-5+1e-12 for x in checks)
    routing_ok=all(not x['track_identity_mismatch_frames'] and not x['candidate_pair_mismatch_frames'] for x in checks)
    event_ok=all(e['emitted_frame_pair_identity_equal'] and e['active_flags_equal'] for x in checks for e in x['event_checks'])
    gates_ok=all(x['B0_active_disagreements']==x['B1_gate_disagreements']==0 for x in checks)
    learned_ok=all(v['unmatched_pair_scores']==0 and v['maximum_absolute_delta']<=1e-5+1e-12 for x in checks for v in x['learned_pair_score_differences'].values())
    clocks_ok=all(x['timestamp_max_delta']<=1e-9 for x in checks)
    legacy_ok=all(x['legacy_motion_exact'] is not False for x in checks)
    status='FULL_DEVELOPMENT_PILOT_PARITY_PASSED' if all([pixel_ok,numeric_ok,routing_ok,event_ok,gates_ok,learned_ok,clocks_ok,legacy_ok]) else 'DIAGNOSTIC_COMPLETE_WITH_REMAINING_PARITY_DIFFERENCES'
    target=OUT/'gpu_outputs';target.mkdir(exist_ok=False)
    for file in download.rglob('*'):
        if not file.is_file():continue
        if not file.name.endswith(('.json','.jsonl.gz','.log')):raise ValueError('Unexpected exported type '+file.name)
        dest=target/file.relative_to(download);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,dest)
    result=dict(status=status,pixels_all_equal=pixel_ok,confidence_and_EMA_tolerance_passed=numeric_ok,
        track_and_candidate_identity_equal=routing_ok,all_checked_event_policies_equal=event_ok,binary_gates_equal=gates_ok,
        learned_scores_within_tolerance=learned_ok,timestamps_equal_within1e_9=clocks_ok,legacy_motion_exact=legacy_ok,
        tolerance_confidence_EMA=1e-5,no_tolerance_relaxation=True,frames=1363,videos=4,pixel_checks=pixel_checks,checks=checks,
        gpu_summary=summary,training=False,
        scope='Four development engineering-pilot clips, frozen4-class worker and historical decision defaults; not an independent evaluation, model improvement, or proof all CohortC/test cache drift is resolved. Production class5/new temporal policies require their own locked runtime smoke before extraction.')
    write_new(OUT/'verification.json',result)
    log(ROOT,'v059 đã hoàn tất kiểm chứng: '+status+'; pixel='+str(pixel_ok)+',confidence/EMA='+str(numeric_ok)+',track/candidate='+str(routing_ok)+',event='+str(event_ok)+'.4video/1363frame,T4,0train; không nới tolerance hoặc thay lịch sử.')
    print(json.dumps(dict(status=status,checks=[{k:x[k] for k in ['video_id','B0_max_confidence_delta','B1_max_EMA_delta','track_identity_mismatch_frames','candidate_pair_mismatch_frames','event_checks']} for x in checks]),ensure_ascii=False)[:9000],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--download',type=Path,required=True)
    main(parser.parse_args().download)
