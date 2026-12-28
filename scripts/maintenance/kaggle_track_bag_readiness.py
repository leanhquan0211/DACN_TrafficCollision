"""TRAIN-only legacy generic-track coverage and causal pair geometry audit on Kaggle."""
from __future__ import annotations
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True)
    units=subprocess.run([sys.executable,'-m','unittest','tests.test_causal_track_bags','-v'],capture_output=True,text=True);(args.out/'unit_tests.log').write_text(units.stdout+units.stderr)
    if units.returncode:raise RuntimeError('Track-bag unit gates failed')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import src.causal_track_bags;import scripts.maintenance.kaggle_track_bag_readiness;assert 'torch' not in sys.modules;print('ISOLATED_TRACK_BAG_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True);(args.out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise RuntimeError('Track-bag isolated import failed')
    from src.causal_track_bags import CausalTrackBags,FEATURE_NAMES
    manifest=json.loads(args.manifest.read_text());index=json.loads((args.source/'development/feature_index.json').read_text());results=[]
    if len(manifest['records'])!=4 or any(i['role']!='training' or i['video_id']=='20220620_acci-bg41' for i in manifest['records']):raise ValueError('Pilot must remain corrected TRAIN only')
    for item in manifest['records']:
        vid=item['video_id'];raw=base64.b64decode((args.payload/item['opaque_file']).read_bytes(),validate=True)
        if hashlib.sha256(raw).hexdigest()!=item['legacy_cache_sha256']:raise ValueError('Historical cache byte SHA differs')
        plaintext=gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw;rows={}
        for line in plaintext.splitlines():
            r=json.loads(line);frame=int(r['frame_index'])
            if frame in rows:raise ValueError('Duplicate historical native frame')
            rows[frame]=r
        feature=args.source/'development/features'/(vid+'.jsonl.gz')
        if hashlib.sha256(feature.read_bytes()).hexdigest()!=index[vid]:raise ValueError('Original canonical generic cache SHA differs')
        with gzip.open(feature,'rt') as f:canonical=json.loads(f.read())
        if canonical['role']!='training' or canonical['source']!=item['source'] or canonical['media_sha256']!=item['declared_media_sha256']:raise ValueError('TRAIN source/media binding differs')
        native=canonical['native_pts_s'];indices=canonical['frame_indices'];engine=CausalTrackBags();selected=[];missing=[];clock_delta=0.;cap_tracks=0;cap_pairs=0
        if any(i<0 or i>=len(native) for i in rows):raise ValueError('Legacy frame outside canonical native clock')
        # First actual TRAIN video is an end-to-end real-cache smoke before remaining3.
        with gzip.open(args.out/(vid+'.jsonl.gz'),'xt') as output:
            for frame in indices:
                old=rows.get(frame);tracks=old['b2_details']['tracks'] if old else []
                if old is None:missing.append(frame)
                else:clock_delta=max(clock_delta,abs(float(old['timestamp_s'])-native[frame]))
                r=engine.step(frame,native[frame],tracks);r['original_restricted_pairs']=[sorted(c['track_ids']) for c in old['b2_details']['candidates']] if old else [];r['legacy_native_frame_present']=old is not None;selected.append(r);output.write(json.dumps(r,separators=(',',':'))+'\n');cap_tracks+=len(r['track_rejections']);cap_pairs+=len(r['pair_rejections'])
        positive=item['status']=='accepted_point';impact=native[int(item['point_frame'])] if positive else None;window=[r for r in selected if impact is not None and impact-1e-8<=r['timestamp_s']<=impact+.5+1e-8];persistent=[]
        for previous,current in zip(selected,selected[1:]):
            if impact is None or not impact-1e-8<=current['timestamp_s']<=impact+.5+1e-8:continue
            if current['timestamp_s']-previous['timestamp_s']<.04-1e-9:continue
            common={tuple(p['track_ids']) for p in previous['pairs']}&{tuple(p['track_ids']) for p in current['pairs']}
            if common:persistent.append(dict(frame_index=current['frame_index'],pairs=[list(p) for p in sorted(common)]))
        result=dict(video_id=vid,role='training',legacy_cache_sha256=item['legacy_cache_sha256'],legacy_source_provenance=item['legacy_source_provenance'],canonical_feature_archive_sha256=index[vid],media_sha256=item['declared_media_sha256'],canonical_observations=len(indices),legacy_frames=len(rows),missing_canonical_native_frames=missing,max_legacy_vs_native_timestamp_delta_s=clock_delta,tracks_rejected_by_cap=cap_tracks,pairs_rejected_by_cap=cap_pairs,strict_point_window_observations=len(window),original_any_pair_in_window=any(r['original_restricted_pairs'] for r in window) if positive else None,expanded_any_pair_in_window=any(r['pairs'] for r in window) if positive else None,expanded_persistent_two_observation_pairs_in_window=persistent if positive else None,max_observed_tracks=max(r['observed_tracks_before_cap'] for r in selected),max_pairs_before_cap=max(r['candidate_count_before_cap'] for r in selected),scope='Presence of SOME generic detected pair, NOT true colliding-pair identity/coverage or event TP. No new labels/fit. Recomputed geometry on native clock; historical cache preserved, no cross-runtime pixel/detector parity claim.')
        results.append(result);print('TRAIN_TRACK_AUDIT',json.dumps(result),flush=True)
    report=dict(status='TRAIN_ONLY_TRACK_BAG_READINESS_COMPLETE',records=results,feature_names=FEATURE_NAMES,feature_dimensions=len(FEATURE_NAMES),platform='Kaggle CPU',new_neural_fits=0,new_labels=0,protected_media_or_feature_reads=0,source_policy='Only historical genericCOCOtrackbbox/confidence; B0/B1/rules/legacy filtered proposals never enter new features. Historical extraction platforms explicitly retained per source.',limitations='4 TRAIN cases are engineering probes, not representative quality validation. Presence of a candidate is not correct pair identity. Camera/pretraining independence global provisional; no final target achievement claimed.')
    (args.out/'summary.json').write_text(json.dumps(report,indent=2));print('TRACK_BAG_READINESS_COMPLETE',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['manifest','payload','source','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
