"""Rà 24 FP và B0 từ development, kiểm provenance ứng viên test bằng metadata và hash."""
import argparse
from collections import Counter, defaultdict
from io import TextIOWrapper
import csv
import json
from pathlib import Path
from statistics import median
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_event_root_causes import table
from scripts.evaluate_development_batch import read
from scripts.evaluate_precision import load_video
from scripts.inventory_temporal_sources import group
from scripts.run_collision_mvp import write_json
from scripts.score_expanded_development import csv_rows
from src.analysis_signals import PairReplay
from src.data_preparation import sha256_file
from src.region_events import iou
from src.storage_paths import artifact_path, output_path

# Các nhóm dựa vào rà trực quan đủ 24 ảnh tại cạnh, không dùng để tính điểm evaluator.
BEACON_FRAMES = {42,53,143,175,208,265,290,348,384,408,435}
NEARBY_TRAFFIC = {11,72,247,268}


def attribution(video, region_file):
    info,rows,_ = load_video(video)
    replay = PairReplay(info['b2_fsm'])
    states = [replay.step(r)[1] for r in rows]
    with region_file.open(encoding='utf-8') as stream:
        history = next(item for line in stream if (item:=json.loads(line))['video']==video['id'])
    assert history['signal_sha256']==video['signal_sha256']
    regions = {r['id']:r for r in history['regions']}
    # Dùng kích thước thật vì bbox B0 và track B2 nằm trên hai hệ tọa độ.
    import cv2
    cap = cv2.VideoCapture(str(artifact_path(ROOT,video['path'])))
    try:
        width,height = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    alerts = video['methods']['B1 region-aware']['alerts']
    assert len(alerts)==24 and all(a['classification']=='fp' for a in alerts)
    result = []
    for entry in alerts:
        at = entry['frame']
        region_id = entry['region_diagnostic']['region_id']
        region = regions[region_id]
        confirm = next(s for s in region['transitions'] if s['state']=='Confirmed')
        assert at==confirm['frame']==region['onset_frame']
        box = entry['region_diagnostic']['trigger_bbox']
        norm = [v/(width,height)[j%2] for j,v in enumerate(box['bbox_xyxy'])]
        row = rows[at]
        hits = []
        for track in row['b2_details']['tracks']:
            overlap = iou(norm,track['bbox_norm'])
            if overlap>0:
                hits.append(dict(track_id=track['track_id'],iou=overlap,age=track['track_age'],
                                 bbox_norm=track['bbox_norm']))
        pair_states = {key:value for key,value in states[at].items()
                       if value in ('suspected','cooldown')}
        region_iou = [iou(a['bbox_xyxy'],b['bbox_xyxy']) for a,b in zip(region['observations'],region['observations'][1:])
                      if b['frame']==a['frame']+1]
        result.append(dict(frame=at,timestamp_s=row['timestamp_s'],region_id=region_id,box=box['bbox_xyxy'],
                           confidence=box['confidence'],scene_score=row['B0']['max_confidence'],
                           scene_b1=row['B1']['kofn_on'],b2_active=row['B2']['active'],
                           b2_active_pairs=row['B2']['active_pairs'],pair_states=pair_states,tracks=hits,
                           region_start=region['observations'][0]['frame'],region_last_active=region['last_active_frame'],
                           confirm=confirm,transitions=region['transitions'],region_observations=len(region['observations']),
                           median_consecutive_iou=median(region_iou) if region_iou else None,
                           visual_group='shoulder_flashing_source' if at in BEACON_FRAMES else
                               'traffic_beside_shoulder' if at in NEARBY_TRAFFIC else 'lower_left_passing_vehicles',
                           analysis=f'/analysis?run={video["run"]}&frame={at}&evaluation=v011_development_batch&method=B1%20region-aware'))
    return result


def b0_frame_audit(videos, history_root):
    anchor_rows = {v['video']:v for v in history_root['by_case']}
    positives, negatives = [], []
    for video in videos:
        if video['label']!='negative':
            v = anchor_rows[video['id']]
            positives.append(dict(video=video['id'],dataset=video['dataset'],frame=v['onset'],
                                  outcome=v.get('b0_onset_spatial','region_gt_unavailable'),
                                  confidence=v.get('b0_onset_score'),iou=v.get('b0_onset_iou'),
                                  source_frame_in_b0_train=v['b0_exact_train_impact']))
            continue
        info,rows,_ = load_video(video)
        cutoff = info['b0_policy']['prediction_confidence']
        for row in rows:
            for box in row['B0']['boxes']:
                if box['confidence']>cutoff:
                    negatives.append(dict(video=video['id'],dataset=video['dataset'],run=video['run'],
                                          frame=row['frame_index'],timestamp_s=row['timestamp_s'],
                                          confidence=box['confidence'],bbox_xyxy=box['bbox_xyxy']))
    return positives,negatives


def norm_dataset(value):
    return {'ACCIDENT v9':'ACCIDENT','UA-DETRAC':'UA-DETRAC'}.get(value,value)


def provenance(videos):
    uses, roles, hashes = defaultdict(set), defaultdict(set), defaultdict(set)
    documents, all_inputs = [], []
    for prefix,paths in (
        ('registry',sorted((ROOT/'data/registries').glob('b0_*_split.csv'))),
        ('release',sorted((ROOT/'data/processed').glob('*/dataset/provenance.csv'))),
    ):
        for path in paths:
            documents.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=sha256_file(path)))
            all_inputs += [(f'{prefix}:{path.stem}',r) for r in table(path)]
    # Chỉ mở thành viên CSV trong bundle, tránh tải/đọc tập ảnh từ archive.
    bundles = sorted((ROOT/'outputs/kaggle').glob('**/b0_full_bundle.zip'))
    for path in bundles:
        with ZipFile(path) as archive:
            member = 'data/kaggle_full/provenance.csv'
            with archive.open(member) as stream, TextIOWrapper(stream,encoding='utf-8-sig') as view:
                all_inputs += [('kaggle_bundle',r) for r in csv.DictReader(view)]
            documents.append(dict(path=path.relative_to(ROOT).as_posix(),member=member,
                                  crc=archive.getinfo(member).CRC))
    for origin,r in all_inputs:
        if not r.get('source_sequence') or r.get('split') not in ('train','val','test','reserve'):
            continue
        ds,name = norm_dataset(r['source_dataset']),r['source_sequence']
        roles[(ds,group(name))].add(r['split'])
        uses[(ds,name)].add((r['split'],r.get('source_frame','')))
        if r.get('source_video_sha256'):
            hashes[r['source_video_sha256']].add(f'{ds}:{name}')
    for video in videos:
        ds,name = norm_dataset(video['dataset']),video['id']
        roles[(ds,group(name))].add('development')
        hashes[video['sha256']].add('development:'+name)
    root = ROOT/'data/registries'
    temporal = root/'temporal_development_v1.json'
    documents.append(dict(path=temporal.relative_to(ROOT).as_posix(),sha256=sha256_file(temporal)))
    for r in read(temporal)['videos']:
        roles[('ACCIDENT',group(r['video_id']))].add('previous_temporal_review')
        hashes[r['video_sha256']].add('previous_temporal_review:'+r['video_id'])
    for path in sorted([*root.glob('b0_*holdout.json'),*root.glob('b0_tad*test*.json')]):
        documents.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=sha256_file(path)))
        for item in read(path).get('clips',[]):
            roles[('TAD',item['sequence'])].add('existing_frame_probe_or_reserve')
            hashes[item['video_sha256']].add('existing_frame_probe_or_reserve:'+item['sequence'])
    for folder in (ROOT/'outputs/system_evidence').glob('v*_collision_mvp'):
        path = folder/'events.json'
        if not path.exists():
            continue
        manifest = read(path)
        media = (manifest.get('source_project_path') or '').casefold()
        dataset = 'ACCIDENT' if '/accident/' in media else 'TAD' if '/tad/' in media else (
                  'UA-DETRAC' if '/ua_detrac/' in media else 'CADP' if '/cadp/' in media else None)
        if dataset:
            roles[(dataset,group(Path(manifest['source']).stem))].add('previous_inference')
        hashes[manifest['source_sha256']].add('previous_inference:'+folder.name)
    return uses,roles,hashes,documents


def inventory(videos):
    uses,roles,hashes,documents = provenance(videos)
    inventory = []
    acc = ROOT/'data_raw/accident/public_selected'
    meta = {Path(r['path']).stem:r for r in table(acc/'metadata-real.csv')}
    receipts = read(acc/'download_receipts.json')
    documents += [dict(path=(acc/name).relative_to(ROOT).as_posix(),sha256=sha256_file(acc/name))
                  for name in ('metadata-real.csv','download_receipts.json')]
    media = [('ACCIDENT',path) for path in sorted((acc/'real_videos').glob('*.mp4'))]
    media += [('TAD',path) for path in sorted((ROOT/'data_raw/tad/public_selected/TAD-benchmark').glob('*/normal/*.mp4'))]
    candidate_hashes = set()
    for dataset,path in media:
        ident = path.stem
        key = dataset,group(ident)
        history = sorted(roles[key])
        r = meta.get(ident,{}) if dataset=='ACCIDENT' else {}
        author = [r.get('split_in_distribution'),r.get('split_geo_aware')] if r else (
            [path.parent.parent.name] if dataset=='TAD' else [])
        impact = int(r['accident_frame']) if r and r['accident_frame'] else None
        valid_label = dataset=='TAD' or (impact is not None and 0<=impact<int(r['no_frames'])
                       and 0<=float(r['x1'])<float(r['x2'])<=1 and 0<=float(r['y1'])<float(r['y2'])<=1)
        decision = ('known_or_protected' if history else 'label_metadata_invalid' if not valid_label
                    else 'provenance_candidate')
        sha = None
        if decision=='provenance_candidate':
            sha = sha256_file(path)
            if sha in hashes or sha in candidate_hashes:
                decision = 'exact_video_duplicate'
            elif dataset=='ACCIDENT' and receipts.get(r['path'],{}).get('sha256')!=sha:
                decision = 'receipt_mismatch'
            if decision=='provenance_candidate':
                candidate_hashes.add(sha)
        inventory.append(dict(dataset=dataset,video=ident,path=path.relative_to(ROOT).as_posix(),source_group=key[1],
                             role='quarantine_unassigned' if decision=='provenance_candidate' else 'excluded_or_protected',
                             decision=decision,known_roles=history,author_split=author,video_sha256=sha,
                             frame_already_in_release=any(f==str(impact) for _,f in uses[(dataset,ident)]),
                             proposed_label='impact_point' if dataset=='ACCIDENT' else 'normal_folder',
                             impact_frame=impact,location=r.get('region'),camera_identity_verified=False))
    return inventory,documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True)
    target = output_path(ROOT,'data_audit',parser.parse_args().version)
    region = output_path(ROOT,'shared_evaluation','v011_development_batch')
    report = read(region/'development_report.json')
    history = read(output_path(ROOT,'data_audit','v004_event_root_causes')/'audit.json')
    videos = report['videos']
    clip = next(v for v in videos if v['id']=='20220620_acci-bg5')
    fp = attribution(clip,region/'region_tracks.jsonl')
    positive,negative = b0_frame_audit(videos,history)
    local,inputs = inventory(videos)
    target.mkdir(parents=True,exist_ok=True)
    if (target/'data_quality.json').exists():
        raise FileExistsError('Audit đã hoàn thành. Cấp version mới.')
    write_json(target/'artifact_identity.json',dict(name='Chất lượng dữ liệu và truy nguyên báo sai',kind='data_audit'))
    csv_rows(target/'tad_attribution.csv',[{k:v for k,v in r.items() if k not in ('tracks','pair_states','transitions','confirm')}
                                          | {'overlapping_track_ids':[v['track_id'] for v in r['tracks']]} for r in fp])
    csv_rows(target/'b0_impact_errors.csv',positive)
    csv_rows(target/'b0_negative_boxes.csv',negative)
    csv_rows(target/'video_provenance.csv',local)
    summary = dict(attribution_groups=Counter(r['visual_group'] for r in fp),
                   b0_impact=Counter(r['outcome'] for r in positive),
                   negative_boxes=Counter(r['dataset'] for r in negative),
                   negative_frames=Counter(ds for ds,_,_ in {(r['dataset'],r['video'],r['frame']) for r in negative}),
                   inventory=Counter(f"{r['dataset']}:{r['decision']}" for r in local),
                   cohort_approved=dict(positive=0,negative=0),base_sha256=sha256_file(region/'development_report.json'))
    write_json(target/'data_quality.json',dict(summary=summary,attribution=fp,provenance_inputs=inputs,
                                              nominees=[r for r in local if r['decision']=='provenance_candidate']))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
