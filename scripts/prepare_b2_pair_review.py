"""Tạo hàng đợi rà cặp B2 từ cache, xác minh quyết định rà độc lập với IoU."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_event_root_causes import table
from scripts.evaluate_development_batch import read
from scripts.evaluate_precision import load_video
from scripts.inventory_temporal_sources import group
from scripts.run_collision_mvp import write_json
from scripts.score_expanded_development import csv_rows
from src.data_preparation import sha256_file
from src.region_events import iou
from src.storage_paths import artifact_path, output_path


def proposal(video,b2):
    """Xếp cặp để mở xem, mọi score hình học đều là gợi ý."""
    tracks = {r['track_id']:r for r in b2['tracks']}
    zone = video.get('author_bbox_norm')
    result = []
    for pair in b2['candidates']:
        boxes = [tracks[i]['bbox_norm'] for i in pair['track_ids']]
        envelope = [min(box[j] for box in boxes) if j<2 else max(box[j] for box in boxes) for j in range(4)]
        result.append(dict(track_ids=pair['track_ids'],boxes=boxes,score=pair['rule_score'],
                           overlap_with_impact_region=iou(envelope,zone) if zone else None,
                           track_ages=[tracks[i]['track_age'] for i in pair['track_ids']]))
    return sorted(result,key=lambda p:(p['overlap_with_impact_region'] or 0,p['score']),reverse=True)[:3]


def prepare(source):
    result = []
    root_audit = read(output_path(ROOT,'data_audit','v004_event_root_causes')/'audit.json')
    for video in read(source)['videos']:
        if video['label']=='negative':
            continue
        _,rows,_ = load_video(video)
        ident, frame = video['id'],video['onset']
        b2 = rows[frame]['b2_details']
        mature = sum(t['track_age']>=2 for t in b2['tracks'])
        missing = (('insufficient_tracks_detector_or_tracker_unresolved' if len(b2['tracks'])<2 else
                    'tracks_present_short_history' if mature<2 else 'pair_gate_no_candidate')
                   if not b2['candidates'] else None)
        cadp = video['dataset']=='CADP'
        names = [0,2] if cadp else None
        source_group = 'CADP:001407' if cadp else 'ACCIDENT:'+group(ident)
        result.append(dict(
            event_id=video['event_id'],video=ident,dataset=video['dataset'],run=video['run'],
            source=video['path'],video_sha256=video['sha256'],cache_sha256=video['signal_sha256'],
            source_group=source_group,camera_group=None,status='uncertain',
            onset=frame,end=video.get('end'),gt_ids=names,label_source=video['label_source'],
            b0_train_overlap=not cadp,track_count=len(b2['tracks']),mature_tracks=mature,
            candidate_count=len(b2['candidates']),candidate_gap=missing,
            has_author_pair=bool(names), anchor_proposals=proposal(video,b2),
            mapping_proxy=root_audit['cadp_proxy']['per_frame'] if cadp else None,
            analysis=f'/analysis?run={video["run"]}&frame={frame}'))
    manifest = table(ROOT/'data/manifest.csv')
    for row in manifest:
        if row['source_dataset']=='STTAD':
            result.append(dict(video=row['video_id'],dataset='STTAD',status='uncertain',has_author_pair=False,
                               source_group='STTAD:'+row['video_id'],camera_group=None,
                               candidate_gap='no_verified_event_anchor_and_no_eligible_cache'))
    return result


def validate(review,queue):
    """Quyết định phải gắn SHA cache và đúng phạm vi đã nhìn trên video."""
    indexed = {r['video']:r for r in queue}
    seen = set()
    for decision in review:
        video = decision['video']
        if video in seen or video not in indexed or decision['status'] not in ('verified','uncertain','rejected'):
            raise ValueError('Trùng video, không có trong hàng đợi hoặc sai trạng thái.')
        seen.add(video)
        original = indexed[video]
        if decision['cache_sha256']!=original.get('cache_sha256') or decision['video_sha256']!=original.get('video_sha256'):
            raise ValueError('Hồ sơ không khớp fingerprint cache/video.')
        if not decision.get('reviewer') or not decision.get('review_basis') or not decision.get('notes'):
            raise ValueError('Thiếu người rà, loại bằng chứng hoặc ghi chú.')
        if decision['status']=='verified':
            first,last = decision['reviewed_frames']
            ids = decision['track_ids']
            gt_start,gt_end = original['onset'],original['end']
            if (len(ids)!=2 or len(set(ids))!=2 or not all(isinstance(i,int) and i>=0 for i in ids)
                    or first<gt_start or last>(gt_end if gt_end is not None else gt_start) or first>last):
                raise ValueError('Cặp hoặc phạm vi frame verified không hợp lệ.')
            evidence = artifact_path(ROOT,decision['evidence'])
            if (not evidence.is_file() or sha256_file(evidence)!=decision['evidence_sha256']
                    or len(decision.get('participants',[]))!=2 or not decision.get('camera_group')):
                raise ValueError('Thiếu ảnh đối chiếu fingerprint hoặc mô tả hai xe.')
            rows = load_video(dict(id=video,run=original['run'],sha256=original['video_sha256'],
                                  signal_sha256=original['cache_sha256'],count=read(
                                      output_path(ROOT,'system_evidence',original['run'])/'events.json')['frames']))[1]
            for i in range(first,last+1):
                if not any(set(p['track_ids'])==set(ids) for p in rows[i]['b2_details']['candidates']):
                    raise ValueError(f'Cặp đã rà không có trong cache ở frame {i}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True)
    parser.add_argument('--decisions',type=Path)
    args = parser.parse_args()
    source = output_path(ROOT,'shared_evaluation','v010_development_batch')/'development_report.json'
    target = output_path(ROOT,'data_audit',args.version)
    queue = prepare(source)
    decision_doc = read(args.decisions) if args.decisions else {'schema_version':1,'decisions':[]}
    if decision_doc.get('schema_version')!=1:
        raise ValueError('Schema hồ sơ rà cặp chưa được hỗ trợ.')
    reviewed = decision_doc['decisions']
    validate(reviewed,queue)
    observed = {r['video']:r for r in reviewed}
    for row in queue:
        if row['video'] in observed:
            row['decision'] = observed[row['video']]
            row['status'] = row['decision']['status']
            row['camera_group'] = row['decision'].get('camera_group')
    summary = dict(scored_positives=78,statuses=Counter(r['status'] for r in queue),
                   queued_by_source=Counter(r['dataset'] for r in queue),
                   anchor_gaps=Counter(r['candidate_gap'] for r in queue if r['candidate_gap']),
                   verified_source_event_groups=len({r['source_group'] for r in queue if r['status']=='verified'}),
                   approved_train=0,approved_validation=0,approved_test=0,
                   ready=False,base_sha256=sha256_file(source),
                   decisions_sha256=sha256_file(args.decisions) if args.decisions else None)
    target.mkdir(parents=True,exist_ok=True)
    if any((target/name).exists() for name in ('artifact_identity.json','pair_review.json','pair_review.csv')):
        raise FileExistsError('Hồ sơ đã có, cấp version mới để rà bổ sung.')
    write_json(target/'artifact_identity.json',dict(name='Hồ sơ rà cặp B2',kind='data_audit'))
    write_json(target/'pair_review.json',dict(summary=summary,videos=queue))
    csv_rows(target/'pair_review.csv',[{k:v for k,v in r.items()
                                      if k not in ('anchor_proposals','mapping_proxy','decision')} for r in queue])
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
