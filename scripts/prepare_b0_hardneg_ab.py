"""Stage matched TAD development examples and materialize a versioned A/B dataset."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_development_data_quality import norm_dataset, provenance, table
from scripts.complete_cohort_qualification import save_grid, tile
from scripts.evaluate_development_batch import read
from scripts.evaluate_precision import load_video
from scripts.inventory_temporal_sources import group
from scripts.prepare_tad_hard_negatives import comparison_bank, pixel_sha, transition_frames
from scripts.run_collision_mvp import write_json
from scripts.score_expanded_development import csv_rows
from src.data_preparation import sha256_file
from src.storage_paths import artifact_path, inside, output_path

BASE = ROOT/'data/processed/b0_normal_expanded_v1/dataset'
CONTROLLED = ('20220518_acci-bg12','20220518_acci-bg16','20220518_acci-bg18','20220518_acci-bg20',
              '20220518_acci-bg24','20220518_acci-bg52','20220620_acci-bg22','20230818_acci-bg_71')


def readable_frame(path,index):
    indices,frames = transition_frames(path,index)
    return indices,frames,pixel_sha(frames[1])


def stage(target):
    """Use only images from historical training clips that also occur in development."""
    old = output_path(ROOT,'data_audit','v010_tad_hard_negatives')/'hard_negatives_manifest.json'
    report = output_path(ROOT,'shared_evaluation','v011_development_batch')/'development_report.json'
    videos = read(report)['videos']
    selected = {v['id']:v for v in videos if v['dataset']=='TAD' and v['label']=='negative'}
    uses, roles, _, usage_inputs = provenance(videos)
    legacy = [r for r in read(old)['samples'] if r['review_status']=='verified_negative']
    previous = {r['video']:r for r in legacy}
    bank,missing = comparison_bank()
    if missing:
        raise ValueError('Thiếu ảnh local dùng để kiểm exact pixel.')
    exact = {r['pixel_sha256'] for r in bank}
    fingerprints = set(exact)
    boxes = defaultdict(list)
    box_file = output_path(ROOT,'data_audit','v006_data_quality')/'b0_negative_boxes.csv'
    for row in table(box_file):
        if row['dataset']=='TAD' and row['video'] in CONTROLLED:
            boxes[row['video']].append(row)
    review,panels = [],[]
    if (target/'artifact_identity.json').exists() or (target/'review_candidates.json').exists():
        raise FileExistsError(target)
    target.mkdir(parents=True,exist_ok=True)
    write_json(target/'artifact_identity.json',dict(name='Chuẩn bị dữ liệu thí nghiệm B0 A/B',kind='data_audit'))
    for name in CONTROLLED:
        scope = roles[('TAD',group(name))]
        if 'train' not in scope or scope.intersection({'val','test','reserve','existing_frame_probe_or_reserve'}):
            raise ValueError(f'Nguồn chưa tách train/val rõ: {name}')
        old_sample = previous[name]
        video = selected[name]
        path = artifact_path(ROOT,video['path'])
        if sha256_file(path)!=video['sha256'] or old_sample['video_sha256']!=video['sha256']:
            raise ValueError(f'Video không khớp v010/v011: {name}')
        _,signals,times = load_video(video)
        used_frames = {int(f) for s,f in uses[('TAD',name)] if s in ('train','val') and str(f).isdigit()}
        accepted_times = []
        seen_frames = set(used_frames)
        def candidate(frame):
            if frame in seen_frames or any(abs(times[frame]-at)<2.0 for at in accepted_times):
                return None
            indices,images,digest = readable_frame(path,frame)
            if digest in fingerprints:
                return None
            return indices,images,digest
        def emit(kind,frame,pixels,bbox=None,previous_review=False):
            indices,images,digest = pixels
            ident = f'{name}_f{frame:06d}'
            key = f'{kind}:{ident}'
            if bbox:
                images[1]=images[1].copy()
                cv2.rectangle(images[1],tuple(bbox[:2]),tuple(bbox[2:]),(0,220,255),2)
            if not previous_review:
                panels.append(np.hstack([tile(img,f'{key} | f{i}',360,202)
                                         for img,i in zip(images,indices,strict=True)]))
            review.append(dict(id=key,kind=kind,video=name,frame=frame,pts_s=times[frame],
                               video_path=video['path'],video_sha256=video['sha256'],pixel_sha256=digest,
                               b0_max_confidence=signals[frame]['B0']['max_confidence'],bbox=bbox,
                               label_status='verified_v010' if previous_review else 'pending',
                               camera_group=old_sample['camera_group'],prior_roles=sorted(scope)))
            fingerprints.add(digest)
            seen_frames.add(frame)
            accepted_times.append(times[frame])
        anchor = old_sample['frame']
        pixels = candidate(anchor)
        if not pixels or pixels[2]!=old_sample['pixel_sha256']:
            raise ValueError(f'Frame v010 không khớp hoặc bị trùng: {name}')
        emit('hard',anchor,pixels,old_sample['bbox'],True)
        for error in sorted(boxes[name],key=lambda row:float(row['confidence']),reverse=True):
            frame = int(error['frame'])
            pixels = candidate(frame)
            if pixels:
                emit('hard',frame,pixels,json.loads(error['bbox_xyxy']))
                break
        need = sum(row['video']==name for row in review)
        candidates = [i for i,sig in enumerate(signals) if not sig['B0']['active']
                      and 1<=times[i]<=times[-1]-1 and any(t['observed'] for t in sig['b2_details']['tracks'])]
        for frame in sorted(candidates,key=lambda i:abs(times[i]-times[-1]*.5)):
            if need==0:
                break
            pixels = candidate(frame)
            if pixels:
                emit('ordinary',frame,pixels)
                need -= 1
    for start in range(0,len(panels),4):
        save_grid(target/f'ab_review_{start//4+1:02}.jpg',panels[start:start+4])
    write_json(target/'review_candidates.json',dict(v010_sha256=sha256_file(old),error_source_sha256=sha256_file(box_file),
               v011_sha256=sha256_file(report),local_reference_images=len(bank),role_inputs=usage_inputs,
               images=[dict(name=p.name,sha256=sha256_file(p)) for p in sorted(target.glob('ab_review_*.jpg'))],
               candidates=review))


def validation_queue(target):
    """Reuse untouched validation role sources; do not read quarantined media."""
    report = output_path(ROOT,'shared_evaluation','v011_development_batch')/'development_report.json'
    videos = read(report)['videos']
    _,roles,_,_ = provenance(videos)
    reserved = output_path(ROOT,'data_audit','v009_cohort_qualification')/'qualification.csv'
    held_ids = {r['video'] for r in table(reserved)}
    media_root = ROOT/'data_raw/accident/public_selected'
    metadata = {Path(r['path']).stem:r for r in table(media_root/'metadata-real.csv')}
    receipts = read(media_root/'download_receipts.json')
    impact,negative = [],[]
    for row in table(BASE/'provenance.csv'):
        name = row['source_sequence']
        if row['split']!='val' or row['collision_label']!='positive' or row['source_dataset']!='ACCIDENT' or name in held_ids:
            continue
        if 'train' in roles[('ACCIDENT',group(name))]:
            continue
        author = metadata[name]
        path = media_root/author['path']
        receipt = receipts.get(author['path'],{})
        impact.append(dict(video=name,path=path.relative_to(ROOT).as_posix(),local_available=path.is_file(),
                           receipt_sha256=receipt.get('sha256'),impact_frame=row['source_frame'],
                           impact_author_s=author['accident_time'],
                           bbox_norm=[float(author[k]) for k in ('x1','y1','x2','y2')],
                           author_region=author['region'],label_version='ACCIDENT v9',
                           historical_roles=sorted(roles[('ACCIDENT',group(name))]),
                           validation_status='pending_camera_event_and_video_qualification'))
    for video in videos:
        ident = video['id']
        history = roles[(norm_dataset(video['dataset']),group(ident))]
        if video['label']=='negative' and ident not in held_ids and not history.intersection(
            {'train','test','reserve','existing_frame_probe_or_reserve'}
        ):
            negative.append(dict(video=ident,path=video['path'],sha256=video['sha256'],dataset=video['dataset'],
                                 duration_s=video['duration_seconds'],historical_roles=sorted(history),
                                 validation_status='pending_full_interval_label_and_camera'))
    csv_rows(target/'validation_positive_queue.csv',impact)
    csv_rows(target/'validation_negative_queue.csv',negative)
    return dict(positive_candidates=len(impact),positive_local=sum(r['local_available'] for r in impact),
                negative_candidates=len(negative),negative_seconds=sum(r['duration_s'] for r in negative),
                qualified_positive_events=0,qualified_positive_camera_groups=0,
                qualified_negative_camera_groups=0,qualified_negative_seconds=0)


def materialize(target,version,review_path):
    """Write only attested matched supplements; reference the base release in place."""
    if not re.fullmatch(r'v\d{3}',version):
        raise ValueError('Dataset version phải ở dạng vNNN.')
    output = inside(ROOT,f'data/processed/b0_hardneg_ab_{version}')
    if output.exists():
        raise FileExistsError(output)
    shortlist = target/'review_candidates.json'
    staged = read(shortlist)
    review = read(review_path)
    if review['candidate_sha256']!=sha256_file(shortlist):
        raise ValueError('Review khác shortlist.')
    for img in staged['images']:
        if sha256_file(target/img['name'])!=img['sha256']:
            raise ValueError('Ảnh gallery khác SHA.')
    base = table(BASE/'provenance.csv')
    lists = {n:[inside(ROOT,BASE/r['export_image']).relative_to(ROOT).as_posix()
                for r in base if r['split']==n] for n in ('train','val')}
    samples = defaultdict(lambda:defaultdict(list))
    pending = {r['id'] for r in staged['candidates'] if r['label_status']=='pending'}
    if set(review['decisions'])!=pending:
        raise ValueError('Review phải ghi đủ trạng thái cho hàng pending.')
    for row in staged['candidates']:
        status = review['decisions'].get(row['id'],{}).get('status',row['label_status'])
        if status in ('verified_negative','verified_v010'):
            samples[row['video']][row['kind']].append(dict(row,label_status=status))
    pairs = [(a,b) for arm in samples.values() for a,b in zip(arm['ordinary'],arm['hard'])]
    if not pairs:
        raise ValueError('Chưa có cặp đối chứng được xác minh.')
    val_queue = validation_queue(target)
    output.mkdir(parents=True)
    entries = []
    for pair_id,(ordinary,hard) in enumerate(pairs,1):
        for arm,row in (('A',ordinary),('B',hard)):
            media = artifact_path(ROOT,row['video_path'])
            if sha256_file(media)!=row['video_sha256']:
                raise ValueError('MP4 thay đổi sau review.')
            _,frames,digest = readable_frame(media,row['frame'])
            if digest!=row['pixel_sha256']:
                raise ValueError('Pixel thay đổi sau review.')
            image = output/f'{arm}/images/train/{pair_id:03d}.png'
            label = output/f'{arm}/labels/train/{pair_id:03d}.txt'
            image.parent.mkdir(parents=True,exist_ok=True)
            label.parent.mkdir(parents=True,exist_ok=True)
            ok,buf = cv2.imencode('.png',frames[1])
            if not ok:
                raise RuntimeError('Không encode được PNG nguồn.')
            image.write_bytes(buf.tobytes())
            label.touch(exist_ok=False)
            entries.append(dict(row,arm=arm,pair_id=pair_id,label='negative',
                                image=image.relative_to(ROOT).as_posix(),image_sha256=sha256_file(image),
                                yolo_label=label.relative_to(ROOT).as_posix(),label_sha256=sha256_file(label)))
    csv_rows(output/'supplements.csv',entries)
    write_json(output/'release.json',dict(status='staged_blocked_validation',train_authorized=False,
               base_provenance= (BASE/'provenance.csv').relative_to(ROOT).as_posix(),
               base_provenance_sha256=sha256_file(BASE/'provenance.csv'),
               base_counts=[dict(split=s,label=l,count=n) for (s,l),n in sorted(
                   Counter((r['split'],r['collision_label']) for r in base if r['split'] in lists).items())],
               base_image_paths=lists,pairs=len(pairs),supplements=entries,
               visual_review=review_path.relative_to(ROOT).as_posix(),visual_review_sha256=sha256_file(review_path),
               shortlist_sha256=sha256_file(shortlist),video_validation=val_queue,
               operating_point_sha256=sha256_file(ROOT/'configs/b0_s960_v1_operating_point_v1.json')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',required=True)
    parser.add_argument('--release')
    parser.add_argument('--review',type=Path)
    args = parser.parse_args()
    target = output_path(ROOT,'data_audit',args.audit)
    if args.release and args.review:
        materialize(target,args.release,args.review.resolve())
    elif args.release or args.review:
        parser.error('--release và --review phải đi chung')
    else:
        stage(target)


if __name__=='__main__':
    main()
