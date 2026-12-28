"""Prepare and attest a development-only hard-negative review without training."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_development_data_quality import provenance, table
from scripts.complete_cohort_qualification import tile, save_grid
from scripts.evaluate_development_batch import read
from scripts.inventory_temporal_sources import group
from scripts.run_collision_mvp import write_json
from scripts.score_expanded_development import csv_rows
from scripts.screen_independent_video_duplicates import descriptor
from src.data_preparation import sha256_file
from src.storage_paths import artifact_path, output_path


def pixel_sha(image):
    return hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest()


def comparison_bank():
    """Index available TAD image pixels from local train and validation releases."""
    items,seen,missing = [],set(),[]
    for provenance_path in sorted((ROOT/'data/processed').glob('*/dataset/provenance.csv')):
        for r in table(provenance_path):
            if r['source_dataset']!='TAD' or r['split'] not in ('train','val'):
                continue
            image_key = (r['source_sequence'],r['source_frame'],r['split'],r.get('image_sha256'))
            if image_key in seen:
                continue
            seen.add(image_key)
            path = provenance_path.parent/r['export_image']
            if not path.is_file():
                missing.append(dict(clip=image_key[0],frame=image_key[1],split=image_key[2]))
                continue
            image = cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Ảnh release lỗi: {path}')
            items.append(dict(clip=image_key[0],frame=image_key[1],split=image_key[2],
                              pixel_sha256=pixel_sha(image), descriptor=descriptor(image)))
    return items,missing


def transition_frames(path, middle):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        offset = max(1,round(fps*.4))
        indices = [max(0,middle-offset),middle,min(count-1,middle+offset)]
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES,i)
            ok,frame = cap.read()
            if not ok:
                raise ValueError(f'Decode lỗi: {path}:{i}')
            frames.append(frame)
    finally:
        cap.release()
    return indices,frames


def prepare(target):
    dev = output_path(ROOT,'shared_evaluation','v011_development_batch')/'development_report.json'
    batch = read(dev)['videos']
    sources = {r['id']:r for r in batch if r['dataset']=='TAD' and r['label']=='negative'}
    audit = output_path(ROOT,'data_audit','v006_data_quality')/'b0_negative_boxes.csv'
    uses,roles,_,role_inputs = provenance(batch)
    rows = defaultdict(list)
    for error in table(audit):
        if error['dataset']=='TAD' and error['video'] not in sources:
            raise ValueError('Box TAD không thuộc danh sách development âm.')
        if error['dataset']=='TAD':
            rows[error['video']].append(error)
    bank,missing = comparison_bank()
    if not bank:
        raise ValueError('Không có ảnh train/val local để so fingerprint.')
    matrix = np.asarray([r['descriptor'] for r in bank])
    reference = {(r['pixel_sha256'],r['split']) for r in bank}
    target.mkdir(parents=True)
    write_json(target/'artifact_identity.json',dict(name='Chuẩn bị ảnh hard negative TAD development',kind='data_audit'))
    selected,rejections,panels = [],[],[]
    # Chỉ một frame mỗi clip. Ba ngưỡng mô tả độ khó; không sử dụng để chỉnh detector.
    for name,errors in sorted(rows.items()):
        history = roles[('TAD',group(name))]
        if history.intersection({'val','test','reserve','existing_frame_probe_or_reserve'}):
            rejections.append(dict(video=name,reason='held_by_historical_validation_or_reserve',prior_roles=sorted(history)))
            continue
        source = sources[name]
        media = artifact_path(ROOT,source['path'])
        if sha256_file(media)!=source['sha256']:
            raise ValueError(f'Video development sai SHA: {name}')
        historical_frames = {int(f) for split,f in uses[('TAD',name)] if str(f).isdigit() and split in ('train','val')}
        used_frames = set()
        for error in sorted(errors,key=lambda row:-float(row['confidence'])):
            frame = int(error['frame'])
            if frame in used_frames:
                continue
            used_frames.add(frame)
            if frame in historical_frames:
                rejections.append(dict(video=name,frame=frame,reason='exact_historical_source_frame'))
                continue
            indices,images = transition_frames(media,frame)
            clean = images[1]
            digest = pixel_sha(clean)
            pixel_hits = sorted(split for split in ('train','val') if (digest,split) in reference)
            if pixel_hits:
                rejections.append(dict(video=name,frame=frame,reason='exact_historical_pixels',splits=pixel_hits))
                continue
            scores = matrix@descriptor(clean)
            val = [(float(score),item) for score,item in zip(scores,bank,strict=True) if item['split']=='val']
            similarity,closest = max(val,key=lambda pair:pair[0],default=(None,None))
            box = [int(p) for p in error['bbox_xyxy'].strip('[]').split(',')]
            rendered = clean.copy()
            cv2.rectangle(rendered,tuple(box[:2]),tuple(box[2:]),(0,220,255),3)
            confidence = float(error['confidence'])
            candidate_id = f'{name}_f{frame:06d}'
            panels.append(np.hstack([tile(image,f'{candidate_id} | f{i}',400,225)
                                     for i,image in zip(indices,(images[0],rendered,images[2]),strict=True)]))
            selected.append(dict(id=candidate_id,video=name,frame=frame,pts_s=float(error['timestamp_s']),
                                 video_path=source['path'],video_sha256=source['sha256'],pixel_sha256=digest,
                                 confidence=confidence,confidence_band='low' if confidence<.5 else 'mid' if confidence<.75 else 'high',
                                 bbox=box,context_frames=indices,prior_roles=sorted(history),historical_train_val_frame_count=len(historical_frames),
                                 closest_validation=dict(clip=closest['clip'],frame=closest['frame'],similarity=similarity)
                                 if closest else None,training_authorized=False,review_status='pending'))
            break
    for offset in range(0,len(panels),4):
        save_grid(target/f'review_{offset//4+1:02}.jpg',panels[offset:offset+4])
    write_json(target/'candidates.json',dict(scope='TAD v011 development negatives only',review_policy='one frame per clip, highest-scoring nonduplicate',
               cache_source_sha256=sha256_file(dev),box_audit_sha256=sha256_file(audit),prior_role_inputs=role_inputs,
               local_tad_train_val_images=len(bank),missing_local_images=missing,
               rejections=rejections,candidates=selected,
               evidence=[dict(path=p.name,sha256=sha256_file(p)) for p in sorted(target.glob('review_*.jpg'))]))


def finalize(target,review_file):
    source = read(target/'candidates.json')
    for p in source['evidence']:
        if sha256_file(target/p['path'])!=p['sha256']:
            raise ValueError('Review sheet sai SHA.')
    review = read(review_file)
    if sha256_file(target/'candidates.json')!=review['candidate_manifest_sha256']:
        raise ValueError('Quyết định không khớp shortlist.')
    names = {r['id'] for r in source['candidates']}
    decisions = review['decisions']
    if names!=set(decisions):
        raise ValueError('Phải ghi quyết định cho mọi ảnh đã duyệt.')
    if (target/'hard_negatives_manifest.json').exists() or (target/'hard_negatives.csv').exists():
        raise FileExistsError(target/'hard_negatives_manifest.json')
    samples = [dict(item,**decisions[item['id']]) for item in source['candidates']]
    csv_rows(target/'hard_negatives.csv',samples)
    write_json(target/'hard_negatives_manifest.json',dict(
        scope=source['scope'],status='review_pool_only_no_training_release',
        training_rows=0,validation_ready=False,counts=Counter(x['review_status'] for x in samples),
        validated_frame_counts_by_type=Counter(x['nuisance'] for x in samples if x['review_status']=='verified_negative'),
        candidate_manifest_sha256=sha256_file(target/'candidates.json'),
        review_sha256=sha256_file(review_file),review_path=review_file.relative_to(ROOT).as_posix(),
        limitations=['No independent video validation on disjoint camera/event groups.',
                     'Archive provenance checks frame IDs; decoded pixel checks use local TAD train/val images.',
                     'A one-frame label does not establish clip-wide coverage.'],
        samples=samples))


def profile_boxes(target):
    """Summarize all TAD development boxes without promoting candidates into a split."""
    source = read(target/'candidates.json')
    audit = output_path(ROOT,'data_audit','v006_data_quality')/'b0_negative_boxes.csv'
    output = target/'box_profile.csv'
    if output.exists():
        raise FileExistsError(output)
    if sha256_file(audit)!=source['box_audit_sha256']:
        raise ValueError('Box audit khác SHA lúc chọn frame.')
    grouped = defaultdict(list)
    for box in table(audit):
        if box['dataset']=='TAD':
            grouped[box['video']].append(box)
    samples = {r['video']:r for r in read(target/'hard_negatives_manifest.json')['samples']}
    rows = []
    for video, boxes in sorted(grouped.items()):
        times = sorted({float(r['timestamp_s']) for r in boxes})
        scores = [float(r['confidence']) for r in boxes]
        sample = samples.get(video,{})
        rows.append(dict(video=video,box_count=len(boxes),frame_count=len(times),
                         time_first_s=times[0],time_last_s=times[-1],
                         bursts_with_gap_gt_0_5s=1+sum(b-a>.5 for a,b in zip(times,times[1:])),
                         confidence_below_050=sum(c<.5 for c in scores),
                         confidence_050_to_075=sum(.5<=c<.75 for c in scores),
                         confidence_ge_075=sum(c>=.75 for c in scores),
                         review_camera_group=sample.get('camera_group'),sample_nuisance=sample.get('nuisance'),
                         sample_status=sample.get('review_status')))
    csv_rows(output,rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--finalize',type=Path)
    mode.add_argument('--profile',action='store_true')
    args = parser.parse_args()
    target = output_path(ROOT,'data_audit',args.version)
    if args.finalize:
        finalize(target,args.finalize.resolve())
    elif args.profile:
        profile_boxes(target)
    else:
        prepare(target)


if __name__=='__main__':
    main()
