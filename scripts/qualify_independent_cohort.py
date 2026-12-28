"""Kiểm media và provenance của shortlist v006, lưu hồ sơ khóa khi chưa đủ điều kiện.

Đầu vào là MP4 ACCIDENT, ZIP UA-DETRAC và các audit đã lưu. Không load detector.
"""
import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_b0 import media_timestamps
from scripts.audit_accident_public import METADATA_SHA256, VERSION, check_timestamps, inspect_video
from scripts.audit_development_data_quality import provenance, table
from scripts.evaluate_development_batch import read
from scripts.inventory_temporal_sources import group
from scripts.run_collision_mvp import write_json
from scripts.score_expanded_development import csv_rows
from src.data_preparation import sha256_file
from src.storage_paths import artifact_path, output_path


def inspect_accident(row, metadata, receipts, roles, hashes):
    """Giữ cả nhãn tác giả và PTS/ảnh đọc thực tế để kiểm mốc độc lập."""
    path = artifact_path(ROOT, row['path'])
    source = metadata[row['video']]
    digest = sha256_file(path)
    old_roles = sorted(roles[('ACCIDENT', row['source_group'])])
    old_hash_matches = sorted(hashes[digest])
    receipt_ok = digest == row['video_sha256'] == receipts.get(source['path'], {}).get('sha256')
    result = dict(dataset='ACCIDENT', video=row['video'], media=row['path'], sha256=digest,
                  source_group=row['source_group'], author_split=row['author_split'],
                  author_region=row['location'], prior_roles=old_roles, prior_hash_matches=old_hash_matches,
                  receipt_ok=receipt_ok, annotation_member=source['path'],
                  annotation_source='data_raw/accident/public_selected/metadata-real.csv',
                  camera_identity_verified=False, full_coverage_reviewed=False)
    if old_roles or old_hash_matches or not receipt_ok:
        return dict(result, status='excluded', reasons=['historical_overlap_or_fingerprint_mismatch']), None
    reasons = ['cross_source_camera_identity_unresolved']
    try:
        audit, frames = inspect_video(path, source)
        pts = media_timestamps(path, audit['decoded_frames'])
        timing = check_timestamps([t-pts[0] for t in pts], audit['source_frame'], float(source['accident_time']))
        if not timing['pts_mapping_verified'] or not audit['metadata_frame_count_matches']:
            reasons.append('author_anchor_or_frame_count_discrepancy')
        result.update(decoded_frames=audit['decoded_frames'], width=audit['width'], height=audit['height'],
                      media_pts_first_s=pts[0], media_pts_last_s=pts[-1], author_frame=audit['source_frame'],
                      author_bbox=list(audit['xyxy_norm']), frame_count_matches=audit['metadata_frame_count_matches'],
                      opencv_anchor_mapping=audit['pts_mapping_verified'], **timing)
        impact = audit['source_frame']
        selected = [frames[min(frames, key=lambda i: abs(i-k))] for k in (impact-3, impact, impact+3)]
    except (cv2.error, ValueError, OSError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        result['media_error'] = str(exc)
        reasons.append('media_or_annotation_check_failed')
        selected = None
    return dict(result, status='uncertain', reasons=reasons), selected


def detrac_annotations(folder):
    """Đọc thuộc tính camera và phạm vi đánh số từ XML tracking của tác giả."""
    result = {}
    for path in sorted(folder.glob('*Annotations-XML.zip')):
        with ZipFile(path) as archive:
            for member in archive.namelist():
                if not member.lower().endswith('.xml'):
                    continue
                raw = archive.read(member)
                root = ET.fromstring(raw)
                ident = root.attrib['name']
                if ident in result:
                    raise ValueError(f'Duplicate annotation: {ident}')
                attributes = root.find('sequence_attribute').attrib
                signature = tuple(sorted(tuple(sorted(box.attrib.items())) for box in root.findall('ignored_region/box')))
                result[ident] = dict(annotation_archive=path.relative_to(ROOT).as_posix(),
                                     annotation_member=member, annotation_sha256=hashlib.sha256(raw).hexdigest(),
                                     author_split='train' if '-Train-' in path.name else 'test',
                                     camera_state=attributes.get('camera_state'), weather=attributes.get('sence_weather'),
                                     annotation_frames={int(f.attrib['num']) for f in root.iter('frame')},
                                     ignored_region_signature=signature)
    return result


def frame_member(name):
    return re.search(r'(?:^|/)(MVI_\d+)/img(\d+)\.jpg$',name,re.I)


def update_sequence_hash(digest,number,raw):
    digest.update(f'{number}:{hashlib.sha256(raw).hexdigest()}\n'.encode())


def inspect_detrac(archive_path, reserve, annotations, roles):
    """Kiểm toàn bộ JPG của mỗi chuỗi, giữ riêng tình trạng nhãn va chạm."""
    members = defaultdict(list)
    with ZipFile(archive_path) as archive:
        for entry in archive.infolist():
            match = frame_member(entry.filename)
            if match:
                members[match[1]].append((int(match[2]), entry))
        for row in reserve:
            sequence = row['sequence']
            records = sorted(members[sequence], key=lambda item: item[0])
            ann = annotations.get(sequence, {})
            numbers = [n for n, _ in records]
            signature = ann.get('ignored_region_signature')
            same_masks = sorted(k for k, v in annotations.items() if sequence!=k and signature
                                and signature==v['ignored_region_signature'])
            source_hash = hashlib.sha256()
            sizes = Counter()
            errors = []
            for number, entry in records:
                try:
                    raw = archive.read(entry)
                    update_sequence_hash(source_hash,number,raw)
                    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        errors.append(number)
                    else:
                        sizes[f'{image.shape[1]}x{image.shape[0]}'] += 1
                except (BadZipFile, cv2.error, OSError, ValueError, RuntimeError) as exc:
                    errors.append(number)
                    source_hash.update(f'{number}:ERROR:{type(exc).__name__}\n'.encode())
            prior = sorted(roles[('UA-DETRAC', sequence)])
            expected = list(range(1, len(numbers)+1))
            reasons = ['collision_free_full_interval_unverified', 'cross_source_camera_identity_unresolved']
            if not ann or not ann['annotation_frames'].issubset(set(numbers)):
                reasons.append('tracking_annotation_media_unmatched')
            if not numbers or numbers!=expected or errors or len(sizes)!=1:
                reasons.append('incomplete_or_inconsistent_image_sequence')
            if same_masks or row['group_members']!='1':
                reasons.append('camera_similarity_requires_resolution')
            result = {k:v for k,v in ann.items() if k not in ('annotation_frames','ignored_region_signature')}
            yield dict(result, dataset='UA-DETRAC', video=sequence, media=archive_path.relative_to(ROOT).as_posix(),
                       source_group=sequence, prior_roles=prior,
                       status='excluded' if prior else 'uncertain',
                       reasons=['historical_overlap'] if prior else reasons,
                       sha256=source_hash.hexdigest(), fingerprint_basis='SHA256 of ordered frame number and JPEG SHA256',
                       frame_count=len(numbers), decoded_frames=sum(sizes.values()), dimensions=dict(sizes),
                       sequential_frame_numbers=numbers==expected, frame_decode_errors=errors,
                       tracking_frame_count=len(ann.get('annotation_frames', [])),
                       sampled_camera_group=row['camera_candidate_group'], same_ignored_region_as=same_masks,
                       camera_identity_verified=False, full_coverage_reviewed=False)


def read_frame(path, index):
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,index)
        ok, image = cap.read()
        if not ok:
            raise ValueError(f'Không đọc được frame {index}: {path}')
        return image
    finally:
        cap.release()


def historical_contact_sheets(target):
    """Ghép ảnh ứng viên và các cảnh lịch sử gần nhất để rà danh tính camera."""
    def panel(image,title):
        display = cv2.resize(image,(480,270),interpolation=cv2.INTER_AREA)
        display = cv2.copyMakeBorder(display,26,0,0,0,cv2.BORDER_CONSTANT,value=(20,20,20))
        cv2.putText(display,title,(8,18),cv2.FONT_HERSHEY_SIMPLEX,.55,(10,230,255),1,cv2.LINE_AA)
        return display

    names = [target/f'nearest_historical_{i}.jpg' for i in (1,2)]
    if any(path.exists() for path in names):
        raise FileExistsError(names[0])
    previous = output_path(ROOT,'data_audit','v006_data_quality')
    previous_rows = read(previous/'blind_similarity.json')['candidates']
    top = sorted((r for r in previous_rows if not r['flags']),
                 key=lambda row:row['closest_seen']['score'],reverse=True)[:8]
    positives = {r['video']:r for r in read(target/'accident_qualification.json')['videos']}
    dev_path = output_path(ROOT,'shared_evaluation','v011_development_batch')/'development_report.json'
    dev_paths = {r['id']:r['path'] for r in read(dev_path)['videos']}
    strips = []
    for item in top:
        row = positives[item['video']]
        best = item['closest_seen']
        kind, name, frame = best['reference'].split(':')
        image = read_frame(artifact_path(ROOT,row['media']),row['author_frame'])
        if kind=='prior_b0_impact':
            path = artifact_path(ROOT,f'outputs/audits/accident_scale/images/impact/{name}_f{frame}.png')
            previous_image = cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        else:
            previous_image = read_frame(artifact_path(ROOT,dev_paths[name]),int(frame))
        strips.append(np.hstack((panel(image,row['video']),
                                panel(previous_image,f'{name}, f{frame}: {best["score"]:.3f}'))))
    for index,path in enumerate(names):
        path.write_bytes(cv2.imencode('.jpg',np.vstack(strips[index*4:(index+1)*4]))[1].tobytes())


def compare_detrac_fingerprints(rows,roles):
    """Tìm bản sao ảnh byte-for-byte của các chuỗi từng dùng và trong shortlist."""
    archive_path = ROOT/'data_raw/ua_detrac/DETRAC-Images.zip'
    entries = defaultdict(list)
    used = {}
    with ZipFile(archive_path) as archive:
        for entry in archive.infolist():
            match = frame_member(entry.filename)
            if match and roles.get(('UA-DETRAC',match[1])):
                entries[match[1]].append((int(match[2]),entry))
        for sequence, records in sorted(entries.items()):
            digest = hashlib.sha256()
            for number,entry in sorted(records,key=lambda item:item[0]):
                update_sequence_hash(digest,number,archive.read(entry))
            used[digest.hexdigest()] = sequence
    seen = dict(used)
    for row in rows:
        if row['dataset']!='UA-DETRAC':
            continue
        fingerprint = row['sha256']
        if fingerprint in seen:
            row.update(status='excluded',exact_sequence_match=seen[fingerprint])
            row['reasons'].append('exact_image_sequence_duplicate')
        seen.setdefault(fingerprint,row['video'])
    return used


def apply_review(target, decisions_path):
    """Ghi quyết định rà camera lên bản mới sau khi kiểm SHA của bảng và ảnh."""
    base = target/'cohort_manifest.json'
    output = target/'reviewed_cohort_manifest.json'
    results = target/'reviewed_qualification.csv'
    exclusions = target/'reviewed_exclusion_and_hold.csv'
    if any(path.exists() for path in (output,results,exclusions)):
        raise FileExistsError(output)
    manifest = read(base)
    if manifest['qualification_sha256']!=sha256_file(target/'qualification.csv'):
        raise ValueError('Bảng qualification khác manifest đã ghi.')
    rows = read(target/'accident_qualification.json')['videos'] + read(target/'detrac_qualification.json')['videos']
    csv_snapshot = table(target/'qualification.csv')
    if len(rows)!=len(csv_snapshot):
        raise ValueError('Số dòng JSON và CSV đã khóa khác nhau.')
    for row,item in zip(rows,csv_snapshot,strict=True):
        expected = {key:'' if row.get(key) is None else str(row[key]) for key in item}
        if row.get('author_bbox') and item['author_bbox']==str(tuple(row['author_bbox'])):
            expected['author_bbox'] = item['author_bbox']
        if item!=expected:
            raise ValueError(f'JSON khác dòng CSV đã khóa: {row["video"]}')
    # Đối chiếu quy ước no_frames với đúng release trên máy và các ca đã qua QA lịch sử.
    history_file = artifact_path(ROOT,'outputs/audits/accident_scale/clips.jsonl')
    history = {row['source_sequence']:row for row in map(json.loads,history_file.read_text(encoding='utf-8').splitlines())}
    metadata_path = ROOT/'data_raw/accident/public_selected/metadata-real.csv'
    if sha256_file(metadata_path)!=METADATA_SHA256:
        raise ValueError('Metadata ACCIDENT không khớp release v9.')
    declared = {Path(row['path']).stem:int(row['no_frames']) for row in table(metadata_path)}
    historical_counts = Counter(row['decoded_frames']-declared[video] for video,row in history.items()
                                if row['status']=='technical_pass' and video in declared)
    for row in rows:
        if row['dataset']!='ACCIDENT':
            continue
        previous = history.get(row['video'], {})
        row.update(previous_technical_status=previous.get('status'),previous_technical_reason=previous.get('reason'))
        if 'decoded_frames' not in row:
            continue
        delta = row['decoded_frames']-declared[row['video']]
        row.update(author_declared_no_frames=declared[row['video']],frame_count_delta=delta)
        if 'author_anchor_or_frame_count_discrepancy' in row['reasons']:
            row['reasons'].remove('author_anchor_or_frame_count_discrepancy')
        if not row['pts_mapping_verified']:
            row['reasons'].append('impact_pts_mapping_mismatch')
        if delta!=1:
            row['reasons'].append('frame_count_differs_from_previous_release_convention')
    indexed = {row['video']:row for row in rows}
    review = read(decisions_path)
    applied = set()
    dev = output_path(ROOT, 'shared_evaluation', 'v011_development_batch')/'development_report.json'
    dev_report = read(dev)
    _, roles, _, _ = provenance(dev_report['videos'])
    policy = ROOT/'configs/expanded_development_v1.json'
    evaluator = ROOT/'src/expanded_event_evaluator.py'
    if read(policy)['version']!=dev_report['evaluation_protocol'] or sha256_file(evaluator)!=dev_report['evaluator_sha256']:
        raise ValueError('Protocol hoặc evaluator khác phiên bản khóa của v011.')
    detrac_historical_fingerprints = compare_detrac_fingerprints(rows,roles)
    for decision in review['decisions']:
        video = decision['video']
        row = indexed[video]
        filename = decision['evidence']
        evidence = target/filename
        if (video in applied or decision['status']!='excluded' or row['dataset']!='ACCIDENT'
                or decision['reason']!='same_camera_as_project_train'
                or 'train' not in roles[('ACCIDENT',group(decision['historical_video']))]
                or decision['video_sha256']!=row['sha256'] or Path(filename).name!=filename
                or decision['evidence_sha256']!=sha256_file(evidence)):
            raise ValueError(f'Quyết định, phạm vi hoặc ảnh đối chiếu không hợp lệ: {video}')
        applied.add(video)
        row.update(status='excluded', reasons=[decision['reason'], *row['reasons']],
                   historical_camera_match=decision['historical_video'], camera_review_evidence=filename)
    negative_checked = []
    for decision in review['negative_interval_checks']:
        row = indexed[decision['video']]
        filename = decision['evidence']
        if (row['dataset']!='UA-DETRAC' or row['video'] in negative_checked
                or decision['video_sha256']!=row['sha256'] or Path(filename).name!=filename
                or decision['evidence_sha256']!=sha256_file(target/filename)
                or decision['frames']!=[1,row['frame_count']] or not row['sequential_frame_numbers']
                or row['decoded_frames']!=row['frame_count']):
            raise ValueError(f'Rà khoảng âm không khớp chuỗi: {row["video"]}')
        row.update(screened_interval_frames=decision['frames'],negative_screen_evidence=filename,
                   negative_visual_finding=decision['finding'])
        negative_checked.append(row['video'])
    csv_rows(results,rows)
    csv_rows(exclusions,[row for row in rows if row['status']!='eligible'])
    manifest['provenance'] = [item for item in manifest['provenance']
                              if item['path']!='configs/development_event_protocol_v2.json']
    manifest.update(qualification=Counter(row['status'] for row in rows),
                    qualification_sha256=sha256_file(results),qualification_file=results.name,
                    source_qualification_manifest_sha256=sha256_file(base),
                    decisions_path=decisions_path.resolve().relative_to(ROOT).as_posix(),
                    decisions_sha256=sha256_file(decisions_path),applied_visual_exclusions=sorted(applied),
                    negative_intervals_screened=sorted(negative_checked),
                    detrac_historical_fingerprints=detrac_historical_fingerprints,
                    frozen_event=dict(protocol=dev_report['evaluation_protocol'],
                                      policy=policy.relative_to(ROOT).as_posix(),
                                      policy_sha256=sha256_file(policy),
                                      evaluator=evaluator.relative_to(ROOT).as_posix(),
                                      evaluator_sha256=sha256_file(evaluator)),
                    historical_technical_audit=dict(path=history_file.relative_to(ROOT).as_posix(),
                                                     sha256=sha256_file(history_file),
                                                     accepted_frame_count_deltas=historical_counts))
    write_json(output,manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--apply-visual-review', type=Path)
    mode.add_argument('--historical-contact-sheets', action='store_true')
    args = parser.parse_args()
    target = output_path(ROOT, 'data_audit', args.version)
    if args.apply_visual_review:
        apply_review(target, args.apply_visual_review)
        return
    if args.historical_contact_sheets:
        historical_contact_sheets(target)
        return
    if target.exists():
        raise FileExistsError(target)
    prior = output_path(ROOT, 'data_audit', 'v006_data_quality')
    draft = read(prior/'independent_cohort_draft.json')
    if draft['blind_screen_sha256'] != sha256_file(prior/'blind_similarity.json'):
        raise ValueError('Cohort nháp không khớp với fingerprint v006.')
    dev = output_path(ROOT, 'shared_evaluation', 'v011_development_batch')/'development_report.json'
    roles_data = provenance(read(dev)['videos'])
    _, roles, hashes, provenance_inputs = roles_data
    acc = ROOT/'data_raw/accident/public_selected'
    metadata_path = acc/'metadata-real.csv'
    receipts_path = acc/'download_receipts.json'
    if sha256_file(metadata_path) != METADATA_SHA256:
        raise ValueError('Metadata ACCIDENT không khớp release v9 đã chốt.')
    sources = {Path(r['path']).stem:r for r in table(metadata_path)}
    receipts = read(receipts_path)
    drafts = [r for r in draft['nominees'] if not r['screen_flags']]
    detrac = ROOT/'data_raw/ua_detrac'
    with (prior/'detrac_reserve.csv').open(encoding='utf-8-sig',newline='') as stream:
        candidates = [r for r in csv.DictReader(stream) if r['decision']!='used_or_protected']
    if (len(drafts),len(candidates))!=(31,97):
        raise ValueError('Phạm vi input khác snapshot audit v006.')
    target.mkdir(parents=True)
    write_json(target/'artifact_identity.json', dict(name='Kiểm điều kiện cohort độc lập B0',kind='data_audit'))
    photos = []
    positive = []
    for idx, item in enumerate(drafts,1):
        result, frames = inspect_accident(item,sources,receipts,roles,hashes)
        positive.append(result)
        if frames is not None:
            thumbnails = [cv2.resize(frame,(340,190),interpolation=cv2.INTER_AREA) for frame in frames]
            x1,y1,x2,y2 = result['author_bbox']
            cv2.rectangle(thumbnails[1], (int(x1*340),int(y1*190)), (int(x2*340),int(y2*190)), (0,240,255),2)
            strip = np.hstack(thumbnails)
            cv2.putText(strip,f'{idx:02}. {item["video"]} | f{result["author_frame"]} | PTS {result["impact_pts_seconds"]:.3f}s',
                        (10,24),cv2.FONT_HERSHEY_SIMPLEX,.61,(0,230,255),2,cv2.LINE_AA)
            photos.append(strip)
        print(f'ACCIDENT {idx}/{len(drafts)} {item["video"]}',flush=True)
    for index in range(0,len(photos),5):
        filename = target/f'accident_labels_{index//5+1:02}.jpg'
        filename.write_bytes(cv2.imencode('.jpg',np.vstack(photos[index:index+5]))[1].tobytes())
    write_json(target/'accident_qualification.json', {'videos':positive})
    annotations = detrac_annotations(detrac/'annotations')
    negative = []
    for idx, row in enumerate(inspect_detrac(detrac/'DETRAC-Images.zip',candidates,annotations,roles),1):
        negative.append(row)
        print(f'UA-DETRAC {idx}/{len(candidates)} {row["video"]}',flush=True)
    write_json(target/'detrac_qualification.json', {'videos':negative})
    rows = positive+negative
    # Không ghi tư cách independent test hoặc metric khi còn thiếu hội đủ điều kiện.
    csv_rows(target/'qualification.csv', rows)
    csv_rows(target/'exclusion_and_hold.csv', [row for row in rows if row['status']!='eligible'])
    operating = ROOT/'configs/b0_s960_v1_operating_point_v1.json'
    protocol = ROOT/'configs/expanded_development_v1.json'
    op = read(operating)
    checkpoint = artifact_path(ROOT, op['checkpoint'])
    inputs = [metadata_path,receipts_path,prior/'independent_cohort_draft.json',prior/'blind_similarity.json',
              prior/'detrac_reserve.csv',dev,operating,protocol,*sorted((detrac/'annotations').glob('*Annotations-XML.zip'))]
    write_json(target/'cohort_manifest.json', dict(status='blocked_before_evaluation', locked_test=False,
               split_assigned=None, eligible=[], candidates=Counter(row['dataset'] for row in rows),
               qualification=Counter(row['status'] for row in rows),
               qualification_sha256=sha256_file(target/'qualification.csv'),
               accident_source_release=VERSION,
               frozen_b0=dict(checkpoint=op['checkpoint'],expected_sha256=op['checkpoint_sha256'],
                              checkpoint_matches=checkpoint.is_file() and sha256_file(checkpoint)==op['checkpoint_sha256'],
                              confidence=op['prediction_confidence'],nms_iou=op['nms_iou'],imgsz=op['imgsz'],
                              max_det=op['max_det'],matching_iou=op['matching_iou']),
               phase2=dict(status='blocked',bbox_metrics=None,negative_metrics=None,event_metrics=None),
               provenance=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha256_file(p)) for p in inputs],
               historical_role_inputs=provenance_inputs,
               blockers=['positive_camera_and_event_disjointness_unresolved','no_confirmed_full_interval_negatives']))


if __name__=='__main__':
    main()
