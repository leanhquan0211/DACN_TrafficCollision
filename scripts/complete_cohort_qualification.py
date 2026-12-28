"""Rà PTS và nguồn ảnh từ cohort v008. Chỉ đọc dữ liệu, không gọi model."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_development_data_quality import provenance, table
from scripts.evaluate_development_batch import read
from scripts.inventory_temporal_sources import group
from scripts.qualify_independent_cohort import frame_member, read_frame, update_sequence_hash
from scripts.run_collision_mvp import write_json
from scripts.score_expanded_development import csv_rows
from scripts.screen_independent_video_duplicates import descriptor
from src.data_preparation import sha256_file
from src.storage_paths import artifact_path, output_path


def probe(path, ignore_edits=False):
    options = ['-ignore_editlist','1'] if ignore_edits else []
    result = subprocess.run(['ffprobe','-v','error',*options,'-select_streams','v:0',
                             '-show_entries','stream=avg_frame_rate,r_frame_rate,start_time,time_base,duration:'
                             'frame=best_effort_timestamp_time','-of','json',str(path)],
                            capture_output=True,encoding='utf-8',check=True)
    manifest = json.loads(result.stdout)
    return manifest['streams'][0], [float(r['best_effort_timestamp_time']) for r in manifest['frames']]


def timing(data):
    """So mốc tác giả với PTS thực và thử bỏ edit list chỉ để chẩn đoán."""
    rows = []
    for entry in data:
        if entry.get('pts_mapping_verified'):
            continue
        path = artifact_path(ROOT,entry['media'])
        if sha256_file(path) != entry['sha256']:
            raise ValueError(f'MP4 đổi SHA: {path}')
        stream,pts = probe(path)
        _,without_edits = probe(path,True)
        relative = np.asarray(pts)-pts[0]
        intervals = np.diff(relative)
        index = entry['author_frame']
        author = entry['source_reported_accident_time']
        nearest = int(np.argmin(abs(relative-author)))
        distance = abs(relative-author)
        ties = np.flatnonzero(abs(distance-distance[nearest])<=.000001).tolist()
        other = np.asarray(without_edits)-without_edits[0]
        reason = ('author_frame_and_nearest_timestamp_disagree' if index!=nearest else
                  'author_timestamp_off_decoded_frame_grid')
        rows.append(dict(video=entry['video'],sha256=entry['sha256'],author_timestamp_s=author,
                         author_frame=index,decoded_frame_pts_s=float(relative[index]),raw_pts_s=pts[index],
                         nearest_decoded_frame=nearest,nearest_pts_s=float(relative[nearest]),
                         delta_ms=round(float(relative[index]-author)*1000,3),
                         nearest_delta_ms=round(float(relative[nearest]-author)*1000,3),
                         nominal_rate=stream['r_frame_rate'],average_rate=stream['avg_frame_rate'],
                         time_base=stream['time_base'],start_time_s=stream.get('start_time'),
                         min_interval_ms=round(float(min(intervals))*1000,3),
                         max_interval_ms=round(float(max(intervals))*1000,3),
                         decoded_frame_count=len(pts),without_edit_list_count=len(without_edits),
                         ignoring_edit_list_changes_pts=pts!=without_edits,
                         nearest_tie_frames=ties,
                         without_edits_first_raw_pts_s=without_edits[0],
                         without_edits_relative_at_author_frame_s=float(other[index]) if index<len(other) else None,
                         without_edits_nearest_author_frame=int(np.argmin(abs(other-author))),
                         cause_evidence=reason,source_trim_offset='unknown_not_in_release',
                         status='excluded' if entry['video']=='wHixrZXgXRI_00' else 'uncertain'))
    return rows


def tile(image,title,width=400,height=225):
    result = cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)
    result = cv2.copyMakeBorder(result,24,0,0,0,cv2.BORDER_CONSTANT,value=(18,18,18))
    cv2.putText(result,title,(6,17),cv2.FONT_HERSHEY_SIMPLEX,.48,(220,255,255),1,cv2.LINE_AA)
    return result


def save_grid(target,rows):
    ok,data = cv2.imencode('.jpg',np.vstack(rows))
    if not ok:
        raise ValueError(f'Không tạo được ảnh: {target}')
    with target.open('xb') as out:
        out.write(data.tobytes())


def signatures(image):
    """So ảnh thô và nhân dạng cảnh sau bỏ một phần viền hoặc chữ chèn."""
    h,w = image.shape[:2]
    center = image[h//8:7*h//8,w//10:9*w//10]
    return np.stack((descriptor(image),descriptor(center)))


def camera_pairs(target,candidates,dev):
    """Xếp hạng cảnh lịch sử và cảnh ứng viên. Điểm dùng ưu tiên rà, không cấp nhãn."""
    references, labels, locations = [], [], []
    impact_path = artifact_path(ROOT,'outputs/audits/accident_scale/images/impact')
    for path in sorted(impact_path.glob('*_f*.png')):
        ident = path.stem.rsplit('_f',1)[0]
        image = cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        references.append(signatures(image))
        labels.append(('prior_impact',ident))
        locations.append((path,None))
    for item in dev['videos']:
        path = artifact_path(ROOT,item['path'])
        index = item['count']//2
        references.append(signatures(read_frame(path,index)))
        labels.append(('development',item['id']))
        locations.append((path,index))
    historical = len(references)
    candidate_images = []
    candidate_signatures = []
    for item in candidates:
        path = artifact_path(ROOT,item['media'])
        index = item['author_frame']
        image = read_frame(path,index)
        candidate_images.append(image)
        candidate_signatures.append(signatures(image))
        references.append(signatures(image))
        labels.append(('candidate',item['video']))
        locations.append((path,index))
    ref = np.asarray(references)
    inspected = []
    evidence = []
    for item,image,signature in zip(candidates,candidate_images,candidate_signatures,strict=True):
        scores = np.maximum(ref[:,0,:]@signature[0],ref[:,1,:]@signature[1])
        scores[len(scores)-len(candidates)+len(inspected)] = -2
        choices = [int(scores[:historical].argmax()),int(scores[historical:].argmax())+historical]
        panels = [tile(image,item['video'])]
        peers = []
        for idx in choices:
            kind,ident = labels[idx]
            path,frame = locations[idx]
            other = (cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
                     if frame is None else read_frame(path,frame))
            score = round(float(scores[idx]),4)
            panels.append(tile(other,f'{ident} | {score:.3f}'))
            peers.append(dict(kind=kind,video=ident,score=score,media=path.relative_to(ROOT).as_posix(),frame=frame))
        inspected.append(dict(video=item['video'],comparisons=peers))
        evidence.append(np.hstack(panels))
    for start in range(0,len(evidence),5):
        save_grid(target/f'accident_camera_{start//5+1:02}.jpg',evidence[start:start+5])
    write_json(target/'accident_camera_screen.json',dict(historical_reference_frames=historical,
               method='maximum normalized grayscale correlation of original or center crop; one ranked history and candidate per clip',
               videos=inspected))


def image_index(archive):
    result = defaultdict(dict)
    for member in archive.namelist():
        match = frame_member(member)
        if match:
            result[match[1]][int(match[2])] = member
    return result


def jpeg(archive,member):
    return cv2.imdecode(np.frombuffer(archive.read(member),np.uint8),cv2.IMREAD_COLOR)


def detrac_overview(target,rows,previous):
    zip_path = ROOT/'data_raw/ua_detrac/DETRAC-Images.zip'
    known = sorted(previous['detrac_historical_fingerprints'].values())
    known_images = []
    decisions = []
    panels = []
    with ZipFile(zip_path) as archive:
        index = image_index(archive)
        for name in known:
            pending = index[name]
            known_images.append(jpeg(archive,pending[len(pending)//2]))
        save_grid(target/'detrac_historical_sites.jpg',[np.hstack([tile(pic,name,320,180)
                                                            for pic,name in zip(known_images,known,strict=True)])])
        known_desc = np.asarray([signatures(pic) for pic in known_images])
        for row in rows:
            name = row['video']
            n = int(row['frame_count'])
            pictures = [jpeg(archive,index[name][f]) for f in (n//4,3*n//4)]
            vectors = [signatures(pic) for pic in pictures]
            scores = np.asarray([np.maximum(known_desc[:,0,:]@v[0],known_desc[:,1,:]@v[1]) for v in vectors]).max(axis=0)
            near = int(scores.argmax())
            panels.append(np.hstack([tile(pic,f'{name} f{f}',320,180)
                                     for pic,f in zip(pictures,(n//4,3*n//4),strict=True)]))
            decisions.append(dict(video=name,author_split='test',candidate_site=row['sampled_camera_group'],
                                  nearest_historical_sequence=known[near],similarity=round(float(scores[near]),4),
                                  annotation_sha256=row['annotation_sha256'],sequence_sha256=row['sha256']))
    for start in range(0,len(panels),10):
        batch = panels[start:start+10]
        save_grid(target/f'detrac_author_test_{start//10+1:02}.jpg',
                  [np.hstack(batch[i:i+2]) for i in range(0,len(batch),2)])
    csv_rows(target/'detrac_camera_screen.csv',decisions)


def export_interval(target,name,first,last):
    """Xuất từng frame nguyên gốc vào contact sheet PNG, giữ vùng đường đủ pixel."""
    folder = target/f'{name}_f{first:04}_{last:04}'
    folder.mkdir()
    digest = hashlib.sha256()
    with ZipFile(ROOT/'data_raw/ua_detrac/DETRAC-Images.zip') as archive:
        members = image_index(archive)[name]
        for start in range(first,last+1,8):
            tiles = []
            for frame in range(start,min(last+1,start+8)):
                raw = archive.read(members[frame])
                update_sequence_hash(digest,frame,raw)
                pic = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
                pic = cv2.copyMakeBorder(pic,20,0,0,0,cv2.BORDER_CONSTANT,value=(0,0,0))
                cv2.putText(pic,f'{name} f{frame}',(8,15),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1)
                tiles.append(pic)
            if len(tiles)%2:
                tiles.append(np.zeros_like(tiles[0]))
            sheet = np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)])
            ok,encoded = cv2.imencode('.png',sheet,[cv2.IMWRITE_PNG_COMPRESSION,1])
            if not ok:
                raise RuntimeError('Lỗi mã hóa ảnh đối chiếu.')
            (folder/f'f{start:04}.png').write_bytes(encoded.tobytes())
    write_json(folder/'interval.json',dict(sequence=name,first_frame=first,last_frame=last,source_fps=25,
               seconds=(last-first+1)/25,source_frame_sha256=digest.hexdigest(),
               pngs=[dict(path=p.name,sha256=sha256_file(p)) for p in sorted(folder.glob('*.png'))]))


def validate_interval(target, decision, candidate, annotation_version):
    """Nối nhận xét của người rà với đúng ảnh và XML, giữ phạm vi quan sát."""
    name,first,last = (decision[key] for key in ('video','first_frame','last_frame'))
    folder = target/f'{name}_f{first:04}_{last:04}'
    info = read(folder/'interval.json')
    if (candidate['dataset']!='UA-DETRAC' or candidate['author_split']!='test'
            or info['sequence']!=name or (info['first_frame'],info['last_frame'])!=(first,last)
            or any(sha256_file(folder/p['path'])!=p['sha256'] for p in info['pngs'])):
        raise ValueError(f'Ảnh review khác phạm vi đã định: {name}')
    from xml.etree import ElementTree as ET
    with ZipFile(artifact_path(ROOT,candidate['annotation_archive'])) as z:
        raw = z.read(candidate['annotation_member'])
    if hashlib.sha256(raw).hexdigest()!=candidate['annotation_sha256']:
        raise ValueError(f'XML không khớp SHA: {name}')
    xml = ET.fromstring(raw)
    frame_to_tracks = {int(f.attrib['num']): len(f.findall('target_list/target')) for f in xml.iter('frame')}
    fingerprint = hashlib.sha256()
    with ZipFile(ROOT/'data_raw/ua_detrac/DETRAC-Images.zip') as z:
        index = image_index(z)[name]
        for frame in range(first,last+1):
            update_sequence_hash(fingerprint,frame,z.read(index[frame]))
    if fingerprint.hexdigest()!=info['source_frame_sha256']:
        raise ValueError(f'Ảnh nguồn đổi SHA: {name}')
    annotated = [frame_to_tracks[n] for n in range(first,last+1) if n in frame_to_tracks]
    return dict(decision, annotation_version=annotation_version, interval_seconds=info['seconds'],
                xml_frames_present=len(annotated), min_tracks=min(annotated,default=None),
                max_tracks=max(annotated,default=None), annotation_sha256=candidate['annotation_sha256'],
                source_frame_sha256=info['source_frame_sha256'], cohort_eligible=False,
                evidence=(folder/'interval.json').relative_to(ROOT).as_posix(),
                evidence_sha256=sha256_file(folder/'interval.json'))


def finalize(target, prior, previous, rows, review_file):
    """Cố định kết quả qualification, phân biệt nhãn khoảng và tư cách test."""
    manifest_path = target/'cohort_manifest.json'
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    review = read(review_file)
    by_id = {r['video']:r for r in rows}
    timestamp = timing(read(prior/'accident_qualification.json')['videos'])
    timing_by_id = {r['video']:r for r in timestamp}
    csv_rows(target/'accident_timestamp_detail.csv',timestamp)
    visual_groups = {}
    for ids in review['detrac_visual_groups']:
        for name in ids:
            if name in visual_groups or by_id[name]['author_split']!='test':
                raise ValueError(f'Nhóm camera sai hoặc trùng: {name}')
            visual_groups[name] = ids[0]
    intervals = []
    for decision in review['negative_intervals']:
        row = by_id[decision['video']]
        interval = validate_interval(target,decision,row,review['annotation_version'])
        intervals.append(interval)
        row['visual_interval_status'] = interval['annotation_status']
    csv_rows(target/'detrac_negative_annotation.csv',intervals)
    camera = {r['video']:r for r in read(target/'accident_camera_screen.json')['videos']}
    dev_file = output_path(ROOT,'shared_evaluation','v011_development_batch')/'development_report.json'
    dev = read(dev_file)
    _, roles, hashes, role_inputs = provenance(dev['videos'])
    review_sites = review['accident_named_sites']
    possible = review['accident_possible_overlaps']
    governance = []
    for row in rows:
        name,dataset = row['video'],row['dataset']
        history_roles = sorted(roles[(dataset,row['source_group'])])
        history_hashes = sorted(hashes[row['sha256']])
        row.update(project_role='excluded' if row['status']=='excluded' else 'uncertain',
                   eligible_for_locked_test=False, history_roles_checked=history_roles,
                   historical_exact_media_sha_hits=history_hashes)
        if dataset=='ACCIDENT':
            result = timing_by_id.get(name)
            row.update(timing_review=result['status'] if result else
                       ('verified_file_alignment' if row['pts_mapping_verified']=='True' else 'uncertain'),
                       source_overlay=review_sites.get(name),possible_camera_overlap=possible.get(name),
                       ranked_camera_pairs=camera.get(name,{}).get('comparisons',[]),
                       identity_review='excluded_historical_camera' if row['status']=='excluded' else 'uncertain')
        else:
            row.update(observed_camera_group=visual_groups.get(name),
                       identity_review='author_test_site_partition' if row['author_split']=='test' else 'deferred_author_train')
        governance.append(row)
    csv_rows(target/'qualification.csv',governance)
    with (target/'eligible.csv').open('x',encoding='utf-8') as out:
        out.write('dataset,video,sha256,annotation_version\n')
    csv_rows(target/'hold_excluded.csv',governance)
    history = Counter(tuple(sorted(v)) for v in roles.values() if v)
    exact = Counter(row['dataset'] for row in rows if row['historical_exact_media_sha_hits'])
    groups = Counter(v['dataset'] for v in dev['videos'])
    write_json(target/'split_leakage_audit.json',dict(
        historical_group_role_counts=[dict(roles=k,group_count=v) for k,v in sorted(history.items())],
        reserved_candidates_with_prior_exact_media_sha=dict(exact),development_by_dataset=groups,
        matched_historical_camera_exclusions=previous['applied_visual_exclusions'],
        associated_candidate_sets=review['detrac_visual_groups'],
        checks={'frame':'v006 decoded pixel fingerprints and archive full-sequence SHA from v008',
                'event':'historical release grouping by source ID and ranked visual review; cropped/re-uploaded events can evade sampling',
                'camera':'visual site clues and evidence, no autonomous identity acceptance'},
        role_inputs=role_inputs,used_development_manifest_sha256=sha256_file(dev_file)))
    quality = output_path(ROOT,'data_audit','v006_data_quality')
    boxes = table(quality/'b0_negative_boxes.csv')
    tad = [r for r in boxes if r['dataset']=='TAD']
    counts = Counter(r['video'] for r in tad)
    attribution = table(quality/'tad_attribution.csv')
    write_json(target/'development_diagnostics.json',dict(scope='v006 development evidence only',tad_boxes=len(tad),
               tad_frames=len({(r['video'],r['frame']) for r in tad}),tad_videos_with_boxes=len(counts),
               confidence_ge_050=sum(float(r['confidence'])>=.5 for r in tad),
               confidence_ge_090=sum(float(r['confidence'])>=.9 for r in tad),
               by_clip=counts,regions_in_target=len(attribution),
               visual_groups=Counter(r['visual_group'] for r in attribution),
               references=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha256_file(p))
                           for p in (quality/'b0_negative_boxes.csv',quality/'tad_attribution.csv')]))
    files = ('qualification.csv','eligible.csv','hold_excluded.csv','accident_timestamp_detail.csv',
             'accident_camera_screen.json','detrac_camera_screen.csv','detrac_negative_annotation.csv',
             'split_leakage_audit.json','development_diagnostics.json')
    write_json(manifest_path,dict(status='blocked_before_evaluation',locked_test=False,
               inference_runs=0, eligible=[],validation='historical_roles_unmodified',
               development='v011_development_batch',qualification=Counter(r['status'] for r in rows),
               positive_timing_disagreements=len(timing_by_id),negative_reviewed_intervals=intervals,
               provenances=dict(previous_manifest_sha256=sha256_file(prior/'reviewed_cohort_manifest.json'),
                                reviewed_annotations=review_file.relative_to(ROOT).as_posix(),
                                annotation_sha256=sha256_file(review_file),
                                accident_author_version=previous['accident_source_release'],
                                negative_annotation_version=review['annotation_version']),
               frozen_b0=previous['frozen_b0'],frozen_event=previous['frozen_event'],
               artifacts=[dict(path=name,sha256=sha256_file(target/name)) for name in files],
               test_use_policy='no development, validation, hard-negative mining or tuning using held-out candidates'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--interval',nargs=3,metavar=('SEQUENCE','FIRST','LAST'))
    mode.add_argument('--finalize',type=Path)
    args = parser.parse_args()
    target = output_path(ROOT,'data_audit',args.version)
    prior = output_path(ROOT,'data_audit','v008_independent_cohort')
    manifest = read(prior/'reviewed_cohort_manifest.json')
    if sha256_file(prior/manifest['qualification_file'])!=manifest['qualification_sha256']:
        raise ValueError('Bảng v008 khác SHA.')
    rows = table(prior/manifest['qualification_file'])
    if args.finalize:
        finalize(target,prior,manifest,rows,args.finalize.resolve())
        return
    detrac = [r for r in rows if r.get('author_split')=='test' and r['dataset']=='UA-DETRAC']
    if args.interval:
        name,start,end = args.interval
        first,last = int(start),int(end)
        if not target.is_dir() or not any(r['video']==name and 1<=first<=last<=int(r['frame_count']) for r in detrac):
            raise ValueError('Khoảng nằm ngoài UA-DETRAC author-test đã kiểm.')
        export_interval(target,name,first,last)
        return
    target.mkdir(parents=True)
    write_json(target/'artifact_identity.json',dict(name='Đối chiếu cohort B0 và bộ tách dữ liệu',kind='data_audit'))
    positive = read(prior/'accident_qualification.json')['videos']
    dev = read(output_path(ROOT,'shared_evaluation','v011_development_batch')/'development_report.json')
    csv_rows(target/'accident_timestamp_verification.csv',timing(positive))
    detrac_overview(target,detrac,manifest)
    camera_pairs(target,[r for r in positive if r['video']!='wHixrZXgXRI_00'],dev)


if __name__=='__main__':
    main()
