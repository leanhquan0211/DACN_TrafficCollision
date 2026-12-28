"""Sàng lọc trùng cảnh mù, chỉ lưu fingerprint và điểm tương đồng."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_development_batch import read
from scripts.run_collision_mvp import write_json
from scripts.score_expanded_development import csv_rows
from scripts.audit_development_data_quality import provenance, table
from src.data_preparation import sha256_file
from src.storage_paths import artifact_path, output_path


def descriptor(image):
    gray = cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(64,40),interpolation=cv2.INTER_AREA)
    values = gray.astype(np.float32).ravel()
    values -= values.mean()
    return values/max(1e-8,np.linalg.norm(values))


def samples(path, requested):
    cap = cv2.VideoCapture(str(path))
    result = []
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for frame in sorted({i for i in requested(n) if 0<=i<n}):
            cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
            ok,image = cap.read()
            if ok:
                digest = hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest()
                result.append((frame,descriptor(image),descriptor(cv2.flip(image,1)),digest))
    finally:
        cap.release()
    return result


def detrac_reserve(folder):
    """Đọc ảnh mẫu từ ZIP để cách ly theo cảnh, giữ mọi nhãn âm chưa được rà."""
    target = folder/'detrac_reserve.csv'
    if target.exists():
        raise FileExistsError(target)
    report = output_path(ROOT,'shared_evaluation','v011_development_batch')/'development_report.json'
    _, roles, _, _ = provenance(read(report)['videos'])
    archive = ROOT/'data_raw/ua_detrac/DETRAC-Images.zip'
    frames = defaultdict(list)
    vectors, owners, sources = [], [], []
    with ZipFile(archive) as z:
        for name in z.namelist():
            match = re.search(r'(?:^|/)(MVI_\d+)/img(\d+)\.jpg$', name,re.I)
            if match:
                frames[match[1]].append((int(match[2]),name))
        for name, records in sorted(frames.items()):
            records.sort()
            for index in sorted({len(records)//6,len(records)//2,5*len(records)//6}):
                number,member = records[index]
                data = cv2.imdecode(np.frombuffer(z.read(member),dtype=np.uint8),cv2.IMREAD_COLOR)
                if data is None:
                    continue
                for image in (data,cv2.flip(data,1)):
                    vectors.append(descriptor(image))
                    owners.append(name)
                    sources.append(number)
    matrix = np.asarray(vectors)
    similarities = matrix @ matrix.T
    indices = defaultdict(list)
    for i, name in enumerate(owners):
        indices[name].append(i)
    known = sorted(n for n in frames if roles[('UA-DETRAC',n)])
    groups = defaultdict(set)
    matches = {}
    for i,a in enumerate(frames):
        for b in list(frames)[i+1:]:
            if not indices[a] or not indices[b]:
                continue
            score = float(similarities[np.ix_(indices[a],indices[b])].max())
            if score >= .93:
                groups[a].add(b)
                groups[b].add(a)
                matches[(a,b)] = score
    unseen = set(frames)
    component_size = {}
    while unseen:
        component = [min(unseen)]
        unseen.remove(component[0])
        for node in component:
            adjacent = sorted(groups[node]&unseen)
            component.extend(adjacent)
            unseen.difference_update(adjacent)
        for node in component:
            component_size[node] = (min(component),len(component),bool(set(component)&set(known)))
    result = []
    for name,records in sorted(frames.items()):
        proto_group,size,seen = component_size[name]
        policy = ('used_or_protected' if name in known else 'similar_to_used_camera'
                  if seen else 'quarantine_unverified_collision_label')
        result.append(dict(sequence=name,frames_in_archive=len(records),presentation_seconds_at_25_fps=len(records)/25,
                           sampled_frame_numbers=sorted({sources[i] for i in indices[name]}),
                           prior_roles=sorted(roles[('UA-DETRAC',name)]),camera_candidate_group=proto_group,
                           group_members=size,similar_scenes=sorted(groups[name]),decision=policy,
                           collision_label='unknown' if name not in known else 'see_historical_review'))
    csv_rows(target,result)
    summary = dict(archive=archive.relative_to(ROOT).as_posix(),archive_bytes=archive.stat().st_size,
                   sequences=len(result),frame_members=sum(len(v) for v in frames.values()),
                   similarity_edges=len(matches),groups=len({v[0] for v in component_size.values()}),
                   decisions=Counter(r['decision'] for r in result),
                   unassigned_seconds_at_25_fps=sum(r['presentation_seconds_at_25_fps'] for r in result
                                                    if r['decision']=='quarantine_unverified_collision_label'),
                   method='3 grayscale 64x40 per sequence, mirror .93, connected components; no model/visual export')
    write_json(folder/'detrac_reserve_summary.json',summary)
    print(summary)


def write_cohort_draft(folder):
    """Nối ứng viên với metadata tác giả sau khi kiểm hash của audit sàng lọc."""
    source = folder/'data_quality.json'
    screen = folder/'blind_similarity.json'
    target = folder/'independent_cohort_draft.json'
    csv_target = target.with_suffix('.csv')
    if target.exists() or csv_target.exists():
        raise FileExistsError(target)
    inventory = read(source)
    identity = read(screen)
    if identity['audit_sha256']!=sha256_file(source):
        raise ValueError('Kết quả sàng lọc thuộc inventory khác.')
    results = {item['video']:item['flags'] for item in identity['candidates']}
    nominees = inventory['nominees']
    if set(results)!={item['video'] for item in nominees} or len(results)!=len(nominees):
        raise ValueError('Danh sách sàng lọc thiếu hoặc khác danh sách ứng viên.')
    author_path = ROOT/'data_raw/accident/public_selected/metadata-real.csv'
    author_record = next(item for item in inventory['provenance_inputs']
                         if item['path']==author_path.relative_to(ROOT).as_posix())
    if author_record['sha256']!=sha256_file(author_path):
        raise ValueError('Metadata tác giả đã thay đổi sau audit.')
    author = {Path(row['path']).stem:row for row in table(author_path)}
    rows = []
    for item in nominees:
        dataset_meta = author[item['video']]
        flags = results[item['video']]
        eligibility = 'hold_for_identity_review' if flags else 'shortlist_pending_camera_and_label_qc'
        rows.append(dict(item,screen_flags=flags,eligibility=eligibility,
                         impact_pts_author_s=float(dataset_meta['accident_time']),
                         bbox_norm=[float(dataset_meta[key]) for key in ('x1','y1','x2','y2')],
                         scene_layout=dataset_meta['scene_layout'],lighting=dataset_meta['day_time'],
                         weather=dataset_meta['weather']))
    write_json(target,dict(status='quarantine_no_independent_evaluation',
                           nominee_counts=Counter(row['eligibility'] for row in rows),
                           approved_positive=0,approved_negative=0,nominees=rows,
                           negative_candidates=[],blind_screen_sha256=sha256_file(screen),
                           required_before_lock=['source/camera/event identity dedup',
                                                 'label and authorized media access verification',
                                                 'new matched-domain negative duration',
                                                 'freeze protocol and checkpoint before evaluating']))
    csv_rows(csv_target,rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--detrac-only',action='store_true')
    mode.add_argument('--write-draft',action='store_true')
    args = parser.parse_args()
    folder = output_path(ROOT,'data_audit',args.audit)
    if args.detrac_only:
        detrac_reserve(folder)
        return
    if args.write_draft:
        write_cohort_draft(folder)
        return
    target = folder/'blind_similarity.json'
    if target.exists():
        raise FileExistsError(target)
    source = folder/'data_quality.json'
    inventory = read(source)
    report = output_path(ROOT,'shared_evaluation','v011_development_batch')/'development_report.json'
    known, known_names, pixel_hashes = [], [], {}
    original_names = set()
    # Thư viện ảnh impact B0 từng trích. Không xuất hình nào trong lượt sàng mù.
    impact_dir = artifact_path(ROOT,'outputs/audits/accident_scale/images/impact')
    for path in sorted(impact_dir.glob('*.png')):
        match = re.fullmatch(r'(.*)_f(\d+)',path.stem)
        if not match:
            continue
        image = cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            continue
        ident = match[1]
        original_names.add(ident)
        ref = f'prior_b0_impact:{ident}:{match[2]}'
        known_names.append(ref)
        known.append(descriptor(image))
        pixel_hashes[hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest()] = ref
    for video in read(report)['videos']:
        path = artifact_path(ROOT,video['path'])
        for i,fwd,_,digest in samples(path,lambda n:(n//6,n//2,5*n//6)):
            ref = f'development:{video["id"]}:{i}'
            known_names.append(ref)
            known.append(fwd)
            pixel_hashes[digest] = ref
    candidates, all_rows, owners = [], [], []
    for item in inventory['nominees']:
        ident = item['video']
        path = artifact_path(ROOT,item['path'])
        if sha256_file(path)!=item['video_sha256']:
            raise ValueError(f'SHA video đã đổi: {ident}')
        anchor = item['impact_frame']
        decoded = samples(path,lambda n:(n//6,n//2,5*n//6,anchor-4,anchor,anchor+4))
        base = dict(video=ident,frames=[f[0] for f in decoded],impact_frame=anchor,
                    prior_extracted_name=ident in original_names,
                    exact_pixel_matches_known=sorted({pixel_hashes[f[-1]] for f in decoded if f[-1] in pixel_hashes}))
        candidates.append((base,decoded))
        for _,fwd,flip,_ in decoded:
            all_rows.extend((fwd,flip))
            owners.extend((ident,ident))
    known_matrix = np.asarray(known)
    cand_matrix = np.asarray(all_rows)
    pooled = cand_matrix@cand_matrix.T
    comparison = cand_matrix@known_matrix.T
    out, start = [],0
    for row,decoded in candidates:
        stop = start+2*len(decoded)
        row['candidate_camera_hits'] = []
        if stop>start:
            local = comparison[start:stop]
            i,j = np.unravel_index(local.argmax(),local.shape)
            row['closest_seen'] = dict(reference=known_names[j],score=float(local[i,j]))
            other = pooled[start:stop].max(axis=0)
            rows = {}
            for ident,score in zip(owners,other,strict=True):
                if ident!=row['video'] and score>=.93:
                    rows[ident] = max(float(score),rows.get(ident,0))
            row['candidate_camera_hits'] = [dict(video=k,score=v) for k,v in rows.items()]
        start = stop
        row['flags'] = [
            flag for flag,on in (
                ('sample_incomplete',len(decoded)<4 or row['impact_frame'] not in row['frames']),
                ('previously_extracted',row['prior_extracted_name']),
                ('exact_pixel_match',bool(row['exact_pixel_matches_known'])),
                ('similar_to_known',row.get('closest_seen',{}).get('score',0)>=.93),
                ('similar_candidate_scene',bool(row['candidate_camera_hits'])),
            ) if on]
        out.append(row)
    print(Counter(f for r in out for f in r['flags']),len(known_names),len(out),flush=True)
    write_json(target,dict(method='grayscale 64x40 normalized correlation, mirror candidate, .93 triage threshold',
                           audit_sha256=sha256_file(source),known_frames=len(known_names),
                           known_impact_clip_names=len(original_names),candidates=out,
                           counts=Counter(f for row in out for f in row['flags']),
                           clean_screen=sum(not r['flags'] for r in out),
                           scope='Blind identity and near-duplicate screening only; no detector and no independent score.'))


if __name__=='__main__':
    main()
