"""Bounded public TAD camera review evidence; no fitting or label admission."""
from __future__ import annotations
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile


def validate_plan(plan):
    names=[Path(r['member']).stem for r in plan['candidates']]
    if len(names)!=len(set(names)) or set(names)&set(plan['excluded_ids']):raise ValueError('Review candidate overlaps an existing/held source')
    if sum(r['compressed_bytes'] for r in plan['candidates'])>300_000_000:raise ValueError('Review candidate batch byte limit')
    if any(not r['member'].startswith('TAD-benchmark/train/normal/') or Path(r['member']).suffix!='.mp4' for r in plan['candidates']):raise ValueError('Only author train/normal candidates allowed')
    if plan['status']!='CANDIDATES_NOT_REVIEWED_NOT_ADMITTED':raise ValueError('Review must not imply label admission')
    return names


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    from src.cloud_media_sources import BoundedRange,TAD_URL
    import cv2
    import numpy as np
    from PIL import Image,ImageDraw
    plan=json.loads(args.plan.read_text());validate_plan(plan);out=args.out
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);scratch=Path('/tmp/tad_candidate_review_v094');scratch.mkdir(exist_ok=False)
    remote=BoundedRange(TAD_URL,plan['range_budget_bytes']);archive=zipfile.ZipFile(remote);candidate_lookup={r['member']:r for r in plan['candidates']};by_name={}
    for name in archive.namelist():
        if name.endswith('.mp4'):by_name.setdefault(Path(name).stem,[]).append(name)
    for name,r in candidate_lookup.items():
        info=archive.getinfo(name)
        if (info.file_size,info.compress_size,f'{info.CRC:08x}')!=(r['size_bytes'],r['compressed_bytes'],r['crc32']):raise ValueError('Public inventory changed '+name)
    def reference_member(r):
        matches=by_name.get(r['video_id'],[])
        if len(matches)!=1:raise ValueError('Ambiguous/absent reference source '+r['video_id'])
        return matches[0]
    members=set(candidate_lookup)|{reference_member(r) for r in plan['comparison_references']}|{reference_member(plan['pilot'])}
    planned_bytes=sum(archive.getinfo(m).compress_size for m in members)
    if remote.requested+planned_bytes+10_000_000>remote.budget:raise ValueError('Review total whitelist exceeds bounded source budget')
    def decode(member,expected=None,count=6):
        info=archive.getinfo(member)
        if info.file_size>300_000_000:raise ValueError('Source clip exceeds per-file budget')
        raw=archive.read(info);digest=hashlib.sha256(raw).hexdigest()
        if expected and digest!=expected:raise ValueError('Reference/pilot media SHA changed')
        media=scratch/Path(member).name
        with media.open('xb') as handle:handle.write(raw)
        cap=cv2.VideoCapture(str(media));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=float(cap.get(cv2.CAP_PROP_FPS));width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or n<2 or not np.isfinite(fps) or fps<=0:raise ValueError('Invalid review video metadata')
        indices=sorted(set(int(v) for v in np.linspace(0,n-1,count)));images=[];observed=[]
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,bgr=cap.read();actual=int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))-1
            if not ok or actual!=index:raise ValueError('Review decoder seek/native-index mismatch')
            image=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB));image.thumbnail((640,360));images.append(image);observed.append(index)
        cap.release();media.unlink()
        return dict(video_id=Path(member).stem,source_member=member,media_sha256=digest,crc32=f'{info.CRC:08x}',size_bytes=info.file_size,frames=n,fps=fps,width=width,height=height,sampled_native_indices=observed),images
    def encoded(image):
        stream=io.BytesIO();image.save(stream,format='JPEG',quality=92);return base64.b64encode(stream.getvalue()).decode('ascii')
    # Actual known training video before any candidate/reference batch decode.
    pilot=plan['pilot'];proof,images=decode(reference_member(pilot),pilot['declared_media_sha256'],3)
    if proof['frames']!=pilot['declared_frames']:raise ValueError('Pilot decoded frame count differs')
    (out/'real_video_smoke.json').write_text(json.dumps(dict(status='REAL_AUTHOR_TRAIN_NORMAL_SHA_CRC_SEEK_DECODE_PASS',**proof),indent=2));print('REAL_VIDEO_REVIEW_SMOKE_PASS',proof['video_id'],flush=True)
    records=[];tiles=[]
    with (out/'review_evidence.jsonl').open('x') as handle:
        for r in plan['candidates']:
            meta,images=decode(r['member']);sheet=Image.new('RGB',(1920,764),'#161616');draw=ImageDraw.Draw(sheet)
            for i,(image,index) in enumerate(zip(images,meta['sampled_native_indices'])):
                x=i%3*640;y=i//3*382;sheet.paste(image,(x,y+22));draw.text((x+4,y+3),meta['video_id']+' frame '+str(index),fill='white')
            handle.write(json.dumps(dict(kind='candidate_contact_sheet',**meta,image_jpeg_base64=encoded(sheet),label_status='AUTHOR_NORMAL_CANDIDATE_NOT_REVIEWED_NOT_ADMITTED'))+'\n');records.append(meta);print('CANDIDATE_REVIEW_EVIDENCE',len(records),meta['video_id'],flush=True)
        for r in plan['comparison_references']:
            expected=r.get('declared_media_sha256',r.get('media_sha256'))
            if not expected:raise ValueError('Reference must have declared SHA')
            meta,images=decode(reference_member(r),expected,2);sheet=Image.new('RGB',(1280,382),'#161616');draw=ImageDraw.Draw(sheet)
            for i,(image,index) in enumerate(zip(images,meta['sampled_native_indices'])):sheet.paste(image,(i*640,22));draw.text((i*640+4,3),meta['video_id']+' frame '+str(index),fill='white')
            handle.write(json.dumps(dict(kind='existing_source_camera_reference',**meta,image_jpeg_base64=encoded(sheet),purpose='Camera/source exclusion only, no model/threshold/label tuning'))+'\n')
            thumb=sheet.copy();thumb.thumbnail((640,191));tiles.append((meta['video_id'],thumb));print('REFERENCE_CAMERA_EVIDENCE',len(tiles),meta['video_id'],flush=True)
        for start in range(0,len(tiles),24):
            sheet=Image.new('RGB',(1920,1704),'#161616');draw=ImageDraw.Draw(sheet)
            for i,(vid,image) in enumerate(tiles[start:start+24]):x=i%3*640;y=i//3*213;sheet.paste(image,(x,y+22));draw.text((x+4,y+3),vid,fill='white')
            handle.write(json.dumps(dict(kind='camera_reference_atlas',page=start//24+1,image_jpeg_base64=encoded(sheet)))+'\n')
    summary=dict(status='EVIDENCE_EXTRACTED_REVIEW_PENDING_NOT_ADMITTED',candidates=records,comparison_reference_count=len(tiles),range_transferred_bytes=remote.transferred,range_requested_bytes=remote.requested,whole_archive_download=False,platform='Kaggle CPU',new_training=False,new_labels=False,local_heavy_compute=False,decoder=dict(opencv=cv2.__version__,build_information=cv2.getBuildInformation()),scope='Downscaled sampled visual evidence for camera review, not exhaustive no-collision certification or model pixel-parity evidence. Author normal label scope retained; no new data admitted until review decision.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2));print('REVIEW_EVIDENCE_COMPLETE',len(records),len(tiles),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);run(parser.parse_args())
