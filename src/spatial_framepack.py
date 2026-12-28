"""Lossless shared supervised frame pairs; all pixel operations restricted to Kaggle."""
from __future__ import annotations
import hashlib
import io
import math


def letterbox_geometry(width,height,size=960):
    """FFmpeg6.1 scale force-aspect decrease + BGR pad: nearest-away scale, floor pad."""
    if width<1 or height<1:raise ValueError('Invalid source dimensions')
    w=min(size,(size*width+height//2)//height);h=min(size,(size*height+width//2)//width)
    return dict(width=w,height=h,x=(size-w)//2,y=(size-h)//2,size=size)


def canonical_box(box,width,height):
    if len(box)!=4 or any(not math.isfinite(v) or not 0<=v<=1 for v in box) or box[0]>=box[2] or box[1]>=box[3]:raise ValueError('Invalid public normalized region')
    g=letterbox_geometry(width,height);return [(g['x']+box[0]*g['width'])/960,(g['y']+box[1]*g['height'])/960,(g['x']+box[2]*g['width'])/960,(g['y']+box[3]*g['height'])/960]


def examples_for(record,item,background,cache_sha):
    from src.masked_generic_event import bind_background
    if item['role'] not in ['training','validation'] or record['role']!=item['role'] or record['media_sha256']!=item['declared_media_sha256'] or record['source']!=item['source']:raise ValueError('Frame supervision lineage/role differs')
    count=len(record['frame_indices']);times=record['timestamps_s'];rows=[]
    if item['status']=='accepted_point':
        point=record['native_pts_s'][int(item['point_frame'])]
        if abs(point-record['point_timestamp_s'])>1e-6:raise ValueError('Original corrected native point differs')
        candidates=[i for i,t in enumerate(times) if t+1e-9>=point]
        if not candidates or times[candidates[0]]-point>.500000001:raise ValueError('Positive anchor absent; never censor denominator silently')
        rows.append(dict(index=candidates[0],group='positive',label=1,label_provenance=item['provenance'],author_point_native_frame=item['point_frame']))
    elif item['status']=='accepted_author_normal_clip':
        if count<8:raise ValueError('Author normal has fewer than8 existing observations')
        rows.extend(dict(index=j*(count-1)//7,group='author_normal',label=0,label_provenance='existing_public_author_normal_scene_clip') for j in range(8))
    else:raise ValueError('Unknown label cannot enter frame matrix')
    bg=bind_background(record,item,background,cache_sha)
    rows.extend(dict(index=i,group='reviewed_background',label=0,label_provenance='assistant_visual_review_exact_observation',spatial_label_human_gold=False) for i in bg)
    for r in rows:
        i=r.pop('index');r.update(id=item['video_id']+'__'+r['group']+'__'+str(i),video_id=item['video_id'],role=item['role'],source=item['source'],observation_index=i,native_frame_index=record['frame_indices'][i],timestamp_s=times[i],previous_native_frame_index=record['frame_indices'][i-1] if i else None,previous_timestamp_s=times[i-1] if i else None,history_context_observation_indices=list(range(max(0,i-17),i+1)),scope='Only this current observation supervised. Previous/context frames are inputs, not added labels. First-derivative exact pair optimization; no GRU/multiframe hidden state.')
    return rows


def encode_bgr_png(raw,size=960):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    from PIL import Image
    if len(raw)!=size*size*3:raise ValueError('Unexpected canonical raw frame bytes')
    image=Image.frombytes('RGB',(size,size),raw,'raw','BGR');stream=io.BytesIO();image.save(stream,format='PNG',compress_level=1);png=stream.getvalue()
    decoded=Image.open(io.BytesIO(png)).convert('RGB').tobytes('raw','BGR')
    if decoded!=raw:raise ValueError('Lossless PNG roundtrip changed pixels')
    return png,hashlib.sha256(raw).hexdigest(),hashlib.sha256(png).hexdigest()


def decode_png_bgr(png,expected_png,expected_bgr,size=960):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    from PIL import Image
    if hashlib.sha256(png).hexdigest()!=expected_png:raise ValueError('Frame PNG SHA differs')
    image=Image.open(io.BytesIO(png)).convert('RGB')
    if image.size!=(size,size):raise ValueError('Canonical frame shape differs')
    raw=image.tobytes('raw','BGR')
    if hashlib.sha256(raw).hexdigest()!=expected_bgr:raise ValueError('Decoded BGR SHA differs')
    return raw
