"""Standalone inference-only probe: video pixels -> input tensor -> dense/NMS outputs.

Materialize only whitelisted inputs in scratch. Export compact JSON/JSONL.gz.
This file must remain importable outside the project bundle.
"""
from __future__ import annotations
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import zipfile
import zlib


WEIGHTS_SHA='c1fdd6dcbb09d8d2c3dae4c2c90dfcf4189fac88980c045c3eff095dba019302'
MANIFEST_SHA='b5db5e526fbf79c35171d4eaee028b155bf688963bf416d68f84a27c5b3d041e'
SELECTED={'-RE3XseZINA_00':[0,297,393],'-i9bRJWMtTo_00':[0,24,42,53,114,119],
          '20220518_acci-bg56':[0,149,298],'20220518_acci-bg6':[0,274,549]}
REFERENCE_FRAMES={('-i9bRJWMtTo_00',0),('-i9bRJWMtTo_00',53),
                  ('-i9bRJWMtTo_00',114),('20220518_acci-bg6',0)}


def digest(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def array_digest(value):
    return hashlib.sha256(value.tobytes(order='C')).hexdigest()


def encode_array(value):
    import numpy as np
    value=np.ascontiguousarray(value,dtype='<f4')
    return dict(shape=list(value.shape),dtype='float32-le',sha256=array_digest(value),
                zlib_b64=base64.b64encode(zlib.compress(value.tobytes(),6)).decode('ascii'))


def decode_array(value):
    import math
    import numpy as np
    shape=value['shape']
    if value['dtype']!='float32-le' or not shape or any(type(v)!=int or v<1 for v in shape):raise ValueError('Invalid array schema')
    count=math.prod(shape)
    if count>5_000_000:raise ValueError('Array exceeds diagnostic size budget')
    decoder=zlib.decompressobj();raw=decoder.decompress(base64.b64decode(value['zlib_b64'],validate=True),count*4+1)
    if len(raw)!=count*4 or not decoder.eof or decoder.unused_data:raise ValueError('Array byte length/stream mismatch')
    if hashlib.sha256(raw).hexdigest()!=value['sha256']:raise ValueError('Array SHA mismatch')
    result=np.frombuffer(raw,dtype='<f4').reshape(shape).copy()
    if not np.isfinite(result).all():raise ValueError('Non-finite diagnostic tensor')
    return result


def materialize(root,name,expected_sha,destination):
    """Support archive or expanded Kaggle mounts without extracting whole bundles."""
    if Path(name).name!=name or '/' in name or '\\' in name:raise ValueError('Flat whitelisted input required')
    matches=list(root.rglob(name))
    if matches:
        if any(digest(path)!=expected_sha for path in matches):raise ValueError('Conflicting mounted input '+name)
        shutil.copyfile(matches[0],destination)
    else:
        found=False
        for archive in sorted(root.rglob('*.zip')):
            with zipfile.ZipFile(archive) as bundle:
                names=[n for n in bundle.namelist() if Path(n).name==name and not n.endswith('/')]
                for member in names:
                    info=bundle.getinfo(member)
                    if info.file_size>64*1024*1024:raise ValueError('Input member exceeds scratch budget')
                    data=bundle.read(member)
                    if hashlib.sha256(data).hexdigest()!=expected_sha:raise ValueError('Archive input SHA mismatch')
                    if found and destination.read_bytes()!=data:raise ValueError('Conflicting archive inputs')
                    with destination.open('wb') as handle:handle.write(data)
                    found=True
        if not found:raise FileNotFoundError(name)
    if digest(destination)!=expected_sha:raise ValueError('Materialized input SHA mismatch')


def tensor_from_output(output):
    import torch
    while isinstance(output,(list,tuple)):output=output[0]
    if not isinstance(output,torch.Tensor):raise TypeError('Unexpected detector backend output')
    return output


def boxes(result):
    if result.boxes is None:return []
    return [dict(xyxy_norm=b,confidence=float(c),class_id=int(k)) for b,c,k in zip(
        result.boxes.xyxyn.cpu().tolist(),result.boxes.conf.cpu().tolist(),result.boxes.cls.cpu().tolist())]


def score(model,frame,device,reference_tensor=None):
    import torch
    with torch.inference_mode():
        if reference_tensor is None:
            result=model.predict(frame,imgsz=960,conf=.27,iou=.70,max_det=100,
                                 device=device,half=False,rect=True,verbose=False)[0]
            tensor=model.predictor.preprocess([frame])
            raw=model.predictor.inference(tensor)
        else:
            # Predictor was set up by a real prediction; no future/image GT input.
            tensor=torch.from_numpy(reference_tensor.copy()).to(model.predictor.device)
            raw=model.predictor.inference(tensor)
            result=model.predictor.postprocess(raw,tensor,[frame])[0]
        dense=tensor_from_output(raw).detach().float().cpu().numpy()
        image=tensor.detach().float().cpu().numpy()
        bb=boxes(result)
        return dict(tensor_shape=list(image.shape),tensor_dtype=str(tensor.dtype),tensor_sha256=array_digest(image),
            tensor_sample=image.reshape(-1)[::max(1,image.size//128)][:128].tolist(),
            dense=encode_array(dense),boxes=bb,max_confidence=max((b['confidence'] for b in bb),default=0.),
            model_parameter_dtype=str(next(model.model.parameters()).dtype),backend_fp16=bool(model.predictor.model.fp16),
            inference_device=str(tensor.device),autograd_enabled=torch.is_grad_enabled(),model_training=model.model.training),image


def run(asset_root,reference_root,out,devices,prepare=False):
    import cv2
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO
    if prepare and devices!=['cpu']:raise ValueError('Reference preparation is CPU inference only')
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    scratch=out.parent/(out.name+'_scratch');scratch.mkdir(exist_ok=False)
    materialize(asset_root,'manifest.json',MANIFEST_SHA,scratch/'manifest.json')
    materialize(asset_root,'app_best.pt',WEIGHTS_SHA,scratch/'app_best.pt')
    manifest=json.loads((scratch/'manifest.json').read_text(encoding='utf-8'))
    if set(x['video_id'] for x in manifest['videos'])!=set(SELECTED):raise ValueError('Unexpected development pilot scope')
    if any(x.get('role')!='development_smoke' for x in manifest['videos']):raise ValueError('Non-development input prohibited')
    torch.set_num_threads(2)
    if any(d!='cpu' for d in devices) and not torch.cuda.is_available():raise RuntimeError('GPU was requested but is absent')
    models={d:YOLO(str(scratch/'app_best.pt')) for d in devices}
    refs=[] if prepare else json.loads((reference_root/'reference.json').read_text(encoding='utf-8'))['frames']
    ref_map={(x['video_id'],x['frame_index']):x for x in refs}
    records=[];videos=[];start=time.monotonic()
    for item in manifest['videos']:
        vid=item['video_id'];media=scratch/(vid+'.mp4')
        materialize(asset_root,media.name,item['media_sha256'],media)
        cap=cv2.VideoCapture(str(media));backend=cap.getBackendName();fourcc=int(cap.get(cv2.CAP_PROP_FOURCC));count=0
        for frame_index in range(item['frames']):
            ok,frame=cap.read()
            if not ok:raise ValueError('Short sequential decode '+vid)
            count+=1
            if frame_index not in SELECTED[vid]:continue
            pixel_sha=array_digest(frame)
            for device,model in models.items():
                result,tensor=score(model,frame,device)
                record=dict(video_id=vid,frame_index=frame_index,source='native_video',device=device,
                    pixel_sha256=pixel_sha,pixel_shape=list(frame.shape),pixel_mean_bgr=np.mean(frame,axis=(0,1)).tolist(),
                    decoder=backend,**result)
                records.append(record)
                if prepare and (vid,frame_index) in REFERENCE_FRAMES:
                    png=f'{vid}_f{frame_index}.png';cv2.imwrite(str(reference_root/png),frame)
                    ref=dict(video_id=vid,frame_index=frame_index,png=png,png_sha256=digest(reference_root/png),pixel_sha256=pixel_sha)
                    if vid=='-i9bRJWMtTo_00' and frame_index==53:
                        ref['tensor']=encode_array(tensor)
                    refs.append(ref)
            if not prepare and (vid,frame_index) in ref_map:
                ref=ref_map[(vid,frame_index)];png=reference_root/ref['png']
                if digest(png)!=ref['png_sha256']:raise ValueError('Reference image SHA mismatch')
                fixed=cv2.imread(str(png))
                if fixed is None or array_digest(fixed)!=ref['pixel_sha256']:raise ValueError('Lossless reference pixels mismatch')
                for device,model in models.items():
                    result,_=score(model,fixed,device)
                    records.append(dict(video_id=vid,frame_index=frame_index,source='reference_png',device=device,
                        pixel_sha256=array_digest(fixed),pixel_shape=list(fixed.shape),**result))
                    if 'tensor' in ref:
                        result,_=score(model,fixed,device,decode_array(ref['tensor']))
                        records.append(dict(video_id=vid,frame_index=frame_index,source='reference_tensor',device=device,
                            pixel_sha256=array_digest(fixed),pixel_shape=list(fixed.shape),**result))
        if cap.read()[0]:raise ValueError('Long sequential decode '+vid)
        cap.release();videos.append(dict(video_id=vid,frames=count,media_sha256=digest(media),decoder=backend,fourcc=fourcc))
        print('PARITY_PROBE',vid,count,'frames',flush=True)
    if prepare:
        with (reference_root/'reference.json').open('x',encoding='utf-8') as handle:json.dump(dict(frames=refs),handle,indent=2)
    with gzip.open(out/'probe_records.jsonl.gz','xt',encoding='utf-8') as handle:
        for record in records:handle.write(json.dumps(record,separators=(',',':'))+'\n')
    summary=dict(status='INFERENCE_PROBE_COMPLETE',training=False,torch=torch.__version__,ultralytics=ultralytics.__version__,
        opencv=cv2.__version__,numpy=np.__version__,platform=platform.platform(),python=sys.version,
        opencv_build=cv2.getBuildInformation(),gpu_devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        devices=devices,videos=videos,record_count=len(records),selected_frames=sum(len(v) for v in SELECTED.values()),
        weights_sha256=WEIGHTS_SHA,manifest_sha256=MANIFEST_SHA,worker_sha256=digest(Path(__file__)),
        output_sha256=digest(out/'probe_records.jsonl.gz'),elapsed_s=time.monotonic()-start)
    with (out/'probe_summary.json').open('x',encoding='utf-8') as handle:json.dump(summary,handle,indent=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset-root',type=Path,required=True)
    parser.add_argument('--reference-root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--devices',nargs='+',default=['cpu'])
    parser.add_argument('--prepare-reference',action='store_true')
    args=parser.parse_args();run(args.asset_root,args.reference_root,args.out,args.devices,args.prepare_reference)
