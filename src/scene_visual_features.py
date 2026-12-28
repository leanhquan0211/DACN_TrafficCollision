"""Frozen generic scene embeddings, explicit sampled FFmpeg pixels and PTS.

Inference is always CPU FP32. This module contains no fitting or optimizer.
"""
from __future__ import annotations
import base64
from collections import deque
from fractions import Fraction
import json
from pathlib import Path
import queue
import re
import subprocess
import threading

from src.explicit_video_decoder import tools,color_contract
from src.training_platform_guard import require_kaggle_compute
from scripts.maintenance.ffmpeg_pixel_contract import read_frame

SELECT_RE=re.compile(r'n:([\d.]+) pts:([-\d.]+) t:([-\d.]+).*?select_out:(-?\d+)',re.DOTALL)
WEIGHT_SHA256='f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36'
DIMENSIONS=1792


def parse_selection(line,time_base):
    match=SELECT_RE.search(line)
    if match is None:return None
    n,pts,logged_time,selected=match.groups()
    if int(selected)<0:return None
    frame=float(n);ticks=float(pts)
    if not frame.is_integer() or not ticks.is_integer():raise ValueError('Non-integer source index or PTS')
    timestamp=float(Fraction(int(ticks))*Fraction(time_base))
    if abs(timestamp-float(logged_time))>1e-6:raise ValueError('FFmpeg filter and stream time bases disagree')
    return int(frame),int(ticks),timestamp


class SelectionLogParser:
    """FFmpeg writes selection prefix and result in separate av_log calls.

    Decoder-thread messages can interleave between those calls. Retain incomplete
    records across newlines instead of assuming each log line is a full record.
    """
    def __init__(self,time_base):self.time_base=time_base;self.pending='';self.records=0;self.native_pts_ticks=[]
    def feed(self,text):
        self.pending+=text;items=[]
        while (match:=SELECT_RE.search(self.pending)) is not None:
            record=match.group(0);self.pending=self.pending[match.end():];self.records+=1
            native_index=int(float(match.group(1)));ticks=int(float(match.group(2)))
            if native_index!=len(self.native_pts_ticks):raise ValueError('Non-contiguous native frame log')
            if self.native_pts_ticks and ticks<=self.native_pts_ticks[-1]:raise ValueError('Non-increasing native source PTS')
            self.native_pts_ticks.append(ticks)
            value=parse_selection(record,self.time_base)
            if value is not None:items.append(value)
        if len(self.pending)>1024*1024:raise ValueError('Unbounded/incomplete selection log record')
        return items


def stream_info(path):
    require_kaggle_compute()
    _,ffprobe=tools()
    raw=subprocess.run([ffprobe,'-v','error','-select_streams','v:0','-show_streams','-of','json',str(path)],capture_output=True,encoding='utf-8',check=True)
    streams=json.loads(raw.stdout)['streams']
    if len(streams)!=1:raise ValueError('Ambiguous stream')
    stream=streams[0];color=color_contract(stream,'metadata_sdr')
    return stream,color


def selected_frames(path,size=640,interval_s=.125):
    """Yield native frame index, source-relative PTS, resized letterboxed BGR.

    Selection is causal minimum-spacing sampling, independent of any GT point.
    Parse integer PTS/index from FFmpeg's select-filter debug output, drain stderr
    concurrently and require a one-to-one correspondence with every raw frame.
    """
    if size not in [320,640,960] or not .02<=interval_s<=1:raise ValueError('Unvalidated feature resolution/rate')
    ffmpeg,_=tools();stream,color=stream_info(path)
    selector=f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{interval_s-1e-6:.6f})'"
    resize=f"scale={size}:{size}:force_original_aspect_ratio=decrease:in_color_matrix={color['matrix']}:in_range={color['input_range']}:out_range=pc:flags=bicubic"
    vf=selector+','+resize+f',format=bgr24,pad={size}:{size}:(ow-iw)/2:(oh-ih)/2:color=0x727272'
    cmd=[ffmpeg,'-hide_banner','-loglevel','debug','-nostdin','-threads','1','-hwaccel','none','-copyts','-noautorotate','-i',str(path),
        '-map','0:v:0','-an','-sn','-dn','-filter_threads','1','-vf',vf,'-vsync','0','-f','rawvideo','pipe:1']
    process=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE);metadata=queue.Queue();errors=deque(maxlen=30);reader_errors=[]
    parser=SelectionLogParser(stream['time_base'])
    def drain():
        try:
            for raw in iter(process.stderr.readline,b''):
                line=raw.decode('utf-8','replace');errors.append(line[-800:])
                for item in parser.feed(line):metadata.put(item)
        except Exception as exc:reader_errors.append(repr(exc))
        finally:metadata.put(None)
    reader=threading.Thread(target=drain,daemon=True);reader.start();origin=None;last_index=-1;last_time=None
    try:
        while True:
            raw=read_frame(process.stdout,size*size*3)
            if raw is None:break
            try:item=metadata.get(timeout=10)
            except queue.Empty:raise RuntimeError('No source metadata after frame '+str(last_index)+'; reader_errors='+repr(reader_errors)+'; stderr_tail='+''.join(errors)[-4000:])
            if item is None:raise ValueError('Raw frame has no source PTS/index')
            index,ticks,timestamp=item
            if origin is None:origin=timestamp
            timestamp-=origin
            if index<=last_index or (last_time is not None and timestamp<=last_time):raise ValueError('Non-increasing sampled source clock/index')
            yield index,timestamp,raw,dict(stream=stream,color=color,source_pts_origin_s=origin,source_pts_ticks=ticks,native_pts_ticks=parser.native_pts_ticks)
            last_index=index;last_time=timestamp
        code=process.wait();reader.join(timeout=10)
        if reader.is_alive() or reader_errors:raise RuntimeError('PTS log reader failed '+repr(reader_errors))
        if code:raise RuntimeError('FFmpeg failed '+''.join(errors)[-3000:])
        if metadata.get(timeout=5) is not None:raise ValueError('Selected PTS has no output raw frame')
    finally:
        process.stdout.close()
        if process.poll() is None:process.terminate();process.wait()
        process.stderr.close();reader.join(timeout=5)


class FrozenSceneEncoder:
    def __init__(self,weight,threads=4):
        require_kaggle_compute()
        import hashlib
        import torch
        from ultralytics import YOLO
        with Path(weight).open('rb') as handle:actual=hashlib.file_digest(handle,'sha256').hexdigest()
        if actual!=WEIGHT_SHA256:raise ValueError('Only frozen public COCO vehicle weights are allowed')
        torch.set_num_threads(threads)
        self.model=YOLO(str(weight)).model.cpu().float().eval()
        self.layers=list(self.model.model)[:10]
        if not all(layer.f==-1 for layer in self.layers):raise ValueError('Backbone layout changed')
        for param in self.model.parameters():param.requires_grad_(False)
        self.batch_size=4

    def encode(self,frames,size=640):
        import numpy as np
        import torch
        from torch.nn import functional as F
        count=len(frames)
        if not 1<=count<=4:raise ValueError('Fixed inference batch is4, pad only final short batch')
        padded=list(frames)+[frames[-1]]*(4-count)
        array=np.stack([np.frombuffer(value,np.uint8).reshape(size,size,3)[...,::-1].copy() for value in padded])
        x=torch.from_numpy(array).permute(0,3,1,2).contiguous().float().div_(255.)
        pools=[]
        with torch.inference_mode():
            for index,layer in enumerate(self.layers):
                x=layer(x)
                if index in [4,6,9]:pools.append(F.adaptive_avg_pool2d(x,(2,2)).flatten(1))
            result=torch.cat(pools,dim=1)[:count].numpy()
        if result.shape!=(count,DIMENSIONS) or not np.isfinite(result).all():raise ValueError('Invalid scene feature')
        return result


def pack_features(array):
    import numpy as np
    value=np.asarray(array,dtype='<f2')
    if not np.isfinite(value).all():raise ValueError('Feature quantization overflow')
    return base64.b64encode(value.tobytes()).decode('ascii')


def unpack_features(encoded,frames):
    import numpy as np
    raw=base64.b64decode(encoded,validate=True)
    if len(raw)!=frames*DIMENSIONS*2:raise ValueError('Feature tensor byte budget mismatch')
    result=np.frombuffer(raw,dtype='<f2').reshape(frames,DIMENSIONS).astype(np.float32)
    if not np.isfinite(result).all():raise ValueError('Invalid stored feature')
    return result
