"""CPU FFmpeg BGR decoder with explicit stream, color/range and source PTS.

Restricted to constant-size 8-bit SDR YUV420 streams. Unsupported metadata
fails closed; old caches and OpenCV replay are never changed by this reader.
"""
from __future__ import annotations
from fractions import Fraction
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def tools():
    ffmpeg=shutil.which('ffmpeg');ffprobe=shutil.which('ffprobe')
    if not ffmpeg or not ffprobe:raise RuntimeError('Explicit decoder requires ffmpeg and ffprobe')
    return ffmpeg,ffprobe


def color_contract(stream, mode):
    if stream.get('pix_fmt') not in ['yuv420p','yuvj420p']:raise ValueError('Unvalidated pixel format')
    if stream.get('color_transfer') in ['smpte2084','arib-std-b67']:raise ValueError('HDR is not validated')
    rotations=[s.get('rotation',0) for s in stream.get('side_data_list',[])]+[stream.get('tags',{}).get('rotate',0)]
    if any(float(v)%360 for v in rotations):raise ValueError('Rotated streams require a separate contract')
    declared=stream.get('color_range','unknown')
    if declared in ['tv','mpeg']:range_value='tv';range_source='declared_limited'
    elif declared in ['pc','jpeg']:range_value='pc';range_source='declared_full'
    elif stream['pix_fmt']=='yuvj420p':range_value='pc';range_source='jpeg_pixel_format'
    elif declared in ['unknown','unspecified',None]:range_value='tv';range_source='explicit_unspecified_8bit_yuv_policy'
    else:raise ValueError('Unvalidated color range')
    if mode=='legacy_bt601_limited':matrix='bt601';range_value='tv';range_source='legacy_compatibility_override'
    elif mode=='metadata_sdr':
        name=stream.get('color_space','unknown')
        if name=='bt709':matrix='bt709'
        elif name in ['smpte170m','bt470bg']:matrix='bt601'
        elif name in ['unknown','unspecified',None]:matrix='bt601'
        else:raise ValueError('Unvalidated color matrix')
    else:raise ValueError('Undeclared decoder mode')
    return dict(mode=mode,matrix=matrix,input_range=range_value,range_provenance=range_source,output_range='pc',
        filter=f'scale=in_color_matrix={matrix}:in_range={range_value}:out_range=pc:flags=bicubic,format=bgr24')


def inspect_media(path, mode='metadata_sdr'):
    _,ffprobe=tools()
    command=[ffprobe,'-v','error','-select_streams','v:0','-show_streams','-show_frames','-of','json',str(path)]
    result=json.loads(subprocess.run(command,capture_output=True,check=True,encoding='utf-8').stdout)
    if len(result['streams'])!=1:raise ValueError('Expected one selected stream')
    stream=result['streams'][0];contract=color_contract(stream,mode);base=Fraction(stream['time_base']);ticks=[]
    for frame in result['frames']:
        if (frame.get('width'),frame.get('height'),frame.get('pix_fmt'))!=(stream['width'],stream['height'],stream['pix_fmt']):raise ValueError('Dynamic stream shape/format')
        value=frame.get('best_effort_timestamp',frame.get('pts'))
        if value is None:raise ValueError('Missing source presentation timestamp')
        tick=int(value)
        if ticks and tick<=ticks[-1]:raise ValueError('Non-increasing presentation timestamps')
        ticks.append(tick)
    if not ticks:raise ValueError('No source frames')
    if stream['width']*stream['height']*3>32*1024*1024:raise ValueError('Frame size exceeds validated budget')
    return dict(stream=stream,color=contract,time_base=str(base),pts_ticks=ticks,
        timestamps_s=[float((t-ticks[0])*base) for t in ticks],timestamp_origin_ticks=ticks[0],
        timestamp_policy='best_effort_timestamp in display order, normalized to first source PTS; never frame_index/fps')


def decode(path, metadata, scratch):
    """Yield (index, source-relative PTS seconds, BGR bytes); check full count."""
    ffmpeg,_=tools();stream=metadata['stream'];size=stream['width']*stream['height']*3
    command=[ffmpeg,'-hide_banner','-loglevel','error','-nostdin','-threads','1','-hwaccel','none',
        '-noautorotate','-i',str(path),'-map','0:v:0','-an','-sn','-dn','-filter_threads','1',
        '-vf',metadata['color']['filter'],'-fps_mode','passthrough','-f','rawvideo','pipe:1']
    with tempfile.TemporaryFile(dir=scratch) as error:
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=error)
        try:
            for i,t in enumerate(metadata['timestamps_s']):
                parts=[];remaining=size
                while remaining:
                    value=process.stdout.read(remaining)
                    if not value:raise ValueError(f'Decoder ended before source PTS frame {i}')
                    parts.append(value);remaining-=len(value)
                yield i,t,b''.join(parts)
            if process.stdout.read(1):raise ValueError('Decoder produced more frames than source PTS')
            code=process.wait();error.seek(0)
            if code:raise RuntimeError(error.read().decode('utf-8','replace')[-1800:])
        finally:
            process.stdout.close()
            if process.poll() is None:process.terminate();process.wait()
