"""Standalone CPU pixel contract probe with explicit range/color conversion.

No training, image export or dependency on the project workspace.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


def digest(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def read_frame(stream,size):
    chunks=[];remaining=size
    while remaining:
        value=stream.read(remaining)
        if not value:
            if remaining==size:return None
            raise ValueError('Truncated raw BGR frame')
        chunks.append(value);remaining-=len(value)
    return b''.join(chunks)


def executable():
    found=shutil.which('ffmpeg')
    if found:return found
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def frames(media,width,height,matrix,scratch):
    if matrix not in ['auto','bt601','bt709']:raise ValueError('Undeclared conversion matrix')
    if width<1 or height<1 or width*height*3>32*1024*1024:raise ValueError('Frame exceeds probe budget')
    vf=f'scale=in_color_matrix={matrix}:in_range=tv:out_range=pc:flags=bicubic,format=bgr24'
    command=[executable(),'-hide_banner','-loglevel','error','-nostdin','-threads','1','-hwaccel','none',
             '-i',str(media),'-filter_threads','1','-vf',vf,'-fps_mode','passthrough','-f','rawvideo','pipe:1']
    with tempfile.TemporaryFile(dir=scratch) as error:
        process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=error)
        try:
            while True:
                value=read_frame(process.stdout,width*height*3)
                if value is None:break
                yield value
            returncode=process.wait()
            error.seek(0)
            if returncode:raise RuntimeError('FFmpeg decode failed: '+error.read().decode('utf-8','replace')[-1800:])
        finally:
            process.stdout.close()
            if process.poll() is None:process.terminate();process.wait()


def run(media_root,reference_path,out):
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    reference=json.loads(reference_path.read_text(encoding='utf-8'));checks=[]
    for vid,spec in reference['videos'].items():
        media=media_root/(vid+'.mp4')
        if digest(media)!=spec['media_sha256']:raise ValueError('Source bytes differ '+vid)
        for matrix in ['auto','bt601']:
            values=[hashlib.sha256(value).hexdigest() for value in frames(media,spec['width'],spec['height'],matrix,out.parent)]
            if len(values)!=len(spec['pixel_sha256']):raise ValueError('Decoded count differs '+vid)
            bad=[i for i,(a,b) in enumerate(zip(values,spec['pixel_sha256'])) if a!=b]
            checks.append(dict(video_id=vid,matrix=matrix,frames=len(values),mismatching_frames=bad,pixel_sha256=values))
            print('EXPLICIT_MATRIX_PROBE',vid,matrix,'frames',len(values),'mismatches',len(bad),flush=True)
    version=subprocess.run([executable(),'-version'],capture_output=True,text=True,encoding='utf-8',check=True).stdout
    result=dict(status='PIXEL_CONTRACT_PROBE_COMPLETE',training=False,model_inference=False,
        executable=executable(),ffmpeg_version=version,reference_sha256=digest(reference_path),
        checks=checks,elapsed_s=time.monotonic()-start,
        interpretation='auto respects source metadata; explicit bt601 is only a legacy-compatibility contract. Exact pixels do not prove physical color correctness or better accident detection. No source file, label, threshold or historical cache changed.')
    with (out/'explicit_matrix_summary.json').open('x',encoding='utf-8') as handle:json.dump(result,handle,indent=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--media-root',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();run(args.media_root,args.reference,args.out)
