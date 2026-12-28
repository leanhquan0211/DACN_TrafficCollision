"""Bounded public Range/CRC/media probe, not a split, label release or model run."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import urllib.request
import zlib

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha
from src.storage_paths import inside

REVISION='6b11c79731309da5cb39f4c18a8a86697b3f7ad5'
OUT=ROOT/'outputs/data_audits/v057_post_e4_research_audit'
RAW=inside(ROOT,'data_raw/so_tad/public_probe_v1')
MEMBERS=['train/85.mp4','train/150.mp4','train/646.mp4','train/698.mp4']


def checked_range(url,start,end,budget):
    size=end-start+1
    if size<1 or size>budget[0]:raise ValueError('Range exceeds explicit remaining byte budget')
    req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity','User-Agent':'DACN-public-source-audit'})
    with urllib.request.urlopen(req,timeout=45) as response:
        cr=response.headers.get('Content-Range','')
        if response.status!=206 or not re.fullmatch(rf'bytes {start}-{end}/[0-9]+',cr):
            raise ValueError('Server did not honor the exact bounded Range: '+str(response.status)+' '+cr)
        body=response.read(size+1)
    if len(body)!=size:raise ValueError('Truncated or overlong Range')
    budget[0]-=size
    return body


def main(round_number=1):
    import cv2
    from PIL import Image,ImageDraw
    names=MEMBERS if round_number==1 else ['train/148.mp4','train/155.mp4','train/131.mp4']
    stem='so_tad_media_probe' if round_number==1 else 'so_tad_media_probe_round2'
    if (OUT/(stem+'.json')).exists():raise FileExistsError('Completed probe is immutable')
    if not (OUT/'artifact_identity.json').is_file():raise ValueError('Unreserved audit')
    old=ROOT/'outputs/audits/accident_public/source_checks'
    members={x['path']:x for x in json.loads((old/'sotad_members.json').read_text())}
    keys={line.split()[0]:int(line.split()[1]) for line in (old/'sotad_Appendix.txt').read_text().splitlines() if line.strip()}
    budget=[16*1024*1024];result=[]
    sheet=Image.new('RGB',(1600,220*len(names)),(20,20,20));draw=ImageDraw.Draw(sheet)
    for row,name in enumerate(names):
        spec=members[name];disk=spec['disk'];volume=f'so_tad.z{disk+1:02d}' if disk<50 else 'so_tad.zip'
        url=f'https://huggingface.co/datasets/cccccxy/so-tad/resolve/{REVISION}/{volume}'
        off=spec['header_offset'];header=checked_range(url,off,off+29,budget)
        fields=struct.unpack('<4s5H3I2H',header)
        if fields[0]!=b'PK\x03\x04' or fields[3]!=spec['method']:raise ValueError('Local header mismatch')
        name_len,extra_len=fields[-2:]
        local_name=checked_range(url,off+30,off+29+name_len,budget).decode('utf-8' if fields[2]&2048 else 'cp437')
        if local_name!=name:raise ValueError('Member name mismatch')
        start=off+30+name_len+extra_len;end=start+spec['compressed_bytes']-1
        if end>=536870912:raise ValueError('This small probe deliberately refuses members spanning volumes')
        data=checked_range(url,start,end,budget)
        data=zlib.decompress(data,-15) if spec['method']==8 else data
        if len(data)!=spec['size_bytes'] or f'{zlib.crc32(data)&0xffffffff:08x}'!=spec['crc32']:raise ValueError('Member CRC/size mismatch')
        dest=RAW/Path(name);dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if dest.read_bytes()!=data:raise ValueError('Existing raw probe differs; do not overwrite')
        else:
            with dest.open('xb') as handle:handle.write(data)
        cap=cv2.VideoCapture(str(dest));reported=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
        key=keys.get(Path(name).name)
        sample=[0,reported//4,reported//2,3*reported//4,reported-1] if key is None else [max(0,key-3),max(0,key-1),key,min(reported-1,key+1),min(reported-1,key+5)]
        images={};pts=[];count=0
        while True:
            ok,frame=cap.read()
            if not ok:break
            pts.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
            if count in sample:images[count]=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            count+=1
        cap.release()
        if count!=reported or count==0 or any(b<=a for a,b in zip(pts,pts[1:])):raise ValueError('Decode count/PTS failed')
        if key is not None and not 0<=key<count:raise ValueError('Keyframe outside decoded media')
        for col,frame in enumerate(sample):
            tile=images[frame].copy();tile.thumbnail((318,185));sheet.paste(tile,(col*320,row*220+32))
            draw.text((col*320+3,row*220+3),f'{name} f={frame} key={key}',fill='white')
        result.append(dict(member=name,raw_path=dest.relative_to(ROOT).as_posix(),sha256=sha(dest),crc32=spec['crc32'],
            bytes=len(data),source_volume=volume,revision=REVISION,decoded_frames=count,reported_frames=reported,
            fps=fps,duration_s=pts[-1]+(pts[-1]-pts[-2]),appendix_keyframe=key,
            keyframe_timestamp_s=pts[key] if key is not None else None,preview_frames=sample,
            author_code_class='accident' if int(Path(name).stem)<400 else 'normal',
            usage='consumed_source_feasibility_probe_only; never an untouched final-test item'))
        print('SOURCE_PROBE',name,count,'frames',fps,'fps',flush=True)
    sheet.save(OUT/(stem+'.jpg'),quality=94)
    write_new(OUT/(stem+'.json'),dict(status='PUBLIC_MEMBERS_CRC_AND_FULL_DECODE_VERIFIED',
        round=round_number,script_sha256=sha(Path(__file__)),
        network_bytes=16*1024*1024-budget[0],sampling='Round1: two smallest Appendix-listed train clips and two smallest other train clips. Round2: next three smallest Appendix-listed train clips. Feasibility sampling by size, not representative sampling.',
        clips=result,image_sha256=sha(OUT/(stem+'.jpg')),training_executed=False,
        limits='No benchmark split, collision-pair labels or first-contact labels certified. Author keyframe convention, scope, cross-dataset duplicates and physical camera/source independence require review. No full archive download.'))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--round',type=int,choices=[1,2],default=1)
    main(parser.parse_args().round)
