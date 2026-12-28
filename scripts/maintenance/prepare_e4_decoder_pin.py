"""Prepare a controlled OpenCV pin diagnostic; does not submit or train."""
from __future__ import annotations
import ast
import inspect
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha


def make_wrapper(pin_target,worker_args,expected_pixels,media_root,evidence_path,required_version='5.0.0'):
    """Fresh process: pin cv2 before imports; fingerprint all pixels; frozen worker."""
    expected_expression=(f"json.loads(Path({str(expected_pixels)!r}).read_text(encoding='utf-8'))"
                         if isinstance(expected_pixels,(str,Path)) else repr(expected_pixels))
    return f'''import sys,runpy,json,hashlib
from pathlib import Path
pin=Path({str(pin_target)!r}).resolve();sys.path.insert(0,str(pin))
import cv2
if not Path(cv2.__file__).resolve().is_relative_to(pin) or cv2.__version__!={required_version!r}:raise RuntimeError('OpenCV pin did not take effect')
expected={expected_expression}
manifest=json.loads(Path({list(worker_args)[list(worker_args).index('--manifest')+1]!r}).read_text(encoding='utf-8'))
checks=[]
for item in manifest['videos']:
    vid=item['video_id'];path=Path({str(media_root)!r})/(vid+'.mp4');cap=cv2.VideoCapture(str(path));hashes=[]
    if not cap.isOpened():raise RuntimeError('Cannot decode '+vid)
    backend=cap.getBackendName()
    while True:
        ok,frame=cap.read()
        if not ok:break
        hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
    cap.release()
    if len(hashes)!=len(expected[vid]):raise RuntimeError('Frame count changed '+vid)
    checks.append(dict(video_id=vid,frames=len(hashes),decoder=backend,pixel_sha256=hashes,
        mismatching_frames=[i for i,(a,b) in enumerate(zip(hashes,expected[vid])) if a!=b]))
Path({str(evidence_path)!r}).write_text(json.dumps(dict(opencv=cv2.__version__,opencv_module=cv2.__file__,
    opencv_build=cv2.getBuildInformation(),checks=checks,training=False),indent=2),encoding='utf-8')
sys.argv={list(worker_args)!r}
runpy.run_path(sys.argv[0],run_name='__main__')
'''


def main(attempt=1):
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/decoder_pin_v059'
    out=ROOT/'outputs/system_evidence/v059_e4_decoder_pin_validation'
    previous=stage.parent/'kaggle_pilot_recovery_v056/kernel_submission/run.ipynb'
    source=''.join(json.loads(previous.read_text(encoding='utf-8'))['cells'][0]['source'])
    pixels=json.loads((out/'cpu_pixel_reference.json').read_text(encoding='utf-8'))['pixel_sha256']
    original="import torch\nmanifest="
    if source.count(original)!=1:raise ValueError('Original frozen bootstrap changed')
    install="""pin_target=Path('/tmp/e4_opencv_pin')
with (export/'decoder_pin_install.log').open('w') as handle:
    subprocess.run([sys.executable,'-m','pip','install','-q','--no-deps','--target',str(pin_target),'opencv-python-headless==5.0.0.93'],stdout=handle,stderr=subprocess.STDOUT,check=True)
"""
    helper=inspect.getsource(make_wrapper)
    source=source.replace(original,install+'\n'+helper+'\nexpected_pixels='+repr(pixels)+'\nimport torch\nmanifest=')
    source=source.replace('started=time.monotonic();children=[]',"(work/'pixel_reference.json').write_text(json.dumps(expected_pixels),encoding='utf-8')\nstarted=time.monotonic();children=[]")
    original_call='    children.append((subprocess.Popen(cmd,cwd=work,stdout=log,stderr=subprocess.STDOUT),log,dest))'
    if source.count(original_call)!=1:raise ValueError('Frozen child dispatch changed')
    replacement="""    wrapper=make_wrapper(pin_target,cmd[5:],work/'pixel_reference.json',work/'media',export/f'decoder_gpu{i}.json')
    cmd=[sys.executable,'-I','-X','utf8','-u','-c',wrapper]
"""+original_call
    source=source.replace(original_call,replacement)
    ast.parse(source)
    suffix='' if attempt==1 else f'_attempt{attempt}'
    kernel=stage/('kernel'+suffix);kernel.mkdir(exist_ok=False)
    write_new(kernel/'run.ipynb',dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=[source])],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=4))
    write_new(kernel/'kernel-metadata.json',dict(id='laqun0211/dacn-e4-decoder-v059',title='DACN E4 decoder v059',code_file='run.ipynb',language='python',kernel_type='notebook',is_private=True,enable_gpu=True,enable_internet=True,dataset_sources=['laqun0211/dacn-e4-code-v040','laqun0211/dacn-e4-v040-pilot']))
    write_new(out/('prepared_notebook'+suffix+'.json'),dict(notebook_sha256=sha(kernel/'run.ipynb'),wrapper_source_sha256=sha(Path(__file__)),source_v056_notebook_sha256=sha(previous),worker_changed=False,pinned_package='opencv-python-headless==5.0.0.93',isolation='Separate /tmp target, explicit sys.path in a fresh -I process; base cv2 is not overwritten. Pixel manifest read from scratch JSON instead of process argv.'))
    print('PREPARED',kernel,flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--attempt',type=int,default=1)
    main(parser.parse_args().attempt)
