"""Remote-only unit/import/real-media pilot before any full multimodal batch."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile


def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def materialize(name,expected,root,destination):
    from src.cloud_media_sources import attached_roots
    candidates=[Path.cwd()/name]
    candidates += [p/'real_videos'/name for p in attached_roots(root,'picekl','accident')]
    pilot_roots=attached_roots(root,'laqun0211','dacn-e4-v040-pilot')
    code_roots=attached_roots(root,'laqun0211','dacn-e4-multimodal-full-code-v079')
    for directory in pilot_roots+code_roots:candidates.extend(directory.rglob(name))
    for path in candidates:
        if path.is_file() and sha(path)==expected:return path
    for archive in [a for directory in pilot_roots+code_roots for a in directory.rglob('*.zip')]:
        with zipfile.ZipFile(archive) as zipped:
            for info in zipped.infolist():
                if Path(info.filename).name!=name:continue
                raw=zipped.read(info)
                if hashlib.sha256(raw).hexdigest()!=expected:continue
                target=destination/name
                if target.exists() and sha(target)!=expected:raise ValueError('Scratch name collision')
                if not target.exists():target.write_bytes(raw)
                return target
    raise FileNotFoundError('Required whitelisted input '+name)


def main(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    import torch
    import cv2
    import torchvision
    import ultralytics
    from src.kaggle_multimodal import CausalMultimodalEncoder,extract_record,CLEAN_EXPERT_SHA256
    from src.scene_visual_features import WEIGHT_SHA256
    out=args.out
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True);scratch=Path('/tmp/multimodal_pilot_media');scratch.mkdir(exist_ok=True)
    tests=subprocess.run([sys.executable,'-m','unittest','tests.test_scene_visual_features','tests.test_scene_visual_model','tests.test_kaggle_multimodal_guard','tests.test_multimodal_temporal_heads','tests.test_multimodal_final_continuation','-v'],capture_output=True,text=True)
    (out/'unit_tests.log').write_text(tests.stdout+tests.stderr)
    if tests.returncode:raise RuntimeError('Remote unit tests failed before full data/model dispatch')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);from src.kaggle_multimodal import CausalMultimodalEncoder;print('ISOLATED_CLOUD_BUNDLE_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True)
    (out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise RuntimeError('Isolated bundle import failed')
    if args.device.startswith('cuda') and torch.cuda.device_count()<1:raise RuntimeError('Expected free Kaggle GPU')
    weight=materialize('yolov8n.pt',WEIGHT_SHA256,args.input,scratch)
    app_weight=materialize('b0_clean_control.pt',CLEAN_EXPERT_SHA256,args.input,scratch) if args.clean_expert else None
    encoder=CausalMultimodalEncoder(weight,device=args.device,app_weight=app_weight);manifest=json.loads(args.manifest.read_text());results=[];started=time.monotonic()
    for item in manifest['records']:
        media=materialize(item['video_id']+'.mp4',item['declared_media_sha256'],args.input,scratch)
        record=extract_record(item,media,encoder,verify_single_current=True)
        with gzip.open(out/(item['video_id']+'.jsonl.gz'),'xt',encoding='utf-8') as handle:handle.write(json.dumps(record,separators=(',',':'))+'\n')
        results.append(dict(video_id=item['video_id'],frames=len(record['timestamps_s']),dimensions=record['feature_shape'][1],media_sha256=record['media_sha256'],pixel_sha256=record['resized_bgr_concat_sha256'],streaming_current_frame_checks=record['streaming_current_frame_checks']))
        print('PILOT_REAL_VIDEO_PASS',item['video_id'],record['feature_shape'],flush=True)
    # Check public source mounting remotely, never download the public dataset on laptop.
    try:
        import kagglehub
        public=kagglehub.dataset_download('picekl/accident/versions/9',path='real_videos/-RE3XseZINA_00.mp4')
        public_path=Path(public)
        if public_path.is_dir():public_path=public_path/'real_videos/-RE3XseZINA_00.mp4'
        public_check=dict(status='HASH_VERIFIED',path=str(public_path),sha256=sha(public_path))
        if public_check['sha256']!=next(r['declared_media_sha256'] for r in manifest['records'] if r['video_id']=='-RE3XseZINA_00'):raise ValueError('Public version bytes differ')
    except Exception as exc:public_check=dict(status='NEEDS_SOURCE_MOUNT_FIX',error=repr(exc))
    versions={name:subprocess.run([name,'-version'],capture_output=True,text=True).stdout for name in ['ffmpeg','ffprobe']}
    summary=dict(status='KAGGLE_MULTIMODAL_REAL_VIDEO_PILOT_COMPLETE',training=False,results=results,elapsed_s=time.monotonic()-started,
        torch=torch.__version__,torchvision=torchvision.__version__,ultralytics=ultralytics.__version__,opencv=cv2.__version__,opencv_build=cv2.getBuildInformation(),
        ffmpeg=versions,devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],video_weight_sha256=sha(encoder.weight_path),
        public_source_check=public_check,preflight_unit_returncode=tests.returncode,isolated_import_returncode=probe.returncode,
        effective_device=args.device,
        scope='New all-Kaggle feature contract. Does not mix or overwrite stopped WindowsCPU caches and does not claim historical pixel/numerical parity.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps({k:v for k,v in summary.items() if k not in ['ffmpeg','opencv_build']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path('/kaggle/input'));parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--clean-expert',action='store_true');parser.add_argument('--device',default='cuda:0');main(parser.parse_args())
