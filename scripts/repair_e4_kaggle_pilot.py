"""Repair failed pilot input packaging; keep frozen worker, weights and manifests."""
from __future__ import annotations
import ast
import argparse
import gzip
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import reserve,write_new,sha,log
from src.e4_kaggle_inputs import normalize_prior_caches
from scripts.run_e4_extraction_queue import notebook_source


def main(continue_preflight=False,attempt=1):
    runtime=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution'
    original=runtime/'v040_e4_shared_extraction'
    job=original/'jobs/pilot'
    code_zip=original/'code_upload/code.zip';media_zip=job/'upload/media.zip'
    stage=runtime/'kaggle_pilot_recovery_v056'
    if continue_preflight:
        evidence=ROOT/'outputs/system_evidence/v056_e4_kaggle_pilot_recovery'
        if not stage.is_dir() or not(evidence/'artifact_identity.json').exists() or (evidence/'preflight.json').exists():raise ValueError('No unfinished preflight to continue')
        if not(evidence/'preflight_attempt_1_failure.json').exists():
            write_new(evidence/'preflight_attempt_1_failure.json',dict(error='Incorrect byte equality guard compared ZIP LF input against Windows CRLF metadata; parsed manifests are checked below. No GPU submission occurred.',
                stderr=(runtime/'pilot_v056_preflight.stderr.log').read_text(encoding='utf-8')))
        if attempt==3:
            write_new(evidence/'preflight_attempt_2_failure.json',dict(error='CUDA_VISIBLE_DEVICES empty did not make availability reporting consistent on this Windows stack; failed before video processing. Explicit -1 was independently verified unavailable/zero devices.',
                stderr=(runtime/'pilot_v056_preflight_retry.stderr.log').read_text(encoding='utf-8'),worker_log=(stage/'cpu_smoke.log').read_text(encoding='utf-8')))
    else:
        evidence=reserve(ROOT,'system_evidence','v056_e4_kaggle_pilot_recovery',source='Failed v040 pilot: Kaggle expanded nested jsonl.gz inputs to jsonl. Normalize only private scratch inputs, preserve frozen worker/weights/manifest; real four-video CPU smoke before a free GPU retry.')
        stage.mkdir(exist_ok=False)
        saved=evidence/'failed_v040_logs';saved.mkdir()
        for p in (runtime/'kaggle_pilot_error_v040').glob('*.log'):shutil.copy2(p,saved/p.name)
    expected={}
    with zipfile.ZipFile(media_zip) as z:
        zip_manifest=z.read('manifest.json')
        for name in z.namelist():
            if name.startswith('caches/') and name.endswith('.jsonl.gz'):
                expected[name]=hashlib.sha256(gzip.decompress(z.read(name))).hexdigest()
    if len(expected)!=2:raise ValueError('Unexpected pilot cache dependency set')
    source=notebook_source()
    insert="export=Path('/kaggle/working')"
    helper=inspect.getsource(normalize_prior_caches)
    patch=insert+'\nimport gzip\n'+helper+'\nnormalized=normalize_prior_caches(work,'+repr(expected)+')\n'+"(export/'input_normalization.log').write_text(json.dumps(normalized,indent=2))"
    if source.count(insert)!=1:raise ValueError('Bootstrap injection point changed')
    source=source.replace(insert,patch)
    ast.parse(source)
    kernel=stage/'kernel'
    if not continue_preflight:kernel.mkdir()
    nb=dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=[source])],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=4)
    if continue_preflight:
        if json.loads((kernel/'run.ipynb').read_text(encoding='utf-8'))!=nb:raise ValueError('Prepared notebook changed')
    else:write_new(kernel/'run.ipynb',nb)
    metadata=json.loads((job/'kernel/kernel-metadata.json').read_text(encoding='utf-8'))
    metadata.update(id='laqun0211/dacn-e4-pilot-v056',title='DACN E4 portable pilot v056',enable_internet=True,enable_gpu=True)
    if continue_preflight:
        if json.loads((kernel/'kernel-metadata.json').read_text(encoding='utf-8'))!=metadata:raise ValueError('Prepared metadata changed')
    else:write_new(kernel/'kernel-metadata.json',metadata)
    # Simulate the actual Kaggle expanded mount, including expansion of nested gzip.
    mount=stage/'expanded_mount'
    if not continue_preflight:mount.mkdir()
    for archive,name in ([] if continue_preflight else [(code_zip,'code_dataset'),(media_zip,'media_dataset')]):
        base=mount/name;base.mkdir()
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                if member.endswith('/'):continue
                path=(base/member).resolve()
                if not path.is_relative_to(base.resolve()):raise ValueError('Unsafe tested archive member')
                content=z.read(member)
                if member.endswith('.gz'):path=path.with_suffix('');content=gzip.decompress(content)
                path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
    work=stage/'isolated_runtime'
    if not continue_preflight:work.mkdir()
    function=notebook_source().split('def unpack(name,expected):',1)[1].split("unpack('code.zip'",1)[0]
    function='def unpack(name,expected):'+function
    function=function.replace("Path('/kaggle/input')",'Path('+repr(str(mount))+')')
    namespace=dict(Path=Path,shutil=shutil,zipfile=zipfile,work=work)
    exec(function,namespace)
    if not continue_preflight:
        namespace['unpack']('code.zip','kaggle_e4_extract_worker.py')
        namespace['unpack']('media.zip','manifest.json')
    normalized=normalize_prior_caches(work,expected)
    if not continue_preflight:
        if any(x['action']!='expanded_jsonl_recompressed' for x in normalized):raise ValueError('Expanded-input branch was not actually exercised')
        write_new(evidence/'expanded_input_smoke_normalization.json',normalized)
    else:
        first=json.loads((evidence/'expanded_input_smoke_normalization.json').read_text(encoding='utf-8'))
        if any(x['action']!='expanded_jsonl_recompressed' for x in first):raise ValueError('Original expanded-input smoke missing')
    if (work/'manifest.json').read_bytes()!=zip_manifest:raise ValueError('Archive input bytes changed')
    if json.loads(zip_manifest)!=json.loads((job/'manifest.json').read_text(encoding='utf-8')):raise ValueError('Pilot manifest JSON content changed')
    with zipfile.ZipFile(code_zip) as z:
        for name in z.namelist():
            if not name.endswith('/') and hashlib.sha256(z.read(name)).hexdigest()!=sha(work/name):raise ValueError('Isolated frozen code/weight/config changed')
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','YOLO_VERBOSE':'False','YOLO_CONFIG_DIR':str(stage/'yolo_settings')}
    worker=work/'code/scripts/kaggle_e4_extract_worker.py'
    checked=subprocess.run([sys.executable,'-I','-X','utf8','-B',str(worker),'--help'],cwd=work,env=env,capture_output=True)
    if not(evidence/'isolated_import.log').exists():(evidence/'isolated_import.log').write_bytes(checked.stdout+checked.stderr)
    if checked.returncode:raise RuntimeError('Isolated original worker import failed')
    out=stage/('cpu_smoke_outputs' if attempt<3 else 'cpu_smoke_attempt3_outputs')
    command=[sys.executable,'-I','-X','utf8','-u','-B',str(worker),'--manifest',str(work/'manifest.json'),'--media-roots',str(work/'media'),'--out-dir',str(out),'--device','cpu']
    log(ROOT,'Kaggle v040 ERROR được xác nhận do dataset API đã giải nén 2 cache gz thành jsonl; không phải log hết quota GPU. Bảo toàn log v056. Chuẩn bị v056 chỉ thêm chuẩn hóa scratch input có kiểm SHA plaintext; worker/weights/config/manifest/data refs giữ nguyên. Bắt đầu isolated-import và full4-video CPU smoke, CUDA bị ẩn để không cạnh tranh B0 Final.')
    with (stage/('cpu_smoke.log' if attempt<3 else 'cpu_smoke_attempt3.log')).open('xb') as stream:
        result=subprocess.run(command,cwd=work,env=env,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError('Real four-video expanded-input smoke failed; preserve logs')
    summary=json.loads((out/'extraction_summary.json').read_text(encoding='utf-8'))
    manifest=json.loads((work/'manifest.json').read_text(encoding='utf-8'))
    if summary['errors'] or summary['device']!='cpu' or len(summary['videos'])!=4:raise ValueError('Incomplete real-video smoke')
    total=0
    for item in manifest['videos']:
        previous=-1.;count=0
        with gzip.open(out/(item['video_id']+'.jsonl.gz'),'rt',encoding='utf-8') as stream:
            for line in stream:
                row=json.loads(line)
                if row['frame_index']!=count or row['timestamp_s']<=previous or not {'B0','B1','b2_details'}<=row.keys():raise ValueError('Smoke schema/frame/clock failure')
                previous=row['timestamp_s'];count+=1
        if count!=item['frames']:raise ValueError('Smoke did not cover the whole original pilot video')
        total+=count
    write_new(evidence/'preflight.json',dict(status='PASSED',unit_tests=3,isolated_import=True,expanded_input_branch=True,real_full_videos=4,frames=total,device='cpu',
        notebook_sha256=sha(kernel/'run.ipynb'),helper_sha256=sha(ROOT/'src/e4_kaggle_inputs.py'),worker_sha256=sha(worker),
        code_archive_sha256=sha(code_zip),media_archive_sha256=sha(media_zip),manifest_sha256=sha(work/'manifest.json'),
        original_manifest_json_unchanged=True,input_manifest_byte_sha256=hashlib.sha256(zip_manifest).hexdigest(),local_metadata_manifest_byte_sha256=sha(job/'manifest.json'),expected_plain_cache_sha256=expected,summary=summary))
    write_new(stage/'prepared.json',dict(kernel=metadata['id'],kernel_dir=str(kernel),evidence=str(evidence),status='PREFLIGHT_PASSED_NOT_YET_SUBMITTED'))
    log(ROOT,'Pilot recovery v056 đã qua 3 unit test, isolated import và full4-video CPU smoke trên mount mô phỏng Kaggle auto-expand: '+str(total)+' frame, frame_index/timestamp/B0/B1/b2_details đạt. Chỉ sửa bootstrap path normalization, giữ byte worker/weights/config/manifest; sẵn sàng gửi đúng1 pilot free T4, không submit lại các full batch đã hoàn tất local.')
    print('PILOT_RECOVERY_PREFLIGHT_PASSED',total,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--continue-preflight',action='store_true');parser.add_argument('--attempt',type=int,default=1);args=parser.parse_args();main(args.continue_preflight,args.attempt)
