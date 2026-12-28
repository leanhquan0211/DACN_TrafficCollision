"""Metadata-only assembly and quota-bounded free T4 execution for v110."""
from __future__ import annotations
import argparse
import ast
import base64
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha,log
from src.storage_paths import output_path,processed_release_path
OUT=output_path(ROOT,'shared_evaluation','v118_linear_spatial_mil')
PREF=output_path(ROOT,'system_evidence','v119_linear_spatial_preflight')
STAGE=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/linear_spatial_study_v118/revision1'
DATASET='laqun0211/dacn-e4-local-spatial-study-code-v110'


def prepare():
    if STAGE.exists():raise FileExistsError('Preserve prior capsule; use explicit revision on correction')
    frame=output_path(ROOT,'system_evidence','v111_spatial_frame_preparation');full=json.loads((frame/'verified_framepack_sources.json').read_text(encoding='utf-8'))
    if full['status']!='ALL860_LOSSLESS_FRAMEPACKS_READY':raise ValueError('All lossless source pixels required')
    pilot=output_path(ROOT,'system_evidence','v112_spatial_frame_preflight');receipt=json.loads((pilot/'submission_receipt.json').read_text());spec=dict(kernel=receipt['actual_ref'].removeprefix('/code/'),version=receipt['version'],summary_sha256=sha(pilot/'kaggle_outputs/results/framepack/summary.json'))
    base=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/spatial_framepack_v111/bundle';bundle=STAGE/'bundle';shutil.copytree(base,bundle)
    for name in ['scripts/maintenance/select_linear_spatial_profiles.py','src/linear_spatial_probe.py','tests/test_linear_spatial_probe.py','src/cloud_gpu_launch.py','tests/test_cloud_gpu_launch.py','src/local_spatial_training.py','src/spatial_scene_probe.py','src/research_state_codec.py','scripts/maintenance/train_linear_spatial_head.py','scripts/maintenance/infer_linear_spatial_scene.py','scripts/maintenance/kaggle_linear_spatial_study.py','scripts/maintenance/kaggle_masked_motion_final.py','src/cloud_locked_finalization.py','tests/test_local_spatial_training.py','tests/test_spatial_scene_probe.py']:shutil.copyfile(ROOT/name,bundle/name)
    config=dict(schema='linear_spatial_mil_v1',seeds=[42,123,2026],epochs=40,early_stopping_start=21,patience=10,lr=.001,weight_decay=.0001,gradient_clip=5,batch_size=16,resolution=960,spatial_policy='local',parameter_count=129,history_context_frames=18,require_confirm_elapsed=True,encoder_weight_sha256='f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36',torch='2.11.0+cu130',numpy='2.1.3',ultralytics='8.4.178',precision='Raw(A,D)F16cache roundtrip, allhead/encoderFP32/TF32off, sharedlinear1x1',inference_reserve_seconds=3300,thresholds=[.01,.03]+[round(i*.05,2) for i in range(1,20)]+[.97],data_release='v010_spatial_scene_supervision',source_release_hashes={name:sha(processed_release_path(ROOT,'v010_spatial_scene_supervision')/name) for name in ['development_manifest.json','background_observations.json','spatial_annotations.json']},scope='Singledeclaredlocal960method,3freshseeds. Regionloss only, wholeframeinference; no trainedspatial/resolutionqualityablationclaim.3correctedpoints remain scene-only. OriginalnativeGT/window/exposure/noartificialeventcap retained.',validation_policy='PmaxStrictF1, SminnormalFPhrwithR>=.4, allcoefficients134VAL lockbefore333references, nobestseed/cohort-specificprofile/testbestpromotion.')
    write_new(bundle/'local_spatial_config.json',config);write_new(bundle/'framepack_source_specs.json',dict(pilot_sources=[spec],full_sources=full['sources']))
    for p in bundle.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    expected={p.relative_to(bundle).as_posix():sha(p) for p in sorted(bundle.rglob('*')) if p.is_file()};write_new(OUT/'execution_code_capsule_revision1.json',dict(files=expected,config=config,source_specs=dict(pilot=spec,full=full['sources']),status='AST_HASH_CHECKED_NOT_NEW_GPU_TESTED',change='Correct launcher physical/logical GPU contract; inline verifiedZIP code transport bypasses failing Blob upload. Numericalrecipe/data/GT/protocol unchanged.',local_operations='Smallcode/metadata archive only. NoPNG/tensors/CNN locally.'))
    archive=STAGE/'code_bundle_deflate9.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as zipped:
        for name in expected:zipped.writestr(name,(bundle/name).read_bytes())
    write_new(OUT/'code_transport_revision1.json',dict(transport='Inlinebase64ZIP inprivateNotebooksource, verifiedarchive+perfileSHA beforeextract/tmp',archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),contains='Minimalcode/metadata/config only, no media/modeltensor/wholeproject',blob_upload_used=False))
    build('preflight',expected)
    log(ROOT,'v118 linear129 exactrunner code/data/config capsule đãAST/hash chuẩn bị,3freshseeds/max40/min21pat10,localP3-960+A/D129param. Dữliệu860losslessframepacks2214PNGs giữKaggle; dynamicmemory/steadyB16/dualT4benchmark v113 sẽkiểmtrướctrain. Quota/timeguard giữcheckpointfullstate và khôngscorepartialcohorts; khônglocal/paidfallback.')


def build(mode,expected,gate_ref=None,gate_sha=None):
    kernel=STAGE/('kernel_'+mode);kernel.mkdir();boot='''import os,sys,json,hashlib,shutil,subprocess,zipfile,io,base64
from pathlib import Path
work=Path('/tmp/linear_spatial_bundle_v118');work.mkdir()
raw_archive=base64.b64decode(''.join(inline_code_zip),validate=True)
assert hashlib.sha256(raw_archive).hexdigest()==inline_archive_sha
with zipfile.ZipFile(io.BytesIO(raw_archive)) as package:
 assert set(package.namelist())==set(expected)
 for name,digest in expected.items():
  raw=package.read(name);assert hashlib.sha256(raw).hexdigest()==digest,name
  target=work/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
source=Path('/kaggle/input/notebooks/laqun0211/dacn-e4-output-republish-v087')
if not source.is_dir():source=Path('/kaggle/input/dacn-e4-output-republish-v087')
assert json.loads((source/'transport_verification.json').read_text())['status']=='ORIGINAL_OUTPUT_BYTES_REPUBLISHED_AND_HASH_VERIFIED'
out=Path('/kaggle/working/results');out.mkdir();(out/'input_hashes.json').write_text(json.dumps(expected,indent=2))
env={**os.environ,'PYTHONPATH':str(work),'CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'1'}
with (out/'pip.log').open('x') as log:
 installed=subprocess.run([sys.executable,'-m','pip','install','--no-deps','-r',str(work/'requirements.txt')],cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT)
if installed.returncode:raise RuntimeError('Pinned dependencies unavailable, no local fallback')
command=[sys.executable,'-u',str(work/'scripts/maintenance/kaggle_linear_spatial_study.py'),'--input','/kaggle/input','--source',str(source/'results/full'),'--development',str(work/'development_manifest.json'),'--regions',str(work/'spatial_annotations.json'),'--background',str(work/'background_observations.json'),'--protected',str(work/'protected_sources.json'),'--config',str(work/'local_spatial_config.json'),'--sources',str(work/'framepack_source_specs.json'),'--final-manifest',str(work/'final_manifest.json'),'--legacy',str(work/'legacy_metrics.json'),'--out',str(out/'study'),'--budget-seconds',str(RUN_BUDGET_SECONDS)]
'''
    if mode=='preflight':boot+="command.append('--preflight-only')\n"
    else:
        boot+=f"gate=Path('/kaggle/input/notebooks/{gate_ref}')/'results/study/preflight_complete.json'\nif not gate.is_file():gate=Path('/kaggle/input/{gate_ref.split('/')[-1]}')/'results/study/preflight_complete.json'\nassert hashlib.sha256(gate.read_bytes()).hexdigest()=={gate_sha!r}\nassert json.loads(gate.read_text())['status']=='LINEAR_SPATIAL_FULL_EXECUTION_PREFLIGHT_PASS'\n"
    boot+='''with (out/'study.log').open('x') as log:
 process=subprocess.Popen(command,cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 for line in process.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 if process.wait():raise RuntimeError('Localspatial study blocked; preserve states and originalVALlock, never local/paid/tolerance/test-policy fallback')
'''
    # Budget is finalized immediately before submission from actual free quota.
    archive=STAGE/'code_bundle_deflate9.zip' if (STAGE/'code_bundle_deflate9.zip').exists() else STAGE/'code_bundle.zip';encoded=base64.b64encode(archive.read_bytes()).decode('ascii');chunks=[encoded[i:i+50000] for i in range(0,len(encoded),50000)]
    code='expected='+repr(expected)+'\ninline_code_zip='+repr(chunks)+'\ninline_archive_sha='+repr(sha(archive))+'\nRUN_BUDGET_SECONDS=900\n'+boot;tree=ast.parse(code);assert ast.literal_eval(tree.body[0].value)==expected
    write_new(kernel/'run.ipynb',dict(cells=[dict(cell_type='code',id='local-spatial-study-v110',execution_count=None,metadata={},outputs=[],source=code.splitlines(keepends=True))],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')),nbformat=4,nbformat_minor=5))
    specs=json.loads((STAGE/'bundle/framepack_source_specs.json').read_text());refs=['laqun0211/dacn-e4-output-republish-v087']+[s['kernel'] for s in specs['pilot_sources']]+([] if mode=='preflight' else [s['kernel'] for s in specs['full_sources']]+[gate_ref]);slug='dacn-e4-linear-spatial-preflight-v119' if mode=='preflight' else 'dacn-e4-linear-spatial-study-v118';write_new(kernel/'kernel-metadata.json',dict(id='laqun0211/'+slug,title=slug.replace('-',' '),dataset_sources=['laqun0211/dacn-e4-multimodal-full-code-v079','picekl/accident']+(['laqun0211/dacn-e4-ua-source-v075'] if mode=='full' else []),kernel_sources=refs))


def submit(mode):
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    out=PREF/'attempt1' if mode=='preflight' else OUT
    if (out/'submission_intent.json').exists():raise FileExistsError('Inspect remote before any retry')
    kaggle.api.authenticate();quota=json.loads(kaggle.api.quota_view().to_json());gpu=quota['gpuQuota'];duration=lambda v:float(re.match(r'[0-9]+(?:\.[0-9]+)?',str(v))[0]);remaining=duration(gpu['totalTimeAllowed'])-duration(gpu.get('timeUsed','0s'))-duration(gpu.get('timeReserved','0s'))
    timeout=900 if mode=='preflight' else int(min(7200,remaining-300))
    if gpu.get('isPayToScaleEnabled',False) or timeout<600 or mode=='full' and timeout<3600 or mode=='preflight' and remaining<1200:raise RuntimeError('Insufficient actualfreeGPUmargin; stopclean, never paid/local fallback')
    kernel=STAGE/('kernel_'+mode);meta=json.loads((kernel/'kernel-metadata.json').read_text());nb=json.loads((kernel/'run.ipynb').read_text());code=''.join(nb['cells'][0]['source']);code=code.replace('RUN_BUDGET_SECONDS=900\n','RUN_BUDGET_SECONDS='+str(timeout-60)+'\n');ast.parse(code);nb['cells'][0]['source']=code.splitlines(keepends=True);image=json.loads((ROOT/'outputs/system_evidence/v079_kaggle_full_pipeline/main_submission_intent.json').read_text())['docker_image']
    write_new(out/'executed_notebook.json',nb);r=ApiSaveKernelRequest();r.slug=meta['id'];r.new_title=meta['title'];r.text=json.dumps(nb,separators=(',',':'));r.language='python';r.kernel_type='notebook';r.is_private=True;r.enable_gpu=True;r.enable_tpu=False;r.enable_internet=True;r.machine_shape='NvidiaTeslaT4';r.docker_image=image;r.docker_image_pinning_type='original';r.dataset_data_sources=meta['dataset_sources'];r.kernel_data_sources=meta['kernel_sources'];r.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL;r.session_timeout_seconds=timeout
    write_new(out/'submission_intent.json',dict(kernel=r.slug,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),quota=quota,free_gpu_seconds_before=remaining,max_session_seconds=timeout,script_budget_seconds=timeout-60,notebook_sha256=sha(out/'executed_notebook.json'),docker_image=image,platform='Requested freeT4x2, actualruntime mustbechecked',new_local_heavy_compute=False,paid=False,scope='Preflightonly' if mode=='preflight' else 'CPUdataready→3freshGPUfits→fullVALlock→333referencefinal, budgetstopscheckpoint withoutpartialqualityclaim'))
    with kaggle.api.build_kaggle_client() as client:
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
        http=client._http_client;http._init_session();send_original=http._session.send
        def bounded_send(request,**kwargs):kwargs.setdefault('timeout',(15,90));return send_original(request,**kwargs)
        http._session.send=bounded_send;warm=ApiGetKernelSessionStatusRequest();warm.user_name='laqun0211';warm.kernel_slug='dacn-e4-spatial-scene-preflight-v109';warm.version_label=kaggle.api._kernel_version_label('1');client.kernels.kernels_api_client.get_kernel_session_status(warm);response=client.kernels.kernels_api_client.save_kernel(r)
    receipt=dict(requested=r.slug,actual_ref=response.ref,url=response.url,version=response.version_number,error=response.error,invalid_datasets=list(response.invalid_dataset_sources or []),invalid_kernels=list(response.invalid_kernel_sources or []));write_new(out/'submission_receipt.json',receipt);print(json.dumps(receipt),flush=True)
    if receipt['error'] or receipt['invalid_datasets'] or receipt['invalid_kernels']:raise RuntimeError('Rejected/uncertain, inspect receipt')
    log(ROOT,'Đãsubmit '+mode+' localspatial lênfreeKaggleT4: '+response.url+'. Actualfree trước='+str(remaining)+'s, maxsession='+str(timeout)+'s; script córeserve+fullstatecheckpoint. Chưa nhậnfit/Finalhoàn tất nếuchỉaccepted. Khôngtest-policy/tolerance/local/paidfallback.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit-preflight','submit-full']);a=p.parse_args()
    if a.action=='prepare':prepare()
    elif a.action=='submit-preflight':submit('preflight')
    else:
        import kaggle
        receipt=json.loads((PREF/'attempt1/submission_receipt.json').read_text());ref=receipt['actual_ref'].removeprefix('/code/');summary=PREF/'kaggle_outputs/results/study/preflight_complete.json'
        if json.loads(kaggle.api.kernels_status(ref+'/'+str(receipt['version'])).to_json()).get('status','QUEUED')!='COMPLETE' or json.loads(summary.read_text())['status']!='LINEAR_SPATIAL_FULL_EXECUTION_PREFLIGHT_PASS':raise ValueError('Exactrunner actualGPUpreflight PASS required')
        expected=json.loads((OUT/'execution_code_capsule_revision1.json').read_text())['files'];build('full',expected,ref,sha(summary));submit('full')
