"""Submit one private all-Kaggle run, with free-quota and duplicate guards."""
from __future__ import annotations
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def main():
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root))
    from src.storage_paths import output_path
    out=output_path(root,'system_evidence','v079_kaggle_full_pipeline')
    kernel=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/kaggle_full_pipeline_v079/main_kernel'
    meta=json.loads((kernel/'kernel-metadata.json').read_text(encoding='utf-8'))
    intent=out/'main_submission_intent.json'
    if intent.exists():raise RuntimeError('Submission already attempted. Inspect remote status/receipt before any further action.')
    if meta['id']!='laqun0211/dacn-e4-multimodal-full-v079' or not meta['is_private']:raise ValueError('Wrong private run')
    api=kaggle.api;api.authenticate();quota=json.loads(api.quota_view().to_json())
    duration=lambda x:float(re.match(r'[0-9]+(?:\.[0-9]+)?',str(x))[0])
    gpu=quota['gpuQuota'];remaining=duration(gpu['totalTimeAllowed'])-duration(gpu.get('timeUsed','0s'))-duration(gpu.get('timeReserved','0s'))
    timeout=14400
    if gpu.get('isPayToScaleEnabled',False) or remaining<timeout+600:raise RuntimeError('Insufficient free GPU quota; no paid fallback')
    # One prior pilot must have ended; never add a third pending GPU session.
    status=subprocess.run([sys.executable,'-X','utf8','-m','kaggle','kernels','status','laqun0211/dacn-e4-multimodal-pilot-v070'],capture_output=True,text=True,check=True)
    if 'COMPLETE' not in status.stdout:raise RuntimeError('First GPU pilot not complete; refuse a third accelerator session')
    for dataset in meta['dataset_sources']:
        # GetDatasetStatus is owner-scoped; public-source availability uses file listing.
        arguments=['datasets','status',dataset] if dataset.startswith('laqun0211/') else ['datasets','files',dataset,'--page-size','1']
        result=subprocess.run([sys.executable,'-X','utf8','-m','kaggle',*arguments],capture_output=True,text=True,check=True)
        if dataset.startswith('laqun0211/') and result.stdout.strip().lower()!='ready':raise RuntimeError('Dataset not ready '+dataset+': '+result.stdout[:200])
    notebook=(kernel/meta['code_file']).read_text(encoding='utf-8')
    record=dict(kernel=meta['id'],attempted_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),session_timeout_seconds=timeout,
        quota_snapshot=quota,free_gpu_seconds_before=remaining,machine_shape='NvidiaTeslaT4',execution_type='SAVE_AND_RUN_ALL',is_private=True,
        docker_image='gcr.io/kaggle-gpu-images/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435',
        notebook_sha256=hashlib.sha256(notebook.encode()).hexdigest(),dataset_sources=meta['dataset_sources'],source_pilot_status=status.stdout.strip(),paid_scaling=False)
    with intent.open('x',encoding='utf-8') as handle:json.dump(record,handle,indent=2)
    request=ApiSaveKernelRequest();request.slug=meta['id'];request.new_title=meta['title'];request.text=json.dumps(json.loads(notebook))
    request.language='python';request.kernel_type='notebook';request.is_private=True;request.enable_gpu=True;request.enable_tpu=False;request.enable_internet=True
    request.machine_shape='NvidiaTeslaT4';request.dataset_data_sources=meta['dataset_sources'];request.docker_image=record['docker_image'];request.docker_image_pinning_type='original'
    request.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL;request.session_timeout_seconds=timeout
    with api.build_kaggle_client() as client:response=client.kernels.kernels_api_client.save_kernel(request)
    if response is None:raise RuntimeError('Unknown submit outcome. Inspect remote state; do not repeat.')
    invalid=getattr(response,'invalid_dataset_sources',None) or getattr(response,'invalidDatasetSources',None)
    receipt=dict(kernel=meta['id'],actual_ref=response.ref,url=response.url,version=getattr(response,'version_number',None),error=str(getattr(response,'error',None)),invalid_dataset_sources=invalid,
        status='ACCEPTED_NOT_COMPLETED' if not response.error and not invalid else 'INSPECT_REMOTE_DO_NOT_REPEAT')
    with (out/'main_submission_receipt.json').open('x',encoding='utf-8') as handle:json.dump(receipt,handle,indent=2)
    print(json.dumps(receipt))
    if response.error or invalid:raise RuntimeError('Inspect accepted/rejected remote state before correction')


if __name__=='__main__':main()
