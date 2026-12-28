"""Submit a free Kaggle continuation only after an interrupted, fully fitted v079."""
from __future__ import annotations
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys


def main():
    import kaggle
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest
    from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
    from src.storage_paths import output_path
    from src.e4_artifacts import reserve,write_new,log,sha
    api=kaggle.api;api.authenticate();original='laqun0211/dacn-e4-multimodal-full-v079/1'
    status=json.loads(api.kernels_status(original).to_json())
    if status['status'] not in ['ERROR','CANCEL_ACKNOWLEDGED']:raise RuntimeError('Original run must be interrupted; never add a duplicate running/completed evaluation: '+status['status'])
    evidence=output_path(root,'system_evidence','v079_kaggle_full_pipeline');partial=evidence/'kaggle_partial_outputs/results/full'
    if (partial/'final/final_report.json').exists():raise RuntimeError('A final report already exists. Inspect logical completion rather than rerun.')
    lock_path=partial/'validation/locked_configuration.json'
    if not lock_path.exists():raise RuntimeError('No complete locked33-head fit; this final-only continuation cannot resume training')
    lock=json.loads(lock_path.read_text(encoding='utf-8'))
    if lock['status']!='LOCKED_BEFORE_FINAL_MEDIA_READ' or lock['test_feature_reads_for_selection']!=0 or len(lock['checkpoints_sha256'])!=33:raise ValueError('Original validation lock is incomplete')
    for name,digest in lock['checkpoints_sha256'].items():
        if sha(partial/'training'/name)!=digest:raise ValueError('Original downloaded checkpoint bytes differ '+name)
    validation=output_path(root,'system_evidence','v082_kaggle_continuation_bundle_validation')/'kaggle_outputs/results/summary.json'
    validated=json.loads(validation.read_text(encoding='utf-8'))
    if validated['status']!='KAGGLE_CONTINUATION_BUNDLE_VALIDATION_PASSED' or validated['synthetic_unit_returncode'] or validated['isolated_import_and_function_contract_returncode']:raise RuntimeError('Continuation code has not passed cloud validation')
    quota=json.loads(api.quota_view().to_json());gpu=quota['gpuQuota'];duration=lambda v:float(re.match(r'[0-9]+(?:\.[0-9]+)?',str(v))[0])
    remaining=duration(gpu['totalTimeAllowed'])-duration(gpu.get('timeUsed','0s'))-duration(gpu.get('timeReserved','0s'))
    if gpu.get('isPayToScaleEnabled',False) or remaining<900:raise RuntimeError('Free-only guard: insufficient free GPU time, no paid/local fallback')
    timeout=min(5400,int(remaining)-300)
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/kaggle_full_pipeline_v079';kernel=stage/'continuation_kernel_v4';meta=json.loads((kernel/'kernel-metadata.json').read_text(encoding='utf-8'))
    if meta['id']!='laqun0211/dacn-e4-multimodal-continuation-v079' or not meta['is_private'] or meta['kernel_sources']!=['laqun0211/dacn-e4-multimodal-full-v079']:raise ValueError('Unexpected continuation target/sources')
    capsule=json.loads((evidence/'continuation_capsule_v4.json').read_text(encoding='utf-8'))
    notebook=(kernel/meta['code_file']).read_bytes()
    if hashlib.sha256(notebook).hexdigest()!=capsule['notebook_sha256']:raise ValueError('Tested continuation notebook changed')
    # Reserve before writes; a prior attempt refuses a duplicate or unknown retry.
    out=reserve(root,'system_evidence','v083_kaggle_locked_final_continuation',source='Same33 v073 heads/original v079 validation lock; final-only free Kaggle resource continuation, no refit')
    write_new(out/'submission_intent.json',dict(kernel=meta['id'],at=datetime.datetime.now(datetime.timezone.utc).isoformat(),original_status=status,original_lock_sha256=sha(lock_path),frozen_checkpoints=33,new_training=False,threshold_reselection=False,quota_snapshot=quota,free_gpu_seconds_before=remaining,session_timeout_seconds=timeout,private=True,machine_shape='NvidiaTeslaT4',paid_scaling=False,notebook_sha256=hashlib.sha256(notebook).hexdigest()))
    request=ApiSaveKernelRequest();request.slug=meta['id'];request.new_title=meta['title'];request.text=json.dumps(json.loads(notebook));request.language='python';request.kernel_type='notebook';request.is_private=True
    request.enable_gpu=True;request.enable_tpu=False;request.enable_internet=True;request.machine_shape='NvidiaTeslaT4';request.dataset_data_sources=meta['dataset_sources'];request.kernel_data_sources=meta['kernel_sources']
    request.docker_image='gcr.io/kaggle-gpu-images/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435';request.docker_image_pinning_type='original';request.kernel_execution_type=KernelExecutionType.SAVE_AND_RUN_ALL;request.session_timeout_seconds=timeout
    with api.build_kaggle_client() as client:response=client.kernels.kernels_api_client.save_kernel(request)
    if response is None:raise RuntimeError('Unknown continuation submit outcome; inspect remote before any retry')
    receipt=dict(requested_kernel=meta['id'],actual_ref=response.ref,url=response.url,version=response.version_number,error=response.error,invalid_dataset_sources=response.invalid_dataset_sources,invalid_kernel_sources=response.invalid_kernel_sources)
    write_new(out/'submission_receipt.json',receipt)
    log(root,'SubmitKagglefinal-onlycontinuationv083: originalv079đãinterrupted,33checkpointSHA+validationlockđãkiểm, khôngrefit/reselect. '+json.dumps(receipt)+', free_seconds_before='+str(remaining)+', timeout='+str(timeout)+'. FreshGPUworkerphảiđạt21unit/import/4realvideo exactpixel-f16+validationprob/gate/eventparity trướcđọctestcache/fillmissing. KhôngcomputeLaptop/paidfallback.')
    print(json.dumps(receipt))
    if response.error or response.invalid_dataset_sources or response.invalid_kernel_sources:raise RuntimeError('Inspect continuation state before retry; do not duplicate')


if __name__=='__main__':main()
