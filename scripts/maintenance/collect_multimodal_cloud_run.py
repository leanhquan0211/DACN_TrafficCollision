"""Import completed cloud reports/checkpoints by byte transfer, without local inference."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def sha(path):
    with Path(path).open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--allow-partial',action='store_true');parser.add_argument('--kernel',default='laqun0211/dacn-e4-multimodal-full-v079/1');parser.add_argument('--continuation',action='store_true');args=parser.parse_args()
    root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root))
    from src.storage_paths import output_path,processed_release_path
    from src.e4_artifacts import write_new,log
    kernel=args.kernel
    permitted={'laqun0211/dacn-e4-multimodal-full-v079/1','laqun0211/dacn-e4-multimodal-continuation-v079/1','laqun0211/dacn-e4-verified-final-continuation-v088/1'}
    verified_mirror=kernel=='laqun0211/dacn-e4-verified-final-continuation-v088/1'
    if kernel not in permitted or args.continuation!=(kernel!='laqun0211/dacn-e4-multimodal-full-v079/1'):raise ValueError('Unexpected current experiment kernel/mode')
    executable=root/'.venv-kaggle/Scripts/python.exe'
    def kaggle(*arguments):
        result=subprocess.run([str(executable),'-X','utf8','-m','kaggle',*arguments],capture_output=True,encoding='utf-8',errors='replace',check=True)
        return result.stdout
    status=kaggle('kernels','status',kernel)
    complete='KernelWorkerStatus.COMPLETE' in status
    terminal=complete or any(value in status for value in ['KernelWorkerStatus.ERROR','KernelWorkerStatus.CANCEL_ACKNOWLEDGED'])
    if not terminal:raise RuntimeError('Cloud run still active; do not import incomplete results as final: '+status.strip())
    if not complete and not args.allow_partial:raise RuntimeError('Cloud run not complete. Use explicit --allow-partial only to preserve evidence.')
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/kaggle_full_pipeline_v079'
    download=stage/('verified_continuation_download_v088' if verified_mirror else 'continuation_download_version1' if args.continuation else 'main_download_version1');download.mkdir(exist_ok=True)
    pattern=r'(?:\.json|\.log|epochs\.jsonl|_seed\d+\.jsonl\.gz|validation_predictions\.jsonl\.gz|final_predictions\.jsonl\.gz|_scored\.jsonl\.gz)$'
    kaggle('kernels','output',kernel,'-p',str(download),'--file-pattern',pattern,'--page-size','200','-q')
    original_evidence=output_path(root,'system_evidence','v079_kaggle_full_pipeline')
    evidence=output_path(root,'system_evidence','v088_kaggle_verified_output_final_continuation' if verified_mirror else 'v083_kaggle_locked_final_continuation') if args.continuation else original_evidence
    if not (evidence/'artifact_identity.json').is_file():raise ValueError('Continuation artifact must be reserved before import')
    destination=evidence/('kaggle_outputs' if complete else 'kaggle_partial_outputs')
    if destination.exists():raise FileExistsError('Canonical evidence already imported; inspect before retry '+str(destination))
    shutil.copytree(download,destination)
    actual=destination/'results';full=actual/'full'
    capsule=json.loads((original_evidence/'main_capsule_v2.json').read_text(encoding='utf-8'))
    input_path=actual/('original_fitting_input_hashes.json' if args.continuation else 'input_hashes.json')
    inputs=json.loads(input_path.read_text(encoding='utf-8')) if input_path.exists() else None
    if complete and inputs is None:raise ValueError('Completed result has no original fitting-input provenance')
    if inputs is not None and inputs!=capsule['files']:raise ValueError('Executed input capsule differs from frozen v2 receipt')
    if args.continuation and complete:
        resumed=json.loads((original_evidence/'continuation_capsule_v4.json').read_text(encoding='utf-8'))
        if json.loads((actual/'resume_input_hashes.json').read_text(encoding='utf-8'))!=resumed['files']:raise ValueError('Executed continuation capsule differs from tested v4')
        resume_snapshot=evidence/'executed_continuation_bundle_v4';resume_snapshot.mkdir()
        for name,digest in resumed['files'].items():
            if Path(name).suffix not in ['.py','.json','.txt']:continue
            source=stage/'continuation_bundle_v4'/name
            if sha(source)!=digest:raise ValueError('Continuation source snapshot changed '+name)
            target=resume_snapshot/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    snapshot=evidence/'executed_bundle_v2';snapshot.mkdir()
    for name,digest in capsule['files'].items():
        if Path(name).suffix not in ['.py','.json','.txt']:continue
        source=stage/'main_bundle_v2'/name
        if sha(source)!=digest:raise ValueError('Preserved executed-source bytes changed '+name)
        target=snapshot/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    if not complete:
        write_new(evidence/'partial_collection.json',dict(status='PARTIAL_EVIDENCE_ONLY',remote_status=status.strip(),kernel=kernel,local_model_execution=False))
        log(root,'Đã nhập bằng chứng dở dang main v079, không gọi final/không chấm lại local. '+status.strip())
        print(status.strip());return
    report=json.loads((full/'final/final_report.json').read_text(encoding='utf-8'))
    lock=json.loads((full/'validation/locked_configuration.json').read_text(encoding='utf-8'))
    if report['status']!='FINAL_EVALUATION_COMPLETE' or lock['status']!='LOCKED_BEFORE_FINAL_MEDIA_READ':raise ValueError('Missing final/validation lock')
    if lock['test_feature_reads_for_selection']!=0:raise ValueError('Selection consumed final features')
    if lock['config_sha256']!=capsule['files']['training_config.json'] or lock['development_manifest_sha256']!=capsule['files']['development_manifest.json']:raise ValueError('Execution metadata drift')
    if report['lock_sha256']!=sha(full/'validation/locked_configuration.json'):raise ValueError('Final report not bound to exact lock bytes')
    if args.continuation:
        carried=report['continuation']
        if carried['threshold_reselection'] or carried['new_training'] or not carried['original_lock_bytes_retained'] or carried['original_lock_sha256']!=report['lock_sha256']:raise ValueError('Continuation changed the original fit/decision')
        proof=json.loads((full/'validation/continuation_parity.json').read_text(encoding='utf-8'))
        if proof['status']!='PIXEL_TENSOR_PROBABILITY_GATE_EVENT_PARITY_PASSED':raise ValueError('Missing continuation backend parity')
    if len(lock['checkpoints_sha256'])!=33:raise ValueError('Expected all 33 fitted heads')
    for name,digest in lock['checkpoints_sha256'].items():
        if sha(full/'training'/name)!=digest:raise ValueError('Downloaded checkpoint SHA mismatch '+name)
    # Copy original cloud outputs; never load a model or rescore on the laptop.
    destinations=[('training','shared_evaluation','v073_kaggle_multimodal_training'),('validation','shared_evaluation','v074_multimodal_validation_lock'),('final','shared_evaluation','v076_multimodal_final_evaluation')]
    for part,category,version in destinations:
        target=output_path(root,category,version)/'kaggle_outputs'
        if target.exists():raise FileExistsError(target)
        shutil.copytree(full/part,target)
    training_counts=[]
    for summary in sorted((full/'training').glob('gpu*/summary.json')):training_counts.append(json.loads(summary.read_text(encoding='utf-8')))
    for checkpoint in sorted((full/'training').glob('gpu*/*_seed*.jsonl.gz')):
        mode=checkpoint.name.split('_seed')[0];baseline='T0' if mode in ['yolo_frame','expert_frame','fusion_frame'] else 'B3'
        directory=output_path(root,'baseline','v073_kaggle_multimodal_heads',baseline=baseline)/'weights';directory.mkdir(exist_ok=True)
        target=directory/checkpoint.name
        if target.exists():raise FileExistsError(target)
        shutil.copyfile(checkpoint,target)
    feature_index=json.loads((full/'development/feature_index.json').read_text(encoding='utf-8'))
    if len(feature_index)!=861:raise ValueError('Development cache scope mismatch')
    release=processed_release_path(root,'v007_kaggle_multimodal_development')
    development_kernel='laqun0211/dacn-e4-multimodal-full-v079/1'
    source_capsule=(evidence/'executed_bundle_v2').relative_to(root).as_posix()
    attachable_mirror='laqun0211/dacn-e4-output-republish-v087/1' if verified_mirror else None
    write_new(release/'cloud_release.json',dict(status='COMPLETE_ON_KAGGLE_RAW_FEATURES_NOT_DOWNLOADED_TO_CANONICAL_RELEASE',kernel=development_kernel,attachable_byte_exact_mirror=attachable_mirror,feature_index=feature_index,executed_development_manifest_sha256=lock['development_manifest_sha256'],source_capsule=source_capsule,training_summaries=training_counts,local_decode_or_model_execution=False))
    write_new(output_path(root,'system_evidence','v071_kaggle_multimodal_development')/'cloud_feature_index.json',dict(kernel=development_kernel,attachable_byte_exact_mirror=attachable_mirror,files=feature_index,remote_path='results/full/development/features',local_feature_files_downloaded=False))
    final_reference=dict(status='EXTRACTED_AND_SCORED_ON_KAGGLE',kernel=kernel,source_manifest_sha256=capsule['files']['final_manifest.json'],local_feature_files_downloaded=False)
    if args.continuation:final_reference['feature_sources']=json.loads((full/'final_feature_sources.json').read_text(encoding='utf-8'))
    else:final_reference['remote_path']='results/full/final_features/features'
    write_new(output_path(root,'system_evidence','v075_kaggle_multimodal_final_features')/'cloud_feature_reference.json',final_reference)
    summary=dict(status='FINAL_IMPORTED_WITHOUT_LOCAL_RESCORE',kernel=kernel,original_fitting_kernel=development_kernel,continuation=args.continuation,target_met=report['target_met'],cohorts={name:{profile:value for profile,value in metrics.items() if profile in ['Primary','Secondary']} for name,metrics in report['cohorts'].items()},checkpoints_verified=33,development_caches_verified_by_cloud=861,raw_features_location='Private Kaggle outputs; hashes/pointers registered, no assertion local files exist.',new_training='Original v079 Kaggle GPU temporal heads; unchanged frozen historical local B0 expert. Continuation, when used, does no new fitting.',scope=report['scope'])
    write_new(output_path(root,'shared_evaluation','v076_multimodal_final_evaluation')/'collection_summary.json',summary)
    log(root,'Final main v079 đã COMPLETE và nhập raw report/checkpoint về canonical artifacts bằng filetransfer/SHA, không inference/chấm lại local. 33 checkpoint khớp validationlock; raw features vẫn ởKaggle, đã đăng ký pointers/hash, không giả cócachelocal. Target quan sát '+json.dumps(report['target_met'])+'. Primary Cstrict='+str(report['cohorts']['v033_cohort_c_strict']['Primary']['f1'])+', E4new='+str(report['cohorts']['e4_new_test_full']['Primary']['f1'])+'. Consumedreference, không pristine test; frozenB0expert lịch sửlocal giữprovenance.')
    print(json.dumps(summary,ensure_ascii=False))


if __name__=='__main__':main()
