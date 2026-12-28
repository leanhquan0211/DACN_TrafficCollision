"""Compare frozen diagnostic interventions; no training or parameter selection."""
from __future__ import annotations
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha,log
from scripts.maintenance.kaggle_e4_parity_probe import decode_array,WEIGHTS_SHA,MANIFEST_SHA

OUT=ROOT/'outputs/system_evidence/v058_e4_pixel_tensor_parity'
STAGE=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/pixel_tensor_parity_v058'


def read_rows(path):
    with gzip.open(path,'rt',encoding='utf-8') as handle:return [json.loads(line) for line in handle]


def compare(a,b):
    aa=decode_array(a['dense']);bb=decode_array(b['dense']);compatible=aa.shape==bb.shape
    if aa.ndim!=3 or bb.ndim!=3 or aa.shape[:2]!=(1,5) or bb.shape[:2]!=(1,5):
        raise ValueError('Expected one-class dense prediction axes [1,5,anchors]')
    delta=np.abs(aa-bb) if compatible else None
    return dict(video_id=a['video_id'],frame_index=a['frame_index'],a_source=a['source'],b_source=b['source'],
        a_device=a['device'],b_device=b['device'],pixel_equal=a['pixel_sha256']==b['pixel_sha256'],
        tensor_equal=a['tensor_sha256']==b['tensor_sha256'],tensor_shape_equal=a['tensor_shape']==b['tensor_shape'],
        a_max_confidence=a['max_confidence'],b_max_confidence=b['max_confidence'],
        absolute_max_confidence_delta=abs(a['max_confidence']-b['max_confidence']),
        dense_shape_equal=compatible,
        dense_confidence_max_absolute_delta=float(delta[:,4:,:].max()) if compatible else None,
        dense_coordinates_max_absolute_delta=float(delta[:,:4,:].max()) if compatible else None,
        a_boxes=a['boxes'],b_boxes=b['boxes'])


def restored(comparisons,tolerance=1e-5):
    """A restoration claim requires both controlled CPU and T4 observations."""
    return (len(comparisons)==2 and {x['b_device'] for x in comparisons}=={'cpu','0'}
        and all(x['absolute_max_confidence_delta']<=tolerance and
                x['dense_confidence_max_absolute_delta'] is not None and
                x['dense_confidence_max_absolute_delta']<=tolerance for x in comparisons))


def main(download):
    if (OUT/'cross_platform_analysis.json').exists():raise FileExistsError('Completed analysis is immutable')
    summary=json.loads((download/'probe_summary.json').read_text(encoding='utf-8'))
    preflight=json.loads((OUT/'preflight.json').read_text(encoding='utf-8'))
    assert summary['weights_sha256']==WEIGHTS_SHA and summary['manifest_sha256']==MANIFEST_SHA
    assert summary['worker_sha256']==preflight['worker_sha256']
    assert summary['output_sha256']==sha(download/'probe_records.jsonl.gz')
    assert summary['devices']==['cpu','0'] and summary['record_count']==40
    assert summary['gpu_devices'] and all('T4' in x for x in summary['gpu_devices'])
    assert sum(x['frames'] for x in summary['videos'])==1363 and not summary['training']
    local=read_rows(STAGE/'cpu_full_smoke/probe_records.jsonl.gz');remote=read_rows(download/'probe_records.jsonl.gz')
    assert all(not x['autograd_enabled'] and not x['model_training'] and not x['backend_fp16'] for x in local+remote)
    by_local={(x['video_id'],x['frame_index'],x['source']):x for x in local}
    by_remote={(x['video_id'],x['frame_index'],x['source'],x['device']):x for x in remote}
    assert len(by_local)==len(local)==20 and len(by_remote)==len(remote)==40
    assert set(by_remote)=={(*key,device) for key in by_local for device in ['cpu','0']}
    cross=[];same_platform=[];interventions=[];prior_gpu=[]
    old=ROOT/'outputs/system_evidence/v056_e4_kaggle_pilot_recovery/gpu_outputs/cache'
    old_by_video={}
    for row in remote:
        key=(row['video_id'],row['frame_index'],row['source'])
        cross.append(compare(by_local[key],row))
        if row['device']=='0':same_platform.append(compare(by_remote[(*key,'cpu')],row))
        if row['source']!='native_video':
            baseline=by_remote[(row['video_id'],row['frame_index'],'native_video',row['device'])]
            interventions.append(compare(baseline,row))
        if row['source']=='native_video' and row['device']=='0':
            if row['video_id'] not in old_by_video:old_by_video[row['video_id']]=read_rows(old/(row['video_id']+'.jsonl.gz'))
            previous=old_by_video[row['video_id']][row['frame_index']]['B0']['max_confidence']
            prior_gpu.append(dict(video_id=row['video_id'],frame_index=row['frame_index'],prior=previous,current=row['max_confidence'],absolute_delta=abs(previous-row['max_confidence'])))
    critical=[x for x in cross if x['video_id']=='-i9bRJWMtTo_00' and x['frame_index']==53]
    native=[x for x in critical if x['b_source']=='native_video']
    png=[x for x in critical if x['b_source']=='reference_png']
    fixed=[x for x in critical if x['b_source']=='reference_tensor']
    tolerance=1e-5
    pixel_difference=any(not x['pixel_equal'] for x in native)
    if pixel_difference and restored(png) and restored(fixed):finding='DECODED_PIXEL_DIFFERENCE_CAUSALLY_ISOLATED_ON_CRITICAL_FRAME'
    elif restored(fixed) and not restored(png):finding='PREPROCESSING_DIFFERENCE_ISOLATED_ON_CRITICAL_FRAME'
    elif not restored(fixed):finding='BACKEND_OR_MODEL_STATE_DIFFERENCE_REMAINS_ON_IDENTICAL_TENSOR'
    else:finding='NO_LARGE_DIFFERENCE_REPRODUCED_INSPECT_COMPONENT_RESULTS'
    result=dict(status='DIAGNOSTIC_COMPLETE',finding=finding,training=False,tolerance_confidence=tolerance,
        no_tolerance_change=True,critical_frame_comparisons=critical,cross_platform=cross,
        same_kaggle_environment_CPU_T4=same_platform,within_environment_pixel_tensor_interventions=interventions,
        prior_v056_T4_reproduction=prior_gpu,
        environment=dict(local=json.loads((STAGE/'cpu_full_smoke/probe_summary.json').read_text(encoding='utf-8')),remote=summary),
        interpretation_limits='Development engineering probe only,15 selected native frames plus4 lossless references and1 fixed FP32 tensor; no event F1 or tracking quality claim. A tensor hash mismatch alone may be harmless rounding. Causal restoration is assessed by dense confidence and post-NMS outputs. Other videos/frames require separate verification before a full extraction release.')
    for source,name in [(download,'gpu_outputs'),(STAGE/'cpu_full_smoke','cpu_reference')]:
        target=OUT/name;target.mkdir(exist_ok=False)
        for f in source.iterdir():
            if f.is_file() and f.name.endswith(('.json','.jsonl.gz','.log')):shutil.copyfile(f,target/f.name)
    write_new(OUT/'cross_platform_analysis.json',result)
    log(ROOT,'v058 diagnostic T4 COMPLETE4video/1363frame,40record inference CPU/T4. Kết luận có điều kiện: '+finding+'. Bằng chứng decoded pixel/tensor/dense/NMS tại cross_platform_analysis.json; không train, không nới tolerance hoặc sửa cache/Final lịch sử.')
    print(json.dumps(dict(finding=finding,critical=critical),ensure_ascii=False)[:6500],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--download',type=Path,required=True)
    main(parser.parse_args().download)
