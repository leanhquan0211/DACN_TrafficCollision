"""Restore v033 effective detector context; reuse locked appearance vectors, no fitting."""
from pathlib import Path
import argparse,gzip,json,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import sha,write_new
from src.e4_observability import ObservableMotionFeatures
import scripts.kaggle_extract_b2_batch as extractor

CONTEXT_NAMES=frozenset({'bicycle','car','motorcycle','motorbike','bus','truck'})
def effective_class_ids(names):return sorted(int(k) for k,v in names.items() if str(v).lower() in CONTEXT_NAMES)

def run(manifest_path,out,device):
    import torch,ultralytics
    from ultralytics import YOLO
    torch.set_num_threads(2)
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if out.exists() and any(out.iterdir()):raise FileExistsError('Context output already exists')
    out.mkdir(parents=True,exist_ok=True)
    weights=ROOT/'yolov8n.pt';cfg_path=ROOT/'configs/b2_motion_v2.json'
    if sha(weights)!=extractor.FROZEN_YOLOV8N_SHA256:raise ValueError('Frozen B2 checkpoint changed')
    model=YOLO(str(weights));classes=effective_class_ids(model.names);del model
    if classes!=[1,2,3,5,7]:raise ValueError('Historical context classes differ')
    extractor.VEHICLE_CLASS_NAMES=set(CONTEXT_NAMES)
    cfg=json.loads(cfg_path.read_text(encoding='utf-8'));cfg['rejection_detail_limit']=128
    summary=dict(batch_id=manifest['batch_id'],manifest_sha256=sha(manifest_path),effective_context_coco_ids=classes,
        weights_sha256=sha(weights),motion_config_sha256=sha(cfg_path),torch=torch.__version__,ultralytics=ultralytics.__version__,
        platform='LOCAL_GPU' if device!='cpu' else 'LOCAL_CPU',gpu=torch.cuda.get_device_name(0) if device!='cpu' else 'cpu',videos=[],errors=[])
    started=time.perf_counter()
    for item in manifest['videos']:
        vid=item['video_id'];media=Path(item['media_path']);reference=Path(item['reference_cache']);begin=time.perf_counter()
        if sha(media)!=item['media_sha256'] or sha(reference)!=item['reference_cache_sha256']:raise ValueError('Locked input changed')
        with gzip.open(reference,'rt',encoding='utf-8') as f:old=[json.loads(line) for line in f]
        if not all('B0' in row and 'B1' in row for row in old):raise ValueError('Appearance vectors unavailable')
        rows,_=extractor.process_single_video(item,media,cfg,weights=str(weights),device=device,mode='negative',motion_factory=ObservableMotionFeatures)
        if len(rows)!=len(old):raise ValueError('Context frame count differs from locked appearance cache')
        for n,(row,prior) in enumerate(zip(rows,old)):
            if row['frame_index']!=n or prior['frame_index']!=n:raise ValueError('Frame index mismatch')
            row.update(timestamp_s=prior['timestamp_s'],B0=prior['B0'],B1=prior['B1'])
        if any(b['timestamp_s']<=a['timestamp_s'] for a,b in zip(rows,rows[1:])):raise ValueError('Noncausal timestamps')
        path=out/(vid+'.jsonl.gz')
        with gzip.open(path,'xt',encoding='utf-8') as f:
            for row in rows:f.write(json.dumps(row,separators=(',',':'))+'\n')
        record=dict(video_id=vid,frames=len(rows),cache_sha256=sha(path),appearance_source_sha256=sha(reference),elapsed_s=time.perf_counter()-begin)
        summary['videos'].append(record);print('CONTEXT '+vid+' frames='+str(len(rows)),flush=True)
    summary['elapsed_s']=time.perf_counter()-started;write_new(out/'extraction_summary.json',summary);return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--device',default='0');a=p.parse_args();run(a.manifest,a.out_dir,a.device)
