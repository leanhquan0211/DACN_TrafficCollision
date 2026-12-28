"""Source-clean B0 matched-arm trainer; exports checkpoints/metrics, no raw media/repo."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import time

os.environ.setdefault('YOLO_VERBOSE','False')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.kaggle_recipe import DelayedEarlyStopping
from src.e4_artifacts import sha


def run(data_root,out,arm,device,smoke=False,manifest_path=None):
    import torch,ultralytics,yaml
    from ultralytics import YOLO
    torch.set_num_threads(2)
    manifest_path=manifest_path or data_root/'images_manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    records={x['id']:x for x in manifest['images']};split=manifest['arms'][arm]
    if out.exists() and any(out.iterdir()):raise FileExistsError('Refusing B0 run overwrite')
    out.mkdir(parents=True,exist_ok=True)
    runtime_base=Path(os.environ.get('LOCALAPPDATA','/tmp'))/'DACN_E4_b0_runtime'
    work=runtime_base/(arm+'_'+str(os.getpid()));work.mkdir(parents=True,exist_ok=False)
    lists={}
    for name in ['train','val']:
        ids=split[name]
        if smoke:
            pos=[i for i in ids if records[i]['label']=='positive'][:2]
            neg=[i for i in ids if records[i]['label']=='negative'][:2];ids=pos+neg
        if not ids:raise ValueError('Empty B0 split')
        entries=[]
        for identifier in ids:
            item=records[identifier];image=data_root/item['archive_image'];label=data_root/item['archive_label']
            if sha(image)!=item['image_sha256'] or sha(label)!=item['label_sha256']:raise ValueError('B0 input hash mismatch')
            entries.append(str(image.resolve()))
        path=work/(name+'.txt');path.write_text('\n'.join(entries)+'\n',encoding='utf-8');lists[name]=str(path)
    cfg=work/'dataset.yaml';cfg.write_text(yaml.safe_dump(dict(path=str(data_root),train=lists['train'],val=lists['val'],names={0:'accident'})),encoding='utf-8')
    recipe=json.loads((ROOT/'configs/b0_e4_recipe.json').read_text(encoding='utf-8'))
    weights=ROOT/'yolov8s.pt'
    if sha(weights)!=recipe['initial_weights_sha256']:raise ValueError('Wrong COCO initialization')
    model=YOLO(str(weights));seen=set();started=time.monotonic()
    def on_start(trainer):
        trainer.stopper=DelayedEarlyStopping(patience=10,start_epoch=21)
    def on_epoch(trainer):
        epoch=trainer.epoch+1
        if epoch in seen:return
        seen.add(epoch);row=dict(arm=arm,epoch=epoch,total_epochs=trainer.epochs)
        for k,v in trainer.metrics.items():
            try:row[k]=float(v)
            except (TypeError,ValueError):pass
        with (out/'epochs.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print('B0_EPOCH '+json.dumps(row),flush=True)
    model.add_callback('on_train_start',on_start);model.add_callback('on_fit_epoch_end',on_epoch)
    keys=['imgsz','batch','workers','amp','optimizer','seed','lr0','lrf','momentum','weight_decay','warmup_epochs','nbs','mosaic','close_mosaic','scale','mixup','cos_lr']
    args={k:recipe[k] for k in keys}
    model.train(data=str(cfg),epochs=1 if smoke else recipe['epochs'],patience=0,device=device,
        project=str(work),name='train',exist_ok=False,plots=False,verbose=False,save=True,**args)
    directory=work/'train';best=directory/'weights/best.pt'
    if not best.is_file():raise RuntimeError('No B0 checkpoint produced')
    for name in ['best.pt','last.pt']:shutil.copy2(directory/'weights'/name,out/name)
    shutil.copy2(directory/'results.csv',out/'results.csv')
    with (directory/'results.csv').open(encoding='utf-8') as f:history=list(csv.DictReader(f))
    report=dict(status='SMOKE_COMPLETE_NOT_QUALITY_EVALUATION' if smoke else 'TRAINING_COMPLETE',arm=arm,
        epochs_completed=len(history),early_stopping_start_epoch=21,patience=10,recipe=recipe,
        manifest_sha256=sha(manifest_path),initial_weights_sha256=sha(weights),negative_selection_teacher=manifest.get('mining_teacher'),
        best_checkpoint_sha256=sha(out/'best.pt'),elapsed_s=time.monotonic()-started,
        gpu=torch.cuda.get_device_name(int(device)) if device!='cpu' and torch.cuda.is_available() else 'cpu',
        torch=torch.__version__,ultralytics=ultralytics.__version__,train_images=len(split['train']),val_images=len(split['val']),
        metrics_last_epoch=history[-1] if history else {},test_consumed=False)
    (out/'training_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    # Runtime checkpoints/images/cache remain under /tmp, never export them.
    print('B0_DONE',arm,len(history),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--arm',choices=['control','hardneg'],required=True);p.add_argument('--device',default='0');p.add_argument('--smoke',action='store_true')
    p.add_argument('--manifest',type=Path)
    a=p.parse_args();run(a.data_root,a.out_dir,a.arm,a.device,a.smoke,a.manifest)
