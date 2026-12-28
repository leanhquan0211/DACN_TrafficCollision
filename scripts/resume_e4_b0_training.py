"""Resume an interrupted, unfinished E4 HN run without changing its locked recipe."""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_active_scope import B0_STAGE,B0_VERSIONS,CONTEXT_CACHE
from src.e4_artifacts import sha,write_new,reserve,log
from src.kaggle_recipe import DelayedEarlyStopping

RECIPE_KEYS=['epochs','batch','imgsz','amp','optimizer','seed','lr0','lrf','momentum','weight_decay','warmup_epochs','nbs','mosaic','close_mosaic','scale','mixup','cos_lr','workers']

def restored_stopper(checkpoint):
    state=checkpoint['stopper']
    return DelayedEarlyStopping(patience=10,start_epoch=21,best_fitness=state['best_fitness'],best_epoch=state['best_epoch'])

def live(info):
    import psutil
    try:return abs(psutil.Process(info['pid']).create_time()-info['created'])<1
    except psutil.NoSuchProcess:return False

def main(checkpoint,preflight_only=False):
    if not preflight_only:
        raise RuntimeError('KAGGLE_ONLY_TRAINING: this historical local resume entry point is disabled; prepare a new verified Kaggle resume bundle.')
    import torch,ultralytics,psutil,yaml
    from ultralytics import YOLO
    torch.set_num_threads(2)
    checkpoint=checkpoint.resolve()
    runtime=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_b0_runtime'
    if not checkpoint.is_relative_to(runtime.resolve()) or checkpoint.name!='last.pt':raise ValueError('Expected an unfinished runtime last.pt')
    marker=json.loads((B0_STAGE/('training_source_'+B0_VERSIONS['hardneg']+'.json')).read_text(encoding='utf-8'))
    source=Path(marker['directory']);out=source/'hardneg'
    if (out/'training_summary.json').exists():raise ValueError('Completed runs cannot be resumed')
    plan=json.loads((CONTEXT_CACHE/'context_plan.json').read_text(encoding='utf-8'))
    if any(not(CONTEXT_CACHE/'batches'/b['batch_id']/'verified_summary.json').exists() for b in plan['batches']):raise ValueError('Context GPU extraction is unfinished')
    recipe=json.loads((B0_STAGE/'code/configs/b0_e4_recipe.json').read_text(encoding='utf-8'))
    manifest_path=B0_STAGE/'dataset/clean_teacher_manifest.json'
    if sha(manifest_path)!=marker['selected_manifest_sha256']:raise ValueError('Selected sources changed')
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'));split=manifest['arms']['hardneg'];records={r['id']:r for r in manifest['images']}
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=False);args=ckpt['train_args']
    if any(args[k]!=recipe[k] for k in RECIPE_KEYS):raise ValueError('Checkpoint recipe changed')
    if ckpt.get('optimizer') is None or ckpt.get('ema') is None or ckpt.get('epoch',-1)<0:raise ValueError('Checkpoint cannot resume optimizer/EMA')
    directory=checkpoint.parent.parent
    with (directory/'results.csv').open(encoding='utf-8') as f:history=list(csv.DictReader(f))
    if len(history)!=ckpt['epoch']+1:raise ValueError('CSV/checkpoint epochs disagree')
    logged=[json.loads(x) for x in (out/'epochs.jsonl').read_text(encoding='utf-8').splitlines() if x]
    if [x['epoch'] for x in logged]!=list(range(1,len(history)+1)):raise ValueError('Existing epoch log disagrees')
    data=yaml.safe_load(Path(args['data']).read_text(encoding='utf-8'))
    for name in ['train','val']:
        expected=[]
        for identifier in split[name]:
            r=records[identifier];image=B0_STAGE/'dataset'/r['archive_image'];label=B0_STAGE/'dataset'/r['archive_label']
            if sha(image)!=r['image_sha256'] or sha(label)!=r['label_sha256']:raise ValueError('Data bytes changed')
            expected.append(str(image.resolve()))
        if Path(data[name]).read_text(encoding='utf-8').splitlines()!=expected:raise ValueError('Training list changed')
    stopper=restored_stopper(ckpt)
    state=dict(epoch=ckpt['epoch']+1,best_fitness=stopper.best_fitness,best_epoch=stopper.best_epoch,
        optimizer_present=True,EMA_present=True,recipe={k:args[k] for k in RECIPE_KEYS},manifest_sha256=sha(manifest_path),checkpoint_sha256=sha(checkpoint))
    print('RESUME_PREFLIGHT '+json.dumps(state),flush=True)
    if preflight_only:return
    lock=B0_STAGE/'training.lock'
    if lock.exists():
        old=json.loads(lock.read_text(encoding='utf-8'))
        if live(old):raise RuntimeError('Existing training process is alive')
    evidence=reserve(ROOT,'system_evidence','v055_e4_b0_interruption_resume',source='Unfinished v016 interrupted after epoch3; optimizer/EMA/stopping-state resume, no recipe/source changes')
    snapshot=B0_STAGE/'interruption_resume_v016_epoch3';snapshot.mkdir(exist_ok=False)
    files=[checkpoint,checkpoint.with_name('best.pt'),directory/'results.csv',out/'epochs.jsonl']
    saved=[]
    for f in files:
        target=snapshot/f.name;shutil.copy2(f,target)
        saved.append(dict(source=str(f),snapshot=str(target),sha256=sha(target)))
    if lock.exists():
        write_new(evidence/'stale_training_lock.json',json.loads(lock.read_text(encoding='utf-8')));lock.unlink()
    receipt=dict(status='CHECKPOINT_VALIDATED_FOR_RESUME',state=state,snapshots=saved,
        resume_policy='Same unfinished v016 run, original COCO ancestry; official Ultralytics checkpoint resume restores optimizer/EMA/scheduler position; custom delayed stopper restores saved best fitness/epoch.',
        reproducibility_limit='Ultralytics checkpoints do not save all Python/NumPy/torch/dataloader RNG states; continuation is not claimed bitwise identical to an uninterrupted run.',
        evidence_code_sha256=sha(Path(__file__)),installed_trainer_sha256=sha(Path(ultralytics.__file__).parent/'engine/trainer.py'))
    write_new(evidence/'resume_receipt.json',receipt)
    with lock.open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),created=psutil.Process().create_time(),platform='local_checkpoint_resume'),f)
    started=time.monotonic();seen={r['epoch'] for r in logged}
    def on_start(trainer):
        if trainer.start_epoch!=state['epoch'] or trainer.epochs!=recipe['epochs']:raise ValueError('Unexpected resume epoch/horizon')
        if any(getattr(trainer.args,k)!=recipe[k] for k in RECIPE_KEYS):raise ValueError('Resume silently adjusted recipe')
        trainer.stopper=restored_stopper(ckpt)
        write_new(evidence/'resume_started.json',dict(start_epoch=trainer.start_epoch+1,total_epochs=trainer.epochs,stopper=vars(trainer.stopper),optimizer_restored=True))
    def on_epoch(trainer):
        epoch=trainer.epoch+1
        if epoch in seen:return
        seen.add(epoch);row=dict(arm='hardneg',epoch=epoch,total_epochs=trainer.epochs)
        for k,v in trainer.metrics.items():
            try:row[k]=float(v)
            except (ValueError,TypeError):pass
        with (out/'epochs.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print('B0_EPOCH '+json.dumps(row),flush=True)
    try:
        log(ROOT,'Resume HN v016 từ checkpoint thực epoch '+str(state['epoch'])+' sau gián đoạn tiến trình; đã kiểm SHA dữ liệu/manifest, recipe, CSV, optimizer/EMA và best stopper. Snapshot checkpoint gốc nằm LOCALAPPDATA, bằng chứng v055. Giữ batch2/960/FP32/SGD, dừng sau epoch>20/patience10. Resume RNG không bảo đảm bitwise tương đương chạy liền.')
        model=YOLO(str(checkpoint));model.add_callback('on_train_start',on_start);model.add_callback('on_fit_epoch_end',on_epoch)
        model.train(resume=True,device='0')
        for name in ['best.pt','last.pt']:shutil.copy2(directory/'weights'/name,out/name)
        shutil.copy2(directory/'results.csv',out/'results.csv')
        with (directory/'results.csv').open(encoding='utf-8') as f:final_history=list(csv.DictReader(f))
        report=dict(status='TRAINING_COMPLETE',arm='hardneg',epochs_completed=len(final_history),early_stopping_start_epoch=21,patience=10,recipe=recipe,
            manifest_sha256=sha(manifest_path),initial_weights_sha256=recipe['initial_weights_sha256'],negative_selection_teacher=manifest.get('mining_teacher'),
            best_checkpoint_sha256=sha(out/'best.pt'),elapsed_s=time.monotonic()-started+float(history[-1]['time']),
            gpu=torch.cuda.get_device_name(0),torch=torch.__version__,ultralytics=ultralytics.__version__,train_images=len(split['train']),val_images=len(split['val']),
            metrics_last_epoch=final_history[-1],test_consumed=False,checkpoint_resume=dict(evidence=str(evidence.relative_to(ROOT)).replace('\\','/'),after_epoch=state['epoch'],RNG_bitwise_reproducibility=False))
        write_new(out/'training_summary.json',report)
        from scripts.run_e4_b0_training import finalize,outputs
        finalize(source,outputs(),'LOCAL_RTX_3050_TI_FALLBACK_CHECKPOINT_RESUME')
        write_new(evidence/'resume_completion.json',dict(status='TRAINING_COMPLETE',epochs=len(final_history),best_checkpoint_sha256=sha(out/'best.pt')))
    finally:
        if lock.exists() and json.loads(lock.read_text(encoding='utf-8'))['pid']==os.getpid():lock.unlink()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args();main(a.checkpoint,a.preflight_only)
