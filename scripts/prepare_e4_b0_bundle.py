"""Package matched B0 data once and smoke the isolated training bundle on real frames."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import reserve,write_new,sha,log


def main():
    release=ROOT/'data/processed/v002_e4_b0_matched_images';summary=json.loads((release/'release.json').read_text(encoding='utf-8'))
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/b0_training';stage.mkdir(parents=True,exist_ok=True)
    out=reserve(ROOT,'system_evidence','v043_e4_b0_preparation',source='Matched clean control/hard-negative arms; resource/code smoke before free T4 training')
    code=stage/'code';code.mkdir();shutil.copytree(ROOT/'src',code/'src',ignore=shutil.ignore_patterns('__pycache__'))
    (code/'scripts').mkdir();(code/'configs').mkdir();shutil.copy2(ROOT/'scripts/kaggle_e4_b0_worker.py',code/'scripts/kaggle_e4_b0_worker.py')
    shutil.copy2(ROOT/'yolov8s.pt',code/'yolov8s.pt')
    shutil.copy2(ROOT/'outputs/research_planning/v036_parity_and_e4_preparation/e4a_requirements.txt',code/'e4a_requirements.txt')
    recipe=json.loads((ROOT/'configs/b0_s960_v1.json').read_text(encoding='utf-8'));recipe.update(epochs=100,early_stopping_start_epoch=21,patience=10)
    write_new(code/'configs/b0_e4_recipe.json',recipe)
    data=json.loads((release/'images_manifest.json').read_text(encoding='utf-8'));portable=dict(arms=data['arms'],images=[],selections=data['selections'])
    upload=stage/'upload';upload.mkdir()
    with zipfile.ZipFile(upload/'b0_inputs.zip','x',zipfile.ZIP_DEFLATED) as archive:
        for item in data['images']:
            image=ROOT/item['image_path'];label=ROOT/item['label_path'];ip='images/all/'+item['id']+image.suffix;lp='labels/all/'+item['id']+'.txt'
            if sha(image)!=item['image_sha256'] or sha(label)!=item['label_sha256']:raise ValueError('B0 image changed after release')
            archive.write(image,'dataset/'+ip);archive.write(label,'dataset/'+lp)
            portable['images'].append({**item,'archive_image':ip,'archive_label':lp})
        archive.writestr('dataset/images_manifest.json',json.dumps(portable,ensure_ascii=False,indent=2)+'\n')
        for p in code.rglob('*'):
            if p.is_file():archive.write(p,'code/'+p.relative_to(code).as_posix())
    # Isolated portable import must not see the project script tree.
    imported=subprocess.run([sys.executable,'-X','utf8','-B',str(code/'scripts/kaggle_e4_b0_worker.py'),'--help'],cwd=stage,capture_output=True)
    (out/'isolated_import.log').write_bytes(imported.stdout+imported.stderr)
    if imported.returncode:raise RuntimeError('B0 bundle dependency closure failed')
    # Materialize only smoke images, never clone the complete base dataset locally.
    smoke=stage/'smoke_data';smoke.mkdir();selected=set()
    for split in ['train','val']:
        for label in ['positive','negative']:
            selected.update([i for i in portable['arms']['control'][split] if next(x for x in portable['images'] if x['id']==i)['label']==label][:2])
    (smoke/'images_manifest.json').write_text(json.dumps(portable,ensure_ascii=False),encoding='utf-8')
    for item in portable['images']:
        if item['id'] not in selected:continue
        for old,new in [('image_path','archive_image'),('label_path','archive_label')]:
            dest=smoke/item[new];dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/item[old],dest)
    env={**os.environ,'YOLO_VERBOSE':'False','YOLO_CONFIG_DIR':str(stage/'yolo_settings')}
    proc=subprocess.run([sys.executable,'-X','utf8','-u','-B',str(code/'scripts/kaggle_e4_b0_worker.py'),
        '--data-root',str(smoke),'--out-dir',str(stage/'smoke_outputs'),'--arm','control','--device','cpu','--smoke'],cwd=stage,env=env,capture_output=True)
    (out/'training_smoke.log').write_bytes(proc.stdout+proc.stderr)
    if proc.returncode:raise RuntimeError(proc.stderr.decode('utf-8',errors='replace')[-2200:])
    smoke_summary=json.loads((stage/'smoke_outputs/training_summary.json').read_text(encoding='utf-8'))
    write_new(out/'preflight.json',dict(status='PASSED',smoke=smoke_summary,payload_sha256=sha(upload/'b0_inputs.zip'),
        payload_bytes=(upload/'b0_inputs.zip').stat().st_size,data_release_sha256=sha(release/'images_manifest.json'),
        note='One-epoch CPU resource/code smoke on actual source frames only; no quality claim and no reuse of smoke weights.'))
    log(ROOT,'B0 matched bundle qua import cô lập và train smoke 1 epoch trên ảnh thật (CPU), không dùng test, không dùng checkpoint smoke để khởi tạo run chính. Bundle hash/preflight tại v043_e4_b0_preparation.')
    print('B0_BUNDLE_PREFLIGHT_PASSED',flush=True)


if __name__=='__main__':main()
