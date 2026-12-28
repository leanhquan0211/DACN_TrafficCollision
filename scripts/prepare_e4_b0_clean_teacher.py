"""Revise B0 preparation before main training: deterministic full pool, clean-control mining."""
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
from src.e4_active_scope import B0_RELEASE,B0_PREFLIGHT,B0_STAGE,PLAN


def main():
    old=ROOT/'data/processed/v002_e4_b0_matched_images'
    original=json.loads((old/'images_manifest.json').read_text(encoding='utf-8'))
    original['images']=[x for x in original['images'] if x['dataset']!='UA-DETRAC']
    eligible={x['id'] for x in original['images']}
    original['arms']['control']={split:[i for i in ids if i in eligible] for split,ids in original['arms']['control'].items()}
    out=reserve(ROOT,'data_release',B0_RELEASE.name,source='Camera-safe B0: exclude all UA development; source-clean COCO control -> mine TAD normal pool -> matched fresh COCO hardnegative arm')
    audit=reserve(ROOT,'system_evidence',B0_PREFLIGHT.name,source='Camera-safe data/import/real-image control/mining/hardneg smoke; no test')
    stage=B0_STAGE;stage.mkdir(parents=True)
    ids=set(original['arms']['control']['train']+original['arms']['control']['val'])
    records={x['id']:{k:v for k,v in x.items() if k!='frozen_b0_mining_confidence'} for x in original['images'] if x['id'] in ids}
    pools=[]
    plan=json.loads((PLAN/'training.json').read_text(encoding='utf-8'))['videos']
    for source in [x for x in plan if x['dataset'] in ['TAD','UA-DETRAC']]:
        vid=source['video_id'];folder=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/b0_matched_data'/vid
        candidates=json.loads((folder/'candidates.json').read_text(encoding='utf-8'));pool_ids=[]
        for x in candidates:
            identifier=f'{vid}_f{x["frame"]:06d}';pool_ids.append(identifier)
            if identifier in records:continue
            src=Path(x['path']);image=out/'images/mining_pool'/(identifier+'.jpg');image.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,image)
            label=out/'labels/mining_pool'/(identifier+'.txt');label.parent.mkdir(parents=True,exist_ok=True);label.write_text('',encoding='utf-8')
            records[identifier]=dict(id=identifier,image_path=image.relative_to(ROOT).as_posix(),label_path=label.relative_to(ROOT).as_posix(),
                image_sha256=sha(image),label_sha256=sha(label),video_id=vid,dataset=source['dataset'],split='train',label='negative',
                source_key=source['source_key'],frame=x['frame'],provenance='sampled_public_normal_pool_no_frozen_score_dependency')
        uniform=next(x['ids'] for x in original['selections'] if x['video_id']==vid and x['arm']=='control')
        pools.append(dict(video_id=vid,source_key=source['source_key'],candidate_ids=pool_ids,select_count=len(uniform),
            minimum_frame_gap=max(12,source['frames']//max(1,len(uniform)*2)),control_uniform_ids=uniform))
    arms=dict(control=original['arms']['control'],hardneg=original['arms']['control'])
    manifest=dict(images=list(records.values()),arms=arms,mining_pools=pools,
        hardneg_status='DEFERRED_UNTIL_SOURCE_CLEAN_CONTROL_CHECKPOINT',
        source_policy='Both control fitting and mining pool exclude all test/protected source keys; no exposed frozen-B0 score enters sampling or selection.')
    write_new(out/'images_manifest.json',manifest)
    write_new(out/'release.json',dict(status='CONTROL_READY_HARDNEG_SELECTION_DEFERRED',control_images=len(arms['control']['train']),val_images=len(arms['control']['val']),
        mining_pool_images=sum(len(x['candidate_ids']) for x in pools),normal_sources=len(pools),
        changed_from_v002='Earlier frozen-B0/camera-shared subsets are preparation only. All UA development removed. Both arms share eligible base/counts/validation/recipe; TAD pool is re-ranked by the trained clean control.'))
    code=stage/'code';code.mkdir();shutil.copytree(ROOT/'src',code/'src',ignore=shutil.ignore_patterns('__pycache__'))
    (code/'scripts').mkdir();(code/'configs').mkdir()
    shutil.copy2(ROOT/'scripts/kaggle_e4_b0_worker.py',code/'scripts/kaggle_e4_b0_worker.py')
    shutil.copy2(ROOT/'yolov8s.pt',code/'yolov8s.pt')
    shutil.copy2(ROOT/'outputs/research_planning/v036_parity_and_e4_preparation/e4a_requirements.txt',code/'e4a_requirements.txt')
    recipe=json.loads((ROOT/'configs/b0_s960_v1.json').read_text(encoding='utf-8'));recipe.update(epochs=100,early_stopping_start_epoch=21,patience=10)
    write_new(code/'configs/b0_e4_recipe.json',recipe)
    portable={**manifest,'images':[]}
    upload=stage/'upload';upload.mkdir()
    with zipfile.ZipFile(upload/'b0_inputs.zip','x',zipfile.ZIP_DEFLATED) as z:
        for item in records.values():
            image=ROOT/item['image_path'];label=ROOT/item['label_path'];ip='images/all/'+item['id']+image.suffix;lp='labels/all/'+item['id']+'.txt'
            z.write(image,'dataset/'+ip);z.write(label,'dataset/'+lp);portable['images'].append({**item,'archive_image':ip,'archive_label':lp})
        z.writestr('dataset/images_manifest.json',json.dumps(portable,ensure_ascii=False,indent=2)+'\n')
        for p in code.rglob('*'):
            if p.is_file():z.write(p,'code/'+p.relative_to(code).as_posix())
    # Run dependency closure and a real-image control -> mining -> hardneg smoke in isolation.
    check=subprocess.run([sys.executable,'-X','utf8','-B',str(code/'scripts/kaggle_e4_b0_worker.py'),'--help'],cwd=stage,capture_output=True)
    (audit/'isolated_import.log').write_bytes(check.stdout+check.stderr)
    if check.returncode:raise RuntimeError('Clean-teacher bundle import failed')
    smoke=stage/'smoke_data';smoke.mkdir();(smoke/'images_manifest.json').write_text(json.dumps(portable),encoding='utf-8')
    wanted=set()
    for split in ['train','val']:
        for label in ['positive','negative']:
            wanted.update([i for i in arms['control'][split] if records[i]['label']==label][:2])
    for pool in pools[:2]:wanted.update(pool['candidate_ids'][:12])
    for item in portable['images']:
        if item['id'] not in wanted:continue
        for oldkey,newkey in [('image_path','archive_image'),('label_path','archive_label')]:
            dest=smoke/item[newkey];dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/item[oldkey],dest)
    env={**os.environ,'YOLO_VERBOSE':'False','YOLO_CONFIG_DIR':str(stage/'settings')}
    cmd=[sys.executable,'-X','utf8','-u','-B',str(code/'scripts/kaggle_e4_b0_worker.py'),'--data-root',str(smoke),'--device','cpu','--smoke']
    for arm in ['control','hardneg']:
        extra=[]
        if arm=='hardneg':
            from src.e4_b0_mining import mine
            selected=mine(smoke,stage/'smoke_control/best.pt',stage/'smoke_control/training_summary.json',smoke/'clean_teacher_manifest.json',device='cpu',smoke=True)
            write_new(audit/'mining_smoke.json',selected);extra=['--manifest',str(smoke/'clean_teacher_manifest.json')]
        proc=subprocess.run([*cmd,'--arm',arm,'--out-dir',str(stage/('smoke_'+arm)),*extra],cwd=stage,env=env,capture_output=True)
        (audit/(arm+'_smoke.log')).write_bytes(proc.stdout+proc.stderr)
        if proc.returncode:raise RuntimeError(proc.stderr.decode('utf-8',errors='replace')[-2500:])
    write_new(audit/'preflight.json',dict(status='PASSED',control_train_smoke=True,clean_teacher_mining_smoke=True,hardneg_train_smoke=True,
        payload_sha256=sha(upload/'b0_inputs.zip'),data_manifest_sha256=sha(out/'images_manifest.json'),
        note='Technical 1-epoch smoke only; main arms start fresh from COCO and use 100 max epochs with delayed stopping.'))
    reviewed={}
    for directory in ['v043_e4_b0_preparation','v044_e4_b0_clean_teacher_preparation']:
        index=json.loads((ROOT/'outputs/system_evidence'/directory/'negative_visual_review/review_index.json').read_text(encoding='utf-8'))
        reviewed.update({x['id']:x['image_sha256'] for x in index['images']})
    normal={i for p in pools for i in p['candidate_ids']}|{i for i in arms['control']['val'] if not i.startswith('base_')}
    if any(reviewed.get(i)!=records[i]['image_sha256'] for i in normal):raise ValueError('Unreviewed normal image in camera-safe pool')
    write_new(out/'visual_review.json',dict(status='SELECTED_IMAGES_VISUALLY_SCREENED',normal_images=len(normal),
        source_manifest_sha256=sha(out/'images_manifest.json'),eligibility='Subset of the 692 images directly reviewed on v043/v044 sheets, identity checked by image ID and SHA. No UA development images remain.',
        qualifications=json.loads((ROOT/'data/processed/v003_e4_b0_clean_teacher_pool/visual_review.json').read_text(encoding='utf-8'))['qualifications'],
        label_policy='Public-normal weak labels and visibility limits retained, not full-interval human-gold certification.'))
    log(ROOT,'B0 camera-safe pool/preflight đã đạt control -> clean mining -> hardneg smoke trên ảnh thật; '+str(len(arms['control']['train']))+' train/'+str(len(arms['control']['val']))+' val mỗi arm, '+str(len(pools))+' TAD normal training sources, 0 UA development. Nhãn/ảnh normal là subset đã xem trực tiếp, SHA khớp; không dùng weights smoke để main fit. Dữ liệu v005/preflight v049, các preparation v002/v003/v043/v044 giữ nguyên.')
    print('CLEAN_TEACHER_PREFLIGHT_PASSED',flush=True)


if __name__=='__main__':main()
