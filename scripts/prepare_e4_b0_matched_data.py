"""Prepare source-clean, volume-matched normal-vs-hard-negative B0 arms."""
from __future__ import annotations
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import reserve,write_new,sha,log
from src.e4_governance import source_key
from src.storage_paths import processed_release_path

VERSION='v002_e4_b0_matched_images'


def main():
    import cv2,torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    target=processed_release_path(ROOT,VERSION)
    if (target/'release.json').exists():print('B0_DATA_ALREADY_READY');return
    if target.exists():raise FileExistsError('Partial B0 release requires inspection')
    plan=ROOT/'outputs/data_audits/v039_e4_corrected_data_plan'
    allitems=[x for role in ['training','validation'] for x in json.loads((plan/f'{role}.json').read_text(encoding='utf-8'))['videos']]
    roles={(source_key(x)[0],x['video_id']):x for x in allitems}
    test={source_key(x) for x in json.loads((plan/'new_test.json').read_text(encoding='utf-8'))['videos']}
    protected={source_key(x) for x in json.loads((ROOT/'outputs/final_evaluation/v033_locked_final_results/locked_manifests/unique_eval_videos_manifest.json').read_text(encoding='utf-8'))['videos']}
    old=ROOT/'data/processed/b0_normal_expanded_v1/dataset';base=[];known_frames={};pixel_roles={}
    with (old/'provenance.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    for row in rows:
        dataset=source_key(row)[0];vid=row['source_sequence'];item=roles.get((dataset,vid))
        if item is None:continue
        if source_key(item) in test|protected:raise ValueError('Protected source in B0 release')
        image=old/row['export_image'];label=old/row['export_label'];ih=sha(image);lh=sha(label)
        if ih!=row['image_sha256'] or lh!=row['label_sha256']:raise ValueError('Original B0 image/label hash mismatch')
        split='train' if item['role']=='training' else 'val'
        if ih in pixel_roles and pixel_roles[ih]!=split:raise ValueError('Duplicate pixels cross B0 splits')
        pixel_roles[ih]=split
        base.append(dict(id='base_'+image.stem,image_path=image.relative_to(ROOT).as_posix(),label_path=label.relative_to(ROOT).as_posix(),
            image_sha256=ih,label_sha256=lh,split=split,video_id=vid,dataset=dataset,frame=int(row['source_frame']),
            source_key=list(source_key(item)),provenance=row['label_origin'],historical_split=row['split'],label=row['collision_label']))
        known_frames.setdefault(vid,set()).add(int(row['source_frame']))
    runtime=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/b0_matched_data';runtime.mkdir(parents=True,exist_ok=True)
    model=YOLO(str(ROOT/'outputs/training/b0_s960_v1/weights/best.pt'))
    additions=[];selections=[]
    for item in [x for x in allitems if x['dataset'] in ['TAD','UA-DETRAC']]:
        vid=item['video_id'];folder=runtime/vid;folder.mkdir(exist_ok=True);meta=folder/'candidates.json'
        if meta.exists():candidates=json.loads(meta.read_text(encoding='utf-8'))
        else:
            stride=max(12,int(math.ceil(item['frames']/80/12))*12)
            indices=sorted(set(range(0,item['frames'],stride))|{item['frames']-1})
            indices=[f for f in indices if not any(abs(f-old)<=1 for old in known_frames.get(vid,set()))]
            candidates=[];cap=cv2.VideoCapture(str(ROOT/item['rel_path']))
            for frame in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,image=cap.read()
                if not ok:raise RuntimeError('Cannot decode normal mining frame')
                path=folder/f'{frame:06d}.jpg'
                if not path.exists():
                    if not cv2.imwrite(str(path),image,[cv2.IMWRITE_JPEG_QUALITY,95]):raise RuntimeError('JPEG export failed')
                confidence=0.
                if item['role']=='training':
                    result=model.predict(image,imgsz=960,conf=.001,iou=.7,max_det=100,device='cpu',verbose=False)[0]
                    if result.boxes is not None and len(result.boxes):confidence=float(result.boxes.conf.max().item())
                candidates.append(dict(frame=frame,path=str(path),confidence=confidence))
            cap.release();write_new(meta,candidates)
        n=min(6,len(candidates))
        if n==0:continue
        uniform=[candidates[round(i*(len(candidates)-1)/max(1,n-1))] for i in range(n)]
        if item['role']=='training':
            hard=[];gap=max(12,item['frames']//max(1,2*n))
            for x in sorted(candidates,key=lambda x:(-x['confidence'],x['frame'])):
                if all(abs(x['frame']-y['frame'])>=gap for y in hard):hard.append(x)
                if len(hard)==n:break
            for x in sorted(candidates,key=lambda x:(-x['confidence'],x['frame'])):
                if len(hard)>=n:break
                if x not in hard:hard.append(x)
            chosen=dict(control=uniform,hardneg=hard)
        else:chosen=dict(validation=uniform)
        for arm,values in chosen.items():
            ids=[]
            for value in values:
                identifier=f'{vid}_f{value["frame"]:06d}';ids.append(identifier)
                if not any(x['id']==identifier for x in additions):
                    additions.append(dict(id=identifier,staged_image=value['path'],split='train' if item['role']=='training' else 'val',
                        video_id=vid,dataset=item['dataset'],source_key=list(source_key(item)),frame=value['frame'],
                        image_sha256=sha(Path(value['path'])),label='negative',provenance='sampled_visual_normal' if item['dataset']=='UA-DETRAC' else 'public_TAD_normal',
                        frozen_b0_mining_confidence=value['confidence']))
            selections.append(dict(video_id=vid,arm=arm,ids=ids))
        print(f'B0_DATA {vid} candidates={len(candidates)} selected_per_arm={n}',flush=True)
    out=reserve(ROOT,'data_release',VERSION,source='Matched B0 clean control/hard-negative arms; identical source roles/counts and validation; excludes v039 test and all v033 sources; COCO init required')
    for x in additions:
        image=out/'images'/x['split']/(x['id']+'.jpg');image.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(x.pop('staged_image'),image);label=out/'labels'/x['split']/(x['id']+'.txt');label.parent.mkdir(parents=True,exist_ok=True);label.write_text('',encoding='utf-8')
        x.update(image_path=image.relative_to(ROOT).as_posix(),label_path=label.relative_to(ROOT).as_posix(),label_sha256=sha(label))
    allrows={x['id']:x for x in [*base,*additions]}
    splits={}
    for arm in ['control','hardneg']:
        train=[x['id'] for x in base if x['split']=='train']+[i for s in selections if s['arm']==arm for i in s['ids']]
        val=[x['id'] for x in base if x['split']=='val']+[i for s in selections if s['arm']=='validation' for i in s['ids']]
        train=list(dict.fromkeys(train));val=list(dict.fromkeys(val))
        if not train or not val or set(train)&set(val):raise ValueError('Invalid B0 split')
        if {tuple(allrows[i]['source_key']) for i in train}&{tuple(allrows[i]['source_key']) for i in val}:raise ValueError('B0 source leakage')
        splits[arm]=dict(train=train,val=val)
    if len(splits['control']['train'])!=len(splits['hardneg']['train']) or splits['control']['val']!=splits['hardneg']['val']:raise ValueError('B0 arms are not matched')
    write_new(out/'images_manifest.json',dict(images=list(allrows.values()),arms=splits,selections=selections))
    recipe=json.loads((ROOT/'configs/b0_s960_v1.json').read_text(encoding='utf-8'))
    summary=dict(status='READY_FOR_B0_TRAINING',counts={arm:{k:len(v) for k,v in split.items()} for arm,split in splits.items()},
        original_base_images=len(base),added_unique_images=len(additions),
        hard_negative_selected_above_027=sum(allrows[i].get('frozen_b0_mining_confidence',0)>=.27 for s in selections if s['arm']=='hardneg' for i in s['ids']),
        protocol='COCO-pretrained YOLOv8s, 960, original SGD/augmentation recipe; 100 max epochs, delayed stopping start=21/patience=10; seed 20261026. Only selection hardness differs between arms.',
        independence='No v039 test or v033 source in either arm; original frozen B0 exposure disclosed separately.',
        label_limit='New empty labels use sampled visible-roadway/author normal provenance; no hidden-contact guarantee.',
        initial_weights_sha256=sha(ROOT/'yolov8s.pt'),source_recipe_sha256=sha(ROOT/'configs/b0_s960_v1.json'))
    write_new(out/'release.json',summary);log(ROOT,'Chuẩn bị B0 matched arms: '+json.dumps(summary,ensure_ascii=False)+'.');print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
