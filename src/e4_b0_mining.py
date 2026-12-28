"""Hard-negative selection from a source-clean trained control, never frozen exposed B0."""
from __future__ import annotations
import json
from pathlib import Path
from src.e4_artifacts import sha,write_new


def mine(data_root: Path,teacher: Path,teacher_summary: Path,destination: Path,device='0',smoke=False):
    import cv2
    import torch
    torch.set_num_threads(2)
    from ultralytics import YOLO
    evidence=json.loads(teacher_summary.read_text(encoding='utf-8'))
    allowed=['TRAINING_COMPLETE']+(['SMOKE_COMPLETE_NOT_QUALITY_EVALUATION'] if smoke else [])
    if evidence['status'] not in allowed or evidence['arm']!='control' or evidence['test_consumed']:raise ValueError('Mining teacher must be the clean control')
    if sha(teacher)!=evidence['best_checkpoint_sha256']:raise ValueError('Mining teacher checkpoint mismatch')
    base=json.loads((data_root/'images_manifest.json').read_text(encoding='utf-8'))
    if evidence['manifest_sha256']!=sha(data_root/'images_manifest.json'):raise ValueError('Teacher source manifest differs')
    rows={x['id']:x for x in base['images']};selected=[];all_scores=[]
    model=YOLO(str(teacher))
    for n,pool in enumerate(base['mining_pools']):
        if smoke and n>=2:
            selected.extend(pool['control_uniform_ids']);continue
        candidates=pool['candidate_ids'][:12] if smoke else pool['candidate_ids']
        scores=[]
        for identifier in candidates:
            item=rows[identifier]
            if item['split']!='train' or item['source_key']!=pool['source_key']:raise ValueError('Nontraining source in mining pool')
            image=data_root/item['archive_image']
            if sha(image)!=item['image_sha256']:raise ValueError('Mining pixels changed')
            prediction=model.predict(str(image),imgsz=960,conf=.001,iou=.7,max_det=100,device=device,verbose=False)[0]
            confidence=float(prediction.boxes.conf.max().item()) if prediction.boxes is not None and len(prediction.boxes) else 0.
            scores.append(dict(id=identifier,frame=item['frame'],confidence=confidence))
        picks=[];gap=pool['minimum_frame_gap']
        for value in sorted(scores,key=lambda x:(-x['confidence'],x['frame'])):
            if all(abs(value['frame']-x['frame'])>=gap for x in picks):picks.append(value)
            if len(picks)==pool['select_count']:break
        for value in sorted(scores,key=lambda x:(-x['confidence'],x['frame'])):
            if len(picks)>=pool['select_count']:break
            if value not in picks:picks.append(value)
        if len(picks)!=pool['select_count']:raise ValueError('Insufficient matched mining samples')
        selected.extend(x['id'] for x in picks);all_scores.extend(scores)
    original_train=base['arms']['control']['train'];base_train=[i for i in original_train if i.startswith('base_')]
    final={**base,'hardneg_status':'SELECTED_FROM_SOURCE_CLEAN_CONTROL','arms':{**base['arms'],'hardneg':dict(train=base_train+selected,val=base['arms']['control']['val'])},
        'mining_teacher':dict(checkpoint_sha256=sha(teacher),training_manifest_sha256=evidence['manifest_sha256'],
            source='clean control fitted only on source-eligible training/validation',test_consumed=False,smoke=smoke)}
    if len(final['arms']['hardneg']['train'])!=len(original_train):raise ValueError('Matched volume changed')
    write_new(destination,final)
    report=dict(status='CLEAN_TEACHER_MINING_COMPLETE',teacher=final['mining_teacher'],selected_ids=selected,
        selected_count=len(selected),selected_confidence_ge_027=sum(x['confidence']>=.27 for x in all_scores if x['id'] in selected),
        candidate_images_scored=len(all_scores),manifest_sha256=sha(destination),validation_unchanged=True)
    return report
