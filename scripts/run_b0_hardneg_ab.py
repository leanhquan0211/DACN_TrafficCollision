"""Run the baseline and matched supervised B0 arms only after video validation qualifies."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_development_data_quality import norm_dataset, provenance, table
from scripts.evaluate_development_batch import read
from scripts.inventory_temporal_sources import group
from scripts.run_collision_mvp import write_json
from scripts.train_b0 import evaluate_frames, training_arguments
from src.data_preparation import sha256_file
from src.storage_paths import artifact_path, inside, output_path


def locked_inputs(release_path, config, operating):
    """Check the staged supplement and frozen train/val assets, excluding test."""
    release = read(release_path)
    op_path = ROOT/config['operating_point']
    checkpoint = artifact_path(ROOT,operating['checkpoint'])
    if (release['operating_point_sha256']!=sha256_file(op_path)
            or sha256_file(checkpoint)!=operating['checkpoint_sha256']):
        raise ValueError('Operating point hoặc checkpoint sai SHA.')
    if sha256_file(inside(ROOT,release['visual_review']))!=release['visual_review_sha256']:
        raise ValueError('Review ảnh âm khác SHA.')
    provenance_path = inside(ROOT,release['base_provenance'])
    if sha256_file(provenance_path)!=release['base_provenance_sha256']:
        raise ValueError('Base release thay đổi.')
    rows = [r for r in table(provenance_path) if r['split'] in ('train','val')]
    groups = {s:{r['leakage_group'] for r in rows if r['split']==s} for s in ('train','val')}
    if groups['train'] & groups['val']:
        raise ValueError('Trùng group train/val.')
    frames = {(r['source_dataset'],r['source_sequence'],int(r['source_frame'])) for r in rows}
    hashes = set()
    pairs = Counter()
    for item in release['supplements']:
        focus = ('TAD',item['video'],item['frame'])
        if (focus in frames or item['pixel_sha256'] in hashes
                or item['label_status'] not in ('verified_negative','verified_v010') or item['label']!='negative'
                or item['arm'] not in ('A','B')):
            raise ValueError('Supplement trùng hoặc chưa xác minh.')
        if (sha256_file(inside(ROOT,item['image']))!=item['image_sha256']
                or sha256_file(inside(ROOT,item['yolo_label']))!=item['label_sha256']
                or inside(ROOT,item['yolo_label']).stat().st_size!=0):
            raise ValueError('Ảnh/nhãn supplement thay đổi.')
        frames.add(focus)
        hashes.add(item['pixel_sha256'])
        pairs[(item['pair_id'],item['video'],item['arm'])] += 1
    expected = {(pair,vid,arm) for pair,vid,_ in pairs for arm in ('A','B')}
    if set(pairs)!=expected or set(pairs.values())!={1} or len(pairs)!=2*release['pairs']:
        raise ValueError('Hai arm không cân số ảnh theo clip.')
    return release,provenance_path,rows,checkpoint


def qualify_validation(specs, config, train_groups, reserved_ids, reserved_hash, history):
    """Keep validation disjoint in source, camera and media; gate duration before train."""
    seen_media,seen_hashes,seen_events = set(),set(),set()
    positive,negative = [],[]
    for r in specs:
        ident = r['id']
        source = group(ident)
        path = inside(ROOT,r['path'])
        digest = r['sha256']
        camera = r['camera_group']
        if (not camera or camera in train_groups or ident in reserved_ids or path.stem in reserved_ids
                or source in reserved_ids or group(path.stem) in reserved_ids or digest in reserved_hash
                or digest in seen_hashes or path in seen_media or history.get(
                    (norm_dataset(r['dataset']),source),set()
                ).intersection({'train','test','reserve','existing_frame_probe_or_reserve'})
                or r['camera_reviewed'] is not True or r['status']!='qualified'):
            raise ValueError(f'Nguồn validation chưa hợp lệ: {ident}')
        if sha256_file(path)!=digest or sha256_file(inside(ROOT,r['evidence']))!=r['review_sha256']:
            raise ValueError(f'Validation media hoặc chứng cứ sai SHA: {ident}')
        seen_media.add(path)
        seen_hashes.add(digest)
        if r['label']=='negative' and r['full_interval_negative_reviewed'] is True and r['duration_seconds']>0:
            negative.append(r)
        elif r['label'] in ('point','interval'):
            x1,y1,x2,y2 = r['author_bbox_norm']
            if (not r['event_id'] or r['event_id'] in seen_events or not 0<=x1<x2<=1 or not 0<=y1<y2<=1
                    or r['impact_verified'] is not True or r['onset']<0):
                raise ValueError(f'Impact validation thiếu căn cứ: {ident}')
            positive.append(r)
            seen_events.add(r['event_id'])
        else:
            raise ValueError(f'Phạm vi nhãn âm chưa xác minh: {ident}')
    a = config['acceptance']
    if (len(positive)<a['min_positive_events'] or
            len({r['camera_group'] for r in positive})<a['min_positive_camera_groups'] or
            len({r['camera_group'] for r in negative})<a['min_negative_camera_groups'] or
            sum(r['duration_seconds'] for r in negative)<a['min_reviewed_negative_seconds']):
        raise ValueError('Validation video chưa đủ số sự kiện, camera hoặc thời lượng âm đã khóa.')


def verify_validation_frames(specs,policy):
    """Validate the complete frame range and PTS before starting either training arm."""
    from scripts.analyze_b0 import media_timestamps
    from src.data_preparation import probe_video
    for row in specs:
        media = inside(ROOT,row['path'])
        decoded = probe_video(media)
        n = decoded['decoded_frames']
        pts = media_timestamps(media,n)
        elapsed = pts[-1]-pts[0]+1/decoded['fps']
        if (n!=row['frames'] or abs(elapsed-row['duration_seconds'])>1e-3
                or abs(decoded['fps']-row['fps'])>1e-6):
            raise ValueError(f'Media khác số frame, FPS hoặc PTS trong validation: {row["id"]}')
        if row['label']!='negative':
            onset = row['onset']
            if not 0<=onset<n or (row['label']=='point' and pts[-1]<pts[onset]+policy['impact_detection_post_s']-1e-8):
                raise ValueError(f'Không đủ cửa sổ impact: {row["id"]}')
            if row['label']=='interval' and not onset<=row['end']<n:
                raise ValueError(f'Khoảng nhãn dương ngoài video: {row["id"]}')


def write_dataset(target,release,base_dir,rows,arm):
    import yaml
    paths = {s:[base_dir/r['export_image'] for r in rows if r['split']==s] for s in ('train','val')}
    paths['train'].extend(inside(ROOT,r['image']) for r in release['supplements'] if r['arm']==arm)
    for name,images in paths.items():
        with (target/f'{name}.txt').open('x',encoding='utf-8') as stream:
            stream.write(''.join(f'{image.as_posix()}\n' for image in images))
    dataset = target/'dataset.yaml'
    with dataset.open('x',encoding='utf-8') as stream:
        yaml.safe_dump(dict(path=target.as_posix(),train='train.txt',val='val.txt',names={0:'accident'}),stream)
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--validation',type=Path)
    parser.add_argument('--validation-sha256')
    parser.add_argument('--version',help='Canonical B0 experiment version')
    parser.add_argument('--vram-audit',type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--train',action='store_true')
    args = parser.parse_args()
    config_path = ROOT/'configs/b0_hardneg_ab_v1.json'
    config = read(config_path)
    op = read(ROOT/config['operating_point'])
    release,provenance_path,rows,checkpoint = locked_inputs(args.release,config,op)
    if args.check:
        print(f"A/B bổ sung {release['pairs']} cặp; validation video trong release: {release['video_validation']}")
        return 0
    if not all((args.validation,args.validation_sha256,args.version,args.vram_audit)):
        parser.error('Train cần video validation đã khóa SHA, version run và VRAM probe.')
    validation_path = inside(ROOT,args.validation)
    vram_path = inside(ROOT,args.vram_audit)
    if sha256_file(validation_path)!=args.validation_sha256:
        raise ValueError('Validation manifest khác SHA đã khóa.')
    validation = read(validation_path)
    if validation['scope']!='b0_ab_video_validation' or validation['status']!='locked':
        raise ValueError('Chưa có video validation được khóa.')
    ready = read(vram_path)
    measured = next((p for p in ready['probes'] if p['status']=='synthetic_backward_ok'),None)
    if (not measured or ready['checkpoint_sha256']!=op['checkpoint_sha256']
            or ready['imgsz']!=config['imgsz'] or ready['amp']!=config['amp']
            or measured['batch'] not in (config['batch'],config['fallback_batch'])):
        raise ValueError('Chưa có VRAM probe phù hợp.')
    hold = output_path(ROOT,'data_audit','v009_cohort_qualification')/'qualification.csv'
    held = table(hold)
    old_roles = read(output_path(ROOT,'shared_evaluation','v011_development_batch')/'development_report.json')
    _,history,_,_ = provenance(old_roles['videos'])
    train_groups = {r['camera_group'] for r in release['supplements']} | {
        r['leakage_group'] for r in rows if r['split']=='train'}
    qualify_validation(validation['videos'],config,train_groups,
                       {k for r in held for k in (r['video'],group(r['video']))},{r['sha256'] for r in held},history)
    if sha256_file(ROOT/'src/expanded_event_evaluator.py')!=old_roles['evaluator_sha256']:
        raise ValueError('Evaluator khác v011.')
    verify_validation_frames(validation['videos'],old_roles['policy'])
    for row in rows:
        for field,digest in (('export_image','image_sha256'),('export_label','label_sha256')):
            if sha256_file(inside(ROOT,provenance_path.parent/row[field]))!=row[digest]:
                raise ValueError('Train/val base thay đổi.')
    os.environ['YOLO_CONFIG_DIR'] = str(ROOT/'.tmp/ultralytics')
    os.environ['YOLO_OFFLINE'] = 'true'
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    import torch
    import ultralytics
    from ultralytics import YOLO
    from scripts.evaluate_b0_hardneg_ab import compare_video_validation
    if not torch.cuda.is_available() or ultralytics.__version__!=op['ultralytics_version']:
        raise RuntimeError('Runtime CUDA/Ultralytics không phù hợp.')
    config_train = read(ROOT/config['base_recipe']) | config | {
        'batch':measured['batch'],'prediction_confidence':op['prediction_confidence'],
        'matching_iou':op['matching_iou']}
    out = output_path(ROOT,'baseline',args.version,baseline='B0')
    out.mkdir(parents=True)
    write_json(out/'artifact_identity.json',dict(run_id=out.name,baseline='B0',name='B0 hard negatives A/B'))
    write_json(out/'requested_config.json',dict(recipe=config_train,locked_validation_sha256=args.validation_sha256,
               release_sha256=sha256_file(args.release),vram_sha256=sha256_file(vram_path),
               checkpoint_sha256=op['checkpoint_sha256'],torch=torch.__version__,ultralytics=ultralytics.__version__))
    model_paths = {'baseline':checkpoint}
    datasets = {}
    for arm in ('A','B'):
        work = out/arm
        work.mkdir()
        dataset = write_dataset(work,release,provenance_path.parent,rows,arm)
        datasets[arm] = dataset
        model = YOLO(str(checkpoint))
        def quiet_epoch(trainer):
            print(f'{arm} epoch {trainer.epoch+1}/{trainer.epochs}')
        model.add_callback('on_train_epoch_end',quiet_epoch)
        model.train(data=str(dataset),project=str(work),name='train',exist_ok=False,deterministic=True,
                    cache=False,save=True,verbose=False,**training_arguments(config_train))
        model_paths[arm] = work/'train/weights/last.pt'
        if len(table(work/'train/results.csv'))!=config_train['epochs']:
            raise ValueError(f'{arm} không đủ ngân sách epoch đã khóa.')
    stats = {}
    for name,path in model_paths.items():
        model = YOLO(str(path))
        metrics = model.val(data=str(datasets.get(name,datasets['A'])),split='val',
                            imgsz=op['imgsz'],device=config_train['device'],batch=config_train['batch'],
                            workers=0,verbose=False,project=str(out/name),name='image_map')
        manual = evaluate_frames(model,rows,provenance_path.parent/'dataset.yaml','val',config_train,out/name/'fixed_images')
        stats[name] = dict(checkpoint_sha256=sha256_file(path),fixed_image_metrics=manual,map50=float(metrics.box.map50))
    comparison = compare_video_validation(out,model_paths,validation['videos'],op,config,old_roles['policy'])
    write_json(out/'experiment.json',dict(scope='paired A/B, video validation only',images=stats,videos=comparison))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
