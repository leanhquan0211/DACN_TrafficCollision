"""Lock corrected E4 source roles and extraction batches; disclose frozen B0 exposure."""
from __future__ import annotations
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from collections import Counter

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import reserve,write_new,sha,log
from src.e4_governance import source_key,exposure_index
from scripts.build_human_verified_release import _load_all_signal_paths

VERSION='v039_e4_corrected_data_plan'


def materialize(sequence,archive,runtime):
    target=ROOT/'data_raw/ua_detrac/mp4_25fps'/f'{sequence}.mp4'
    names=sorted(n for n in archive.namelist() if f'/{sequence}/' in '/'+n and n.endswith('.jpg'))
    if not names:raise ValueError('Missing source sequence')
    if target.exists():raise FileExistsError('New sequence unexpectedly materialized; verify provenance first')
    temp=runtime/f'{sequence}.mp4'
    with (runtime/f'{sequence}_ffmpeg.log').open('xb') as err:
        proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-f','image2pipe','-framerate','25',
            '-vcodec','mjpeg','-i','pipe:0','-c:v','libx264','-preset','veryfast','-crf','18',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(temp)],stdin=subprocess.PIPE,stderr=err)
        for name in names:proc.stdin.write(archive.read(name))
        proc.stdin.close()
        if proc.wait():raise RuntimeError('Sequence encoding failed')
    target.parent.mkdir(parents=True,exist_ok=True)
    with temp.open('rb') as src,target.open('xb') as dst:shutil.copyfileobj(src,dst)
    return target,len(names)


def enrich(item,metadata,role):
    import cv2
    x=dict(item);vid=x['video_id'];path=ROOT/x.get('rel_path',x.get('mp4_rel_path'))
    cap=cv2.VideoCapture(str(path));frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=float(cap.get(cv2.CAP_PROP_FPS));cap.release()
    if frames<=0 or fps<=0:raise ValueError('Unreadable media: '+str(path))
    x.update(rel_path=path.relative_to(ROOT).as_posix(),frames=frames,fps=fps,duration_s=frames/fps,
        size_bytes=path.stat().st_size,media_sha256=sha(path),role=role)
    if x['dataset']=='ACCIDENT':
        a=metadata[vid];x.update(accident_frame=int(a['accident_frame']),author_bbox_norm=[float(a[k]) for k in ['x1','y1','x2','y2']])
    x['mode']='unlabeled' if role in ['new_test','cohort_c'] else 'positive' if x['dataset']=='ACCIDENT' else 'negative'
    x['source_key']=list(source_key(x));return x


def pack(items,prefix,include_b0=False):
    batches=[];current=[];size=frames=0
    for x in sorted(items,key=lambda x:x['video_id']):
        if x['size_bytes']>300_000_000 or x['frames']>35000:raise ValueError('Oversized single video')
        if current and (size+x['size_bytes']>300_000_000 or frames+x['frames']>35000):
            batches.append(dict(batch_id=f'{prefix}_{len(batches)+1:02d}',videos=current,bytes=size,frames=frames,include_b0=include_b0));current=[];size=frames=0
        current.append(x);size+=x['size_bytes'];frames+=x['frames']
    if current:batches.append(dict(batch_id=f'{prefix}_{len(batches)+1:02d}',videos=current,bytes=size,frames=frames,include_b0=include_b0))
    return batches


def main():
    out=reserve(ROOT,'data_audit',VERSION,source='User authorizes autonomous E4 completion; repair source isolation, preserve v036')
    prior=ROOT/'outputs/data_audits/v037_e4_screening_and_split';old=ROOT/'outputs/research_planning/v036_parity_and_e4_preparation/manifests'
    draft=json.loads((prior/'split_repair_proposal.json').read_text());screen=json.loads((prior/'visual_screening_decisions.json').read_text())
    metadata={Path(x['path']).stem:x for x in csv.DictReader((ROOT/'data_raw/accident/public_selected/metadata-real.csv').open(encoding='utf-8'))}
    splits={role:list(draft[role]) for role in ['training','validation']}
    te=json.loads((old/'e4_new_independent_test.json').read_text());splits['new_test']=te['positives_accident']+te['negatives_tad']
    protected=json.loads((ROOT/'outputs/final_evaluation/v033_locked_final_results/locked_manifests/unique_eval_videos_manifest.json').read_text())['videos']
    protected_keys={source_key(x) for x in protected};test_keys={source_key(x) for x in splits['new_test']}
    e3=json.loads((ROOT/'outputs/data_audits/v026_hardneg_release/temporal_data.json').read_text())['records']
    # Add only historical safe sources omitted by the ACCIDENT/TAD-only v036 lists.
    reuse_roles={}
    for record in e3:
        key=source_key(record)
        if key in protected_keys or key in test_keys:continue
        role='training' if record['split']=='train' else 'validation'
        if reuse_roles.get(key)=='training':continue
        reuse_roles[key]=role
    paths=_load_all_signal_paths()
    for vid,ds,path in [('CADP_001407','CADP','data_samples/cadp/cadp_001407_clean_display20fps.mp4'),
                        *[(s,'UA-DETRAC',f'data_samples/ua_detrac/{s}.mp4') for s in ['MVI_20011','MVI_20012','MVI_20032']]]:
        records=[x for x in e3 if x['video_id']==vid]
        if records:
            role=reuse_roles[source_key(records[0])]
            splits[role].append(dict(video_id=vid,dataset=ds,source_group=vid,rel_path=path,legacy_reuse=True))
    runtime=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution'/VERSION;runtime.mkdir(parents=True)
    with zipfile.ZipFile(ROOT/'data_raw/ua_detrac/DETRAC-Images.zip') as archive:
        for role,key in [('training','training'),('validation','validation'),('new_test','new_test')]:
            for seq in screen['provisional_allocation_only'][key]:
                path,n=materialize(seq,archive,runtime)
                decision=next(x for x in screen['sequences'] if x['video_id']==seq)
                splits[role].append(dict(video_id=seq,dataset='UA-DETRAC',source_group=seq,
                    camera_group=decision['camera_group'],rel_path=path.relative_to(ROOT).as_posix(),
                    label_level='sampled_visible_roadway_negative',screening_limit=decision['limitation']))
                print('MATERIALIZED',seq,n,flush=True)
    with (ROOT/'data/registries/b0_normal_expanded_v1_split.csv').open(encoding='utf-8-sig') as f:b0=list(csv.DictReader(f))
    exposure=exposure_index(b0,e3)
    for role in splits:
        splits[role]=[enrich(x,metadata,role) for x in splits[role]]
        for x in splits[role]:
            x['historical_exposure']=sorted(exposure.get(source_key(x),[]))
            x['strict_temporal_independent_eligible']=not any(tag.startswith('E3:') for tag in x['historical_exposure'])
    keys={role:{source_key(x) for x in values} for role,values in splits.items()}
    if keys['training']&keys['validation'] or (keys['training']|keys['validation'])&keys['new_test']:raise ValueError('Source leakage')
    if (keys['training']|keys['validation'])&protected_keys:raise ValueError('Protected source in training/validation')
    camera_sets={role:{x['camera_group'] for x in values if x.get('camera_group')} for role,values in splits.items()}
    if camera_sets['training']&camera_sets['validation'] or (camera_sets['training']|camera_sets['validation'])&camera_sets['new_test']:raise ValueError('New DETRAC camera overlap')
    for role,values in splits.items():write_new(out/f'{role}.json',dict(status='LOCKED_BEFORE_E4_TRAINING',videos=values))
    cache_sources={vid:str(p.relative_to(ROOT).as_posix()) for vid,p in paths.items()}
    # Original eight v036 batches remain historical. New work is repacked using actual container counts.
    extraction=[x for role in ['training','validation'] for x in splits[role] if x['video_id'] not in cache_sources]
    batches=pack(extraction,'e4a_extract')+pack(splits['new_test'],'e4_new_test',True)
    # Cohort C is evaluated in a separate frozen pass; no selector may consume it.
    c=json.loads((ROOT/'outputs/final_evaluation/v033_locked_final_results/locked_manifests/cohort_c_independent_car_to_car.json').read_text())
    cids={x['video_id'] for x in c['positives_video_level']+c['negatives']}
    citems=[enrich({**x,'rel_path':x['mp4_rel_path']},metadata,'cohort_c') for x in protected if x['video_id'] in cids]
    batches+=pack(citems,'e4_cohort_c',True)
    # Appearance scores for validation are isolated from model fitting and test selection.
    batches+=pack(splits['validation'],'e4_validation_shared',True)
    write_new(out/'extraction_batches.json',dict(batches=batches))
    write_new(out/'cache_sources.json',cache_sources)
    plan=dict(status='LOCKED_CORRECTED_SOURCE_SPLITS',counts={k:dict(videos=len(v),datasets=dict(Counter(x['dataset'] for x in v))) for k,v in splits.items()},
        extraction_batches=len(batches),new_detector_extraction_videos=len(extraction),
        strict_temporal_new_test_videos=sum(x['strict_temporal_independent_eligible'] for x in splits['new_test']),
        evaluation_scope='Report full requested 217 ACCIDENT + 7 TAD + screened DETRAC with explicit B0/E3 exposure strata; clean temporal primary excludes six E3-exposed TAD. Frozen B0/Fusion results are not claimed globally unseen.',
        b0_retrain='New clean-source COCO-initialized B0 control and hard-negative arm; both exclude new test/protected roots, report separately from frozen B0.',
        screening='Zero observed collisions/aftermath in sampled frames only; not exhaustive hidden-contact certification.',
        provenance=dict(v036_test_sha256=sha(old/'e4_new_independent_test.json'),screening_sha256=sha(prior/'visual_screening_decisions.json')))
    write_new(out/'plan_summary.json',plan)
    log(ROOT,'Tự chốt theo quyền hạn mới: khóa split nguồn đã sửa tại '+out.relative_to(ROOT).as_posix()+'. Dùng chung train B0/T0/B3; giữ 217 ACCIDENT + 7 TAD cho bảng test yêu cầu và báo exposure riêng, primary temporal loại 6 TAD đã dùng E3. Không tuyên bố test này chưa phơi nhiễm B0. Quy mô: '+json.dumps(plan['counts'],ensure_ascii=False)+'.')
    print(json.dumps(plan,indent=2),flush=True)


if __name__=='__main__':main()
