"""Prepare an immutable registered cache-only point-retrieval diagnostic release."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.e4_artifacts import reserve,sha,write_new,log
from src.scene_point_probe import sample_sequence,point_target,FEATURE_NAMES


def main():
    output=reserve(ROOT,'shared_evaluation','v064_scene_point_localization_probe',source='Post-E4 diagnostic: conditional annotated scene-point retrieval from frozen generic vehicle-track caches; all fitting Kaggle CPU only; not event F1')
    data=reserve(ROOT,'data_release','v006_scene_point_probe',source='Derived ONLY from accepted v060 development scope; point targets and author-normal clips remain distinct; no test/cache edits')
    for baseline in ['T0','B3']:
        reserve(ROOT,'baseline','v064_scene_point_localization_probe',baseline=baseline,source='Kaggle CPU point-retrieval models; frame MLP and causal feature/clock GRU controls; not E4 legacy architectures or event classifier')
    stage=Path(os.environ['LOCALAPPDATA'])/'DACN_E4_execution/scene_point_v064';stage.mkdir(exist_ok=False)
    upload=stage/'upload';upload.mkdir();bundle=stage/'bundle_attempt2';(bundle/'src').mkdir(parents=True)
    contract=ROOT/'outputs/data_audits/v060_scene_point_supervision_contract/point_scope_records.json'
    points=json.loads(contract.read_text(encoding='utf-8'))['records']
    accepted=[r for r in points if r['status'] in ['accepted_point','accepted_author_normal_clip']]
    policy=dict(task='Conditional annotated impact-point retrieval, not online event detection',
        motivation='Isolate whether scene-wide vehicle motion can localize the nominated impact without any B2 candidate gate, before expensive visual-feature training.',
        references=[dict(url='https://arxiv.org/pdf/1903.09868',use='Presence vs onset separation only. StartNet author method uses ClsNet/LocNet and policy gradients, NOT reproduced.'),
                    dict(url='https://arxiv.org/html/2505.17449v1',use='Causal GRU and generic detector evidence motivate a lightweight scene branch. No anticipation/AdaLEA or accident-exposed B0 feature.'),
                    dict(url='https://docs.pytorch.org/docs/2.11/generated/torch.nn.CrossEntropyLoss.html',use='Categorical nominated-point competition over clip timesteps, masks padding. Not dense background supervision.')],
        loss='Mean per-video categorical CE over uniformly sampled scene scores, target first sample at/after nominated impact within0.5s. Off-anchor frames are competitive locations for this nominated point, never labeled collision-negative. One-point annotation retrieval assumption, not proof of only one physical collision.',
        features='31 scene-wide observed-vehicle box/occupancy/motion features, derived causally from source cache PTS, no B0/candidate/pair identity, clip duration, absolute timestamp or label inputs.',
        sampling='Fixed0.25s grid from first PTS, first source frame at/after grid; deterministic last-frame EOF flush for every clip. No point-driven frame insertion.',
        normal_policy='Retain20 author-normal records, NOT train/fine-tune/threshold against them in this conditional positive-clip experiment.',
        history='Forward unidirectional GRU; full prefix and no hidden future inputs. This cache-only diagnostic does not change production history18/elapsedTrue requirements.',
        recipe_origin='DACN E3 head budget adapted to sequence-point objective: hidden32, Adam0.001,batch32,max40,stop21,patience10,3 seeds. Gradient clip5 is a declared DACN stability adaptation, not paper reproduction.',
        rejected_alternatives='Dense BCE outside impact invents background labels; ACCIDENT positives vs TAD negatives permits source shortcut; global feature release needs canonical decoder then generic visual extraction. Conditional retrieval and clock control are a bounded feasibility probe before that cost.',
        metrics='Validation point CE; number of124 clips whose offline maximum falls in[impact,impact+0.50s]; MAE. No Strict TP/FP/FN/F1, no FP/h, no online event cap change.',
        decision_rule='Do not promote a scene-motion mechanism from window/presence accuracy. Inspect paired feature-GRU vs frame-MLP vs clock-only differences; weak localization supports moving to richer visual features rather than extra epochs.',
        limitations='Existing development caches have historical4-class/heterogeneous decoder provenance. This is a frozen-cache diagnostic, not new-runtime parity or camera-independent final evaluation.')
    write_new(output/'research_protocol.json',policy)
    def process(r):
        path=ROOT/r['cache_path']
        if sha(path)!=r['cache_sha256']:raise ValueError('Cache SHA mismatch '+r['video_id'])
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt',encoding='utf-8') as handle:sequence=sample_sequence((json.loads(line) for line in handle))
        target=point_target(sequence['timestamps_s'],r['point_timestamp_s']) if r['status']=='accepted_point' else None
        return dict(video_id=r['video_id'],role=r['role'],source=r['source'],status=r['status'],
            media_sha256=r['declared_media_sha256'],cache_path=r['cache_path'],cache_sha256=r['cache_sha256'],
            provenance=r['provenance'],point_timestamp_s=r.get('point_timestamp_s'),target_index=target,**sequence)
    started=time.monotonic();results=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,r in enumerate(pool.map(process,accepted)):
            results.append(r)
            if (i+1)%50==0:print('PREPARED',i+1,'/',len(accepted),'elapsed',round(time.monotonic()-started),flush=True)
    sources=lambda role:{tuple(r['source']) for r in results if r['role']==role}
    if sources('training')&sources('validation'):raise ValueError('Train/val overlap')
    path=data/'scene_sequences.jsonl.gz'
    with gzip.open(path,'xt',encoding='utf-8') as handle:
        for r in results:handle.write(json.dumps(r,separators=(',',':'))+'\n')
    config=dict(data_sha256=sha(path),seeds=[42,123,2026],modes=['scene_frame_mlp','scene_causal_gru','causal_clock_gru'],
        epochs=40,early_stopping_start=21,patience=10,lr=.001,batch_size=32,hidden=32,gradient_clip_norm=5.,device='cpu',platform='Kaggle CPU only')
    write_new(output/'config.json',config)
    counts={}
    for r in results:
        key=r['role']+'/'+r['status'];counts[key]=counts.get(key,0)+1
    write_new(data/'manifest.json',dict(source_contract_sha256=sha(contract),feature_names=FEATURE_NAMES,counts=counts,
        data_sha256=sha(path),source_train_val_overlap=0,protected_test_feature_reads=0,excluded_unresolved_records=len(points)-len(results),
        records=[{k:r[k] for k in ['video_id','role','source','status','media_sha256','cache_path','cache_sha256','provenance','point_timestamp_s','target_index']} for r in results],
        label_contract=policy['loss'],decoder_contract=policy['limitations']))
    for relative in ['src/scene_point_probe.py','src/training_platform_guard.py']:
        shutil.copyfile(ROOT/relative,bundle/relative)
    (bundle/'src/__init__.py').write_text('',encoding='utf-8')
    shutil.copyfile(ROOT/'scripts/maintenance/train_scene_point_probe.py',bundle/'worker.py')
    # Plain JSONL inside ZIP survives Kaggle's automatic gzip expansion exactly.
    with gzip.open(path,'rb') as source,(bundle/'scene_sequences.jsonl').open('xb') as target:shutil.copyfileobj(source,target)
    upload_config={**config,'source_release_gzip_sha256':config['data_sha256'],'data_sha256':sha(bundle/'scene_sequences.jsonl'),
        'serialization':'Plain UTF8 JSONL inside ZIP; no gzip header reconstruction needed on Kaggle expanded mount'}
    write_new(output/'config_upload.json',upload_config);write_new(bundle/'config.json',upload_config)
    shutil.make_archive(str(upload/'bundle_attempt2'),'zip',bundle)
    write_new(upload/'dataset-metadata.json',dict(id='laqun0211/dacn-e4-scene-point-v064',title='DACN E4 scene point v064',licenses=[dict(name='other')]))
    write_new(output/'preparation_attempt2.json',dict(counts=counts,elapsed_s=time.monotonic()-started,data_sha256=sha(bundle/'scene_sequences.jsonl'),bundle_zip_sha256=sha(upload/'bundle_attempt2.zip'),
        source_files={p.relative_to(bundle).as_posix():sha(p) for p in bundle.rglob('*') if p.is_file()},stage=str(stage),training=False))
    log(ROOT,'v064 đã chuẩn bị pilot scene-point có đối chứng trên cache development đóng băng: '+str(counts)+'. Mục tiêu categorical retrieval mốc được chỉ định, không dense-negative/StrictF1. Mọi fitting chỉ Kaggle CPU; chưa submit trước khi đủ test/isolated import/real-video smoke. T4v059 vẫnqueued, quota mới14:43 còn21390.009s, khôngbilling.')
    print('PREPARATION_COMPLETE',output,stage,flush=True)


if __name__=='__main__':main()
