"""Kaggle CPU pixel/native-bound PNG frame pairs, no encoder fitting or held reads."""
from __future__ import annotations
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def run(args):
    from src.training_platform_guard import require_kaggle_compute
    require_kaggle_compute()
    from src.cloud_media_sources import MediaResolver,sha
    from src.scene_visual_features import selected_frames,tools
    from src.spatial_framepack import examples_for,canonical_box,letterbox_geometry,encode_bgr_png
    if args.out.exists():raise FileExistsError(args.out)
    args.out.mkdir(parents=True);events=json.loads(args.manifest.read_text())['records'];spatial=json.loads(args.regions.read_text());regions={r['video_id']:r for r in spatial['records']};background=json.loads(args.background.read_text())['records'];held=json.loads(args.protected.read_text())['records'];train={tuple(i['source']) for i in events if i['role']=='training'};val={tuple(i['source']) for i in events if i['role']=='validation'}
    if len(events)!=860 or train&val or (train|val)&{tuple(i['source']) for i in held} or {i['declared_media_sha256'] for i in events}&{i['media_sha256'] for i in held} or any(i['video_id']=='20220620_acci-bg41' for i in events):raise ValueError('Frame preparation source scope differs')
    units=subprocess.run([sys.executable,'-m','unittest','tests.test_spatial_framepack','tests.test_scene_visual_features','-v'],capture_output=True,text=True);(args.out/'unit_tests.log').write_text(units.stdout+units.stderr)
    if units.returncode:raise RuntimeError('Framepack unit gates failed before actual media')
    probe=subprocess.run([sys.executable,'-I','-c',"import sys;sys.path.insert(0,sys.argv[1]);import scripts.maintenance.kaggle_spatial_framepack;import src.spatial_framepack;assert 'torch' not in sys.modules;print('ISOLATED_FRAMEPACK_IMPORT_PASS')",str(Path.cwd())],capture_output=True,text=True);(args.out/'isolated_import.log').write_text(probe.stdout+probe.stderr)
    if probe.returncode:raise RuntimeError('Framepack isolated import failed')
    batches=json.loads(args.batches.read_text())['batches']
    if args.pilot_only:
        wanted={'Hjax6nMPd6Q_00','KZ8uvPQdYdk_00','LsXzcdBISgw_00','20220518_acci-bg56'};batches=[dict(id='four_train_pilot',video_ids=[i['video_id'] for i in events if i['video_id'] in wanted])]
    else:batches=batches[args.shard::args.shards]
    lookup={i['video_id']:i for i in events};index=json.loads((args.source/'development/feature_index.json').read_text());resolver=MediaResolver(args.input,Path('/tmp/spatial_framepack_media')/str(args.shard));records=[];started=time.monotonic();packs=args.out/'packs';packs.mkdir()
    for batch in batches:
        total_bytes=0;total_native=0
        for vid in batch['video_ids']:
            item=lookup[vid]
            if args.pilot_only and item['role']!='training':raise ValueError('Pilot may only read TRAIN sources')
            path=args.source/'development/features'/(vid+'.jsonl.gz')
            if sha(path)!=index[vid]:raise ValueError('Canonical original feature cache SHA differs')
            with gzip.open(path,'rt') as f:r=json.loads(f.read())
            rows=examples_for(r,item,[a for a in background if a['video_id']==vid],index[vid]);wanted={row['native_frame_index'] for row in rows}|{row['previous_native_frame_index'] for row in rows if row['previous_native_frame_index'] is not None};frames={};media=resolver.get(item);total_bytes+=media.stat().st_size;total_native+=r['native_frames']
            if total_bytes>300_000_000 or total_native>35000:raise ValueError('Actual source subbatch byte/native-frame cap exceeded')
            pixel=hashlib.sha256();observed=[];metadata=None
            for frame,t,raw,metadata in selected_frames(media,size=960):
                slot=len(observed)
                if slot>=len(r['frame_indices']) or frame!=r['frame_indices'][slot] or abs(t-r['timestamps_s'][slot])>1e-6:raise ValueError('Framepack canonical index/clock differs')
                observed.append(frame);pixel.update(raw)
                if frame in wanted:
                    png,bgr_sha,png_sha=encode_bgr_png(raw);frames[frame]=dict(kind='frame',native_frame_index=frame,timestamp_s=t,raw_bgr_sha256=bgr_sha,png_sha256=png_sha,png_base64=base64.b64encode(png).decode('ascii'))
            if metadata is None or observed!=r['frame_indices'] or len(metadata['native_pts_ticks'])!=r['native_frames'] or pixel.hexdigest()!=r['resized_bgr_concat_sha256'] or set(frames)!=wanted:raise ValueError('Framepack native/pixel/PNG frame binding failed')
            stream=metadata['stream'];geometry=letterbox_geometry(int(stream['width']),int(stream['height']));annotation=regions.get(vid)
            for row in rows:
                row['roi_norm_canvas']=None;row['spatial_status']='not_positive_spatial_target'
                if row['group']=='positive':
                    if annotation is None or annotation['point_native_frame']!=item['point_frame'] or annotation['media_sha256']!=item['declared_media_sha256']:raise ValueError('Spatial/event/media annotation differs')
                    row['spatial_status']=annotation['spatial_status']
                    if annotation['spatial_status']=='public_region_at_event_point':
                        if int(stream['width'])*annotation['author_height']!=int(stream['height'])*annotation['author_width']:raise ValueError('Author and actual image aspect differ; do not invent ROI transform')
                        row['roi_norm_canvas']=canonical_box(annotation['author_bbox_norm_raw_image_xyxy'],int(stream['width']),int(stream['height']))
            target=packs/(vid+'.jsonl.gz');header=dict(kind='header',schema='lossless_spatial_scene_framepack_v1',video_id=vid,role=item['role'],source=item['source'],media_sha256=item['declared_media_sha256'],canonical_cache_gzip_sha256=index[vid],full_selected_bgr_concat_sha256=pixel.hexdigest(),native_frames=r['native_frames'],canonical_observations=len(observed),geometry=geometry,source_dimensions=[int(stream['width']),int(stream['height'])],color=metadata['color'],examples=rows,scope='Shared lossless training/VAL points plus exact predecessor; original runtime sampling unchanged. Public regions weak,3corrected point fallbacks preserved. No labels for previous/other frames.')
            with gzip.open(target,'xt',encoding='utf-8') as f:
                f.write(json.dumps(header,separators=(',',':'))+'\n')
                for frame in sorted(frames):f.write(json.dumps(frames[frame],separators=(',',':'))+'\n')
            record=dict(video_id=vid,role=item['role'],batch_id=batch['id'],framepack_relative_path=target.relative_to(args.out).as_posix(),framepack_sha256=sha(target),source_media_sha256=item['declared_media_sha256'],canonical_cache_gzip_sha256=index[vid],frames=len(frames),examples=len(rows),examples_by_group={group:sum(row['group']==group for row in rows) for group in ['positive','author_normal','reviewed_background']},pixel_binding_exact=True,output_bytes=target.stat().st_size);records.append(record)
            with (args.out/'completed.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            print('FRAMEPACK_PROGRESS',json.dumps(dict(shard=args.shard,complete=len(records),video_id=vid,role=item['role'],frames=len(frames),examples=len(rows))),flush=True)
        with (args.out/'batch_audit.jsonl').open('a') as f:f.write(json.dumps(dict(batch_id=batch['id'],source_bytes=total_bytes,native_frames=total_native,max_bytes=300_000_000,max_frames=35000))+'\n')
    ffmpeg,_=tools();build=subprocess.run([ffmpeg,'-version'],capture_output=True,text=True);summary=dict(status='SPATIAL_FRAMEPACK_PILOT_PASS' if args.pilot_only else 'SPATIAL_FRAMEPACK_SHARD_COMPLETE',shard=args.shard,shards=args.shards,records=records,elapsed_s=time.monotonic()-started,compute_platform='Kaggle CPU',new_fits=0,protected_feature_or_media_reads=0,source_manifest_sha256=sha(args.manifest),background_sha256=sha(args.background),regions_sha256=sha(args.regions),batches_sha256=sha(args.batches),source_metadata_hashes=json.loads(args.regions.read_text())['source_csv_sha256'],ffmpeg_build=build.stdout,scope='Only lossless PNG/shared frame pairs. No CNN features/fitting, no held data, no new event/interval/Gold labels. Bulky caches stay in Kaggle, client collects metadata only.')
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2));print('FRAMEPACK_COMPLETE',json.dumps(dict(status=summary['status'],shard=args.shard,videos=len(records),elapsed_s=summary['elapsed_s'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('/kaggle/input'));p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--pilot-only',action='store_true')
    for name in ['source','manifest','regions','background','protected','batches','out']:p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
