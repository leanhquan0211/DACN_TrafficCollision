"""Audit scene-point annotation scope without creating dense labels or fitting."""
from __future__ import annotations
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.e4_artifacts import write_new,sha,log
from src.e4_active_scope import PLAN
from src.e4_governance import source_key
from scripts.build_e4_temporal_release import cache_index,read_cache

OUT=ROOT/'outputs/data_audits/v060_scene_point_supervision_contract'


def resolve_point(author_frame,media_sha,reviews):
    """Do not erase user corrections or promote an unbound correction to gold."""
    if any(x.get('video_sha256') and x['video_sha256']!=media_sha for x in reviews):
        return dict(status='review_media_hash_conflict',point_frame=None)
    corrected={int(x['actual_impact_frame']) for x in reviews}
    if len(corrected)>1:
        return dict(status='multiple_review_points_require_adjudication',point_frame=None,
                    review_frame_range=[min(corrected),max(corrected)])
    if corrected and next(iter(corrected))!=author_frame:
        point=next(iter(corrected))
        if not any(x.get('video_sha256')==media_sha for x in reviews):
            return dict(status='different_review_point_without_media_binding',point_frame=None,review_frame=point)
        return dict(status='accepted_point',point_frame=point,provenance='user_verified_point_bound_to_media_sha')
    return dict(status='accepted_point',point_frame=author_frame,provenance='public_author_impact_point')


def main():
    if not(OUT/'artifact_identity.json').is_file():raise RuntimeError('Reserve audit first')
    if (OUT/'summary.json').exists():raise FileExistsError('Completed audit is immutable')
    metadata_path=ROOT/'data_raw/accident/public_selected/metadata-real.csv'
    metadata={Path(x['path']).stem:x for x in csv.DictReader(metadata_path.open(encoding='utf-8'))}
    reviewed=json.loads((ROOT/'data/reviews/b2_pair_visual_review_batch_v1.json').read_text(encoding='utf-8'))['decisions']
    reviews=defaultdict(list)
    for row in reviewed:
        if row.get('status')=='verified_positive':reviews[row.get('raw_video_id') or row['video']].append(row)
    roles={role:json.loads((PLAN/(role+'.json')).read_text(encoding='utf-8'))['videos'] for role in ['training','validation']}
    protected=json.loads((PLAN/'new_test.json').read_text(encoding='utf-8'))['videos']
    protected+=json.loads((ROOT/'outputs/final_evaluation/v033_locked_final_results/locked_manifests/unique_eval_videos_manifest.json').read_text(encoding='utf-8'))['videos']
    train_keys={source_key(x) for x in roles['training']};val_keys={source_key(x) for x in roles['validation']};test_keys={source_key(x) for x in protected}
    assert not(train_keys&val_keys or (train_keys|val_keys)&test_keys)
    index=cache_index();records=[];counts=Counter();source_hashes={};n=0
    for role,items in roles.items():
        for item in items:
            n+=1;vid=item['video_id'];record=dict(video_id=vid,role=role,source=list(source_key(item)),
                camera_independence='provisional_by_source; physical camera/site independence not certified',
                declared_media_sha256=item['media_sha256'],media_path=item['rel_path'])
            media=ROOT/item['rel_path'];actual_sha=sha(media)
            if actual_sha!=item['media_sha256']:raise ValueError('Media bytes changed '+vid)
            source_hashes[item['rel_path']]=actual_sha
            if item['dataset']=='CADP':
                record.update(status='excluded_from_point_contract_interval_timing_not_certified',label_scope='historical interval retained elsewhere; do not invent source seconds')
            else:
                cache=index[vid];rows=read_cache(cache);pts=[x['timestamp_s'] for x in rows]
                assert rows and [x['frame_index'] for x in rows]==list(range(len(rows))) and all(b>a for a,b in zip(pts,pts[1:]))
                record.update(cache_path=cache.relative_to(ROOT).as_posix(),cache_sha256=sha(cache),decoded_cache_frames=len(rows),
                    declared_frames=item.get('frames'),cache_last_pts_s=pts[-1])
                if item['dataset']=='ACCIDENT':
                    public=metadata[vid];author_frame=int(public['accident_frame'])
                    if public['type'] not in ['rear-end','head-on','t-bone','sideswipe'] or not item.get('car_to_car'):
                        raise ValueError('Out-of-scope accident '+vid)
                    if author_frame!=item['accident_frame']:raise ValueError('Public point changed '+vid)
                    record.update(public_author_frame=author_frame,collision_type=public['type'],**resolve_point(author_frame,actual_sha,reviews[vid]))
                    point=record['point_frame']
                    if point is not None:
                        if not 0<=point<len(rows):record.update(status='point_outside_cache',point_frame=None)
                        else:
                            record.update(point_timestamp_s=pts[point],full_strict_post_window_available=pts[-1]+1e-8>=pts[point]+.5,
                                off_anchor_frames='unknown_not_certified_negative',spatial_pair_identity_required=False,
                                any_B2_candidate_at_anchor=bool(rows[point]['b2_details']['candidates']))
                elif item['dataset']=='TAD' and item.get('label')=='normal_traffic':
                    record.update(status='accepted_author_normal_clip',provenance='public_TAD_normal_folder',
                        label_scope='scene clip negative according to author; not human gold or pixel-level accident-region annotation',
                        negative_interval_pts_s=[pts[0],pts[-1]],declared_duration_s=item.get('duration_s'))
                else:raise ValueError('Unrecognized scene label '+vid)
            records.append(record);counts[role+'/'+record['status']]+=1
            if n%100==0:print('SCENE_POINT_SCOPE_AUDIT',n,'of870',flush=True)
    write_new(OUT/'point_scope_records.json',dict(schema='scene-point-supervision-contract-v1',records=records,
        source_media_sha256=source_hashes,metadata_sha256=sha(metadata_path),
        feature_test_reads=0,training=False,train_release=False))
    write_new(OUT/'summary.json',dict(status='SUPERVISION_SCOPE_AUDITED_NOT_A_TRAINING_RELEASE',videos_checked=len(records),counts=dict(counts),
        accepted_points=sum(x['status']=='accepted_point' for x in records),accepted_author_normal_clips=sum(x['status']=='accepted_author_normal_clip' for x in records),
        accepted_points_without_B2_candidate_at_anchor=sum(x['status']=='accepted_point' and not x['any_B2_candidate_at_anchor'] for x in records),
        source_train_val_overlap=0,development_protected_source_overlap=0,feature_test_reads=0,training=False,
        inputs=dict(public_metadata_sha256=sha(metadata_path),human_review_sha256=sha(ROOT/'data/reviews/b2_pair_visual_review_batch_v1.json')),
        labels_contract='An impact point supervises scene temporal location. It does not label a physical vehicle pair, a whole action interval, or every non-impact frame as collision-negative. Author-normal clip labels remain separate from human gold.',
        next_training_gate='Choose an explicit point-supervised loss or verify dense intervals before a presence/onset head; do not manufacture dense negatives. Use a generic public scene encoder, not historical B0 accident weights exposed to validation.',
        limitations='Physical camera/site identity is provisional. Review conflicts are held unresolved. Existing heldout C/new226 stay diagnostic and are excluded from this contract. This is a feasibility audit, not a validated learning objective or independent benchmark.'))
    log(ROOT,'v060 hoàn tất audit'+str(len(records))+' development video, SHA media/cache/PTS và nguồn0overlap: '+str(dict(counts))+'. Nhãn point scene không cần pseudo pair; ngoài anchor vẫn unknown. Chưa cấp release train/nhãn dense/test mới,0train.')
    print(json.dumps(dict(counts=counts,accepted_points=sum(x['status']=='accepted_point' for x in records)),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
