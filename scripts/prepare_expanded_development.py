"""Khóa danh sách development từ các manifest sẵn có và đối chiếu nhãn impact với PTS."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_accident_public import check_timestamps
from scripts.evaluate_development_batch import read
from scripts.inspect_temporal_pilot import METADATA_SHA256, source_is_development_eligible
from scripts.inventory_temporal_sources import group
from scripts.run_collision_mvp import write_json
from src.data_preparation import sha256_file
from src.storage_paths import artifact_path, output_path

SPEC = ('id','dataset','path','sha256','count','label','label_source','role',
        'verified_fps','event_id','onset','end')


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def verify_impact(row, source, receipt):
    if not receipt or receipt['size_bytes'] != source.stat().st_size or sha256_file(source) != receipt['sha256']:
        raise ValueError('receipt_mismatch')
    box = [float(row[key]) for key in ('x1', 'y1', 'x2', 'y2')]
    if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError('invalid_author_bbox')
    probe = subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
                            'frame=best_effort_timestamp_time:stream=width,height:format=duration',
                            '-of','json',str(source)], check=True, capture_output=True, text=True, timeout=30)
    data = json.loads(probe.stdout)
    points = [float(item['best_effort_timestamp_time']) for item in data['frames']]
    frame = int(row['accident_frame'])
    matched = check_timestamps(points, frame, float(row['accident_time']))
    stream = data['streams'][0]
    if not matched['pts_mapping_verified'] or (stream['width'],stream['height']) != (int(row['width']),int(row['height'])):
        raise ValueError('impact_pts_or_dimensions_mismatch')
    return dict(count=len(points), onset=frame, end=None, author_bbox_norm=box,
                impact_pts_s=points[frame]-points[0], author_impact_s=float(row['accident_time']),
                first_pts_s=points[0], last_pts_s=points[-1], metadata_frame_count=int(row['no_frames']),
                label_source='ACCIDENT v9 author impact frame and time verified against ffprobe PTS')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True)
    args = parser.parse_args()
    target = output_path(ROOT,'data_audit',args.version)
    target.mkdir(parents=True, exist_ok=False)
    raw = ROOT/'data_raw/accident/public_selected'
    metadata = raw/'metadata-real.csv'
    if sha256_file(metadata) != METADATA_SHA256:
        raise ValueError('ACCIDENT metadata khác fingerprint v9.')
    rows = {Path(r['path']).stem:r for r in table(metadata)}
    receipts = read(raw/'download_receipts.json')
    protected = {group(name) for name, row in rows.items() if not source_is_development_eligible(row)}
    b0_splits = defaultdict(set)
    used = sorted((ROOT/'data/registries').glob('b0_*_split.csv'))
    b0_protected_tad = set()
    for path in used:
        for row in table(path):
            if row['source_dataset']=='ACCIDENT':
                b0_splits[group(row['source_sequence'])].add(row['split'])
            elif row['source_dataset']=='TAD' and row['split'] != 'train':
                b0_protected_tad.add(row['source_sequence'])
    holdouts = sorted((ROOT/'data/registries').glob('*holdout.json'))
    protected_tad = {r['sequence'] for p in holdouts for r in read(p).get('clips',[])}
    old = output_path(ROOT,'shared_evaluation','v005_development_batch')/'development_report.json'
    base = read(old)['videos']
    videos = [{k:v[k] for k in SPEC if k in v} | {'role':v['role'], 'historical_development':True,
               'b0_train_overlap':'possible_or_known'} for v in base]
    checks, groups = [], defaultdict(list)
    hashes = {v['sha256'] for v in videos}
    for path in sorted((raw/'real_videos').glob('*.mp4')):
        name = path.stem
        row, source_group = rows.get(name), group(name)
        item = dict(dataset='ACCIDENT v9', id=name, source_group=source_group)
        if row is None or not source_is_development_eligible(row):
            item['decision'] = 'prior_consumed_development' if any(v['id']==name for v in videos) else 'author_split_protected_or_missing'
        elif source_group in protected or b0_splits[source_group] - {'train'}:
            item['decision'] = 'group_intersects_heldout'
        else:
            groups[source_group].append((row,path,item))
            continue
        checks.append(item)

    def select(entries):
        for row, path, item in entries:
            try:
                result = verify_impact(row,path,receipts.get(row['path']))
            except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                item.update(decision='impact_review_failed', reason=str(exc))
                continue
            item['decision'] = 'candidate'
            spec = dict(id=path.stem, dataset='ACCIDENT v9', path=path.relative_to(ROOT).as_posix(),
                        sha256=receipts[row['path']]['sha256'], label='point',
                        role='author_train_development', source_group=item['source_group'],
                        b0_train_overlap='train' in b0_splits[item['source_group']],
                        event_id='ACCIDENT:'+item['source_group']+':impact', **result)
            return spec, [e[2] for e in entries]
        return None, [e[2] for e in entries]

    with ThreadPoolExecutor(max_workers=3) as pool:
        for spec, items in pool.map(select, groups.values()):
            for item in items:
                if item.get('decision')=='candidate':
                    item['decision'] = 'same_sha' if spec['sha256'] in hashes else 'included'
                item.setdefault('decision','same_source_group')
            if spec and spec['sha256'] not in hashes:
                hashes.add(spec['sha256'])
                videos.append(spec)
            checks.extend(items)

    normal_paths = [artifact_path(ROOT,'outputs/audits/'+p+'/normal_manifest.json')
                    for p in ('b0_normal_expansion_v1','b0_hard_negative_sources_v1')]
    tad = {r['sequence']:r for p in normal_paths for r in read(p)['clips']}
    train_normal = ROOT/'data_raw/tad/public_selected/TAD-benchmark/train/normal'
    for path in sorted(train_normal.glob('*.mp4')):
        name, row = path.stem, tad.get(path.stem)
        item = dict(dataset='TAD', id=name)
        if any(v['id']==name for v in videos):
            item['decision'] = 'prior_consumed_development'
        elif name in protected_tad or name in b0_protected_tad:
            item['decision'] = 'project_heldout'
        elif not row or row.get('label_origin')!='author_normal_folder_clip_label':
            item['decision'] = 'no_pinned_train_normal_record'
        elif row['video_sha256'] in hashes:
            item['decision'] = 'same_sha'
        elif sha256_file(path) != row['video_sha256']:
            item['decision'] = 'receipt_mismatch'
        else:
            item['decision'] = 'included'
            hashes.add(row['video_sha256'])
            videos.append(dict(id=name, dataset='TAD', path=path.relative_to(ROOT).as_posix(),
                               sha256=row['video_sha256'], count=row['decoded_frames'], label='negative',
                               label_source=row['label_origin'], role='author_train_normal_development',
                               b0_train_overlap='possible'))
        checks.append(item)
    for path in sorted((train_normal.parent.parent/'test'/'normal').glob('*.mp4')):
        checks.append(dict(dataset='TAD',id=path.stem,decision='author_test_protected'))
    for row in table(ROOT/'data/manifest.csv'):
        dataset = row['source_dataset']
        if dataset=='STTAD':
            checks.append(dict(dataset=dataset,id=row['video_id'],decision='partial_spatial_annotations_no_impact_or_interval'))
        if dataset=='CADP' and row['asset_role']!='clean_video':
            checks.append(dict(dataset=dataset,id=row['video_id'],decision='same_event_derived_asset'))
    policy = ROOT/'configs/expanded_development_v1.json'
    files = [metadata, raw/'download_receipts.json', old, policy, *normal_paths, *used, *holdouts]
    manifest = dict(scope='development only', config=policy.relative_to(ROOT).as_posix(),
                    files=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha256_file(p)) for p in files],
                    videos=videos, decisions=checks)
    write_json(target/'artifact_identity.json', dict(name='Manifest development mở rộng', kind='data_audit'))
    write_json(target/'manifest.json', manifest)
    print('Videos',len(videos),sum(v['count'] for v in videos),Counter((v['dataset'],v['label']) for v in videos))
    print('Decisions',Counter((v['dataset'],v['decision']) for v in checks))


if __name__=='__main__':
    main()
