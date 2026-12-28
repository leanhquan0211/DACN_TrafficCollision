"""Audit read-only v008–v010 trên cache đã khóa, xuất số đếm chẩn đoán."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_development_batch import read
from scripts.inventory_temporal_sources import group
from scripts.run_collision_mvp import write_json
from scripts.score_expanded_development import csv_rows, scene_edges
from scripts.train_b0 import iou
from src.data_preparation import sha256_file
from src.expanded_event_evaluator import score_episode_window
from src.storage_paths import artifact_path, output_path
from src.temporal_verifiers import CausalWindows


def table(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def motion_windows(rows, ident, length):
    windows = CausalWindows(length)
    return [windows.step({**row['b2_details'],'video_id':ident}) for row in rows]


def match_cadp(cadp, all_windows, frame_boxes):
    """Đếm mẫu CADP hình học trong đúng cache, giữ riêng khỏi release đã duyệt."""
    hits, pair_changes = [], 0
    previous = None
    for frame in range(cadp['onset'],cadp['end']+1):
        candidates = all_windows[frame]
        boxes = frame_boxes.get(frame,{})
        coords = {t['track_id']:t['bbox_norm'] for t in cadp['rows'][frame]['b2_details']['tracks']}
        scores = [(min(iou(coords[a],boxes[0]),iou(coords[b],boxes[2])),a,b)
                  for a,b in product(coords,repeat=2) if a!=b] if len(boxes)==2 else []
        score,a,b = max(scores,default=(0,None,None))
        pair = tuple(sorted((a,b))) if score>=.5 else None
        window = next((w for w in candidates if tuple(w['track_ids'])==pair),None)
        pair_changes += bool(previous and pair and previous!=pair)
        previous = pair
        hits.append(dict(frame=frame,track_pair=pair,minimum_iou=score,
                         candidate=window is not None,full_8=bool(window and sum(window['observation_mask'])==8)))
    return dict(proxy_frames=sum(r['candidate'] for r in hits),full_8=sum(r['full_8'] for r in hits),
                adjacent_pair_changes=pair_changes,per_frame=hits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version',required=True)
    target = output_path(ROOT,'data_audit',parser.parse_args().version)
    root_reports = [output_path(ROOT,'shared_evaluation',f'v{n:03d}_development_batch')/'development_report.json'
                    for n in (8,9,10)]
    old,reconfirm,recent = [read(p) for p in root_reports]
    assert all(reconfirm['methods'][k]==a for k,a in old['methods'].items())
    assert all(recent['methods'][k]==a for k,a in reconfirm['methods'].items())
    policy = read(ROOT/'configs/expanded_development_v1.json')
    controls = read(ROOT/'configs/b0_s960_v1_operating_point_v1.json')
    opt = artifact_path(ROOT,controls['selection_report'])
    assert sha256_file(opt)==controls['selection_report_sha256']
    checkpoint = artifact_path(ROOT,controls['checkpoint'])
    assert sha256_file(checkpoint)==controls['checkpoint_sha256']
    release = ROOT/'data/registries/b0_normal_expanded_v1_split.csv'
    split_rows = table(release)
    split_counts = Counter(f"{r['source_dataset']}:{r['split']}" for r in split_rows)
    exact = defaultdict(set)
    groups = defaultdict(set)
    for row in split_rows:
        key = row['source_dataset'],row['source_sequence']
        exact[key].add((row['split'],int(row['source_frame'])))
        groups[(key[0],group(key[1]))].add(row['split'])
    raw_meta = ROOT/'data_raw/accident/public_selected/metadata-real.csv'
    media_metadata = {Path(row['path']).stem:row for row in table(raw_meta)}
    ann_path = ROOT/'outputs/audits/cadp_001407_clean_2/author_annotations.csv'
    annotations = defaultdict(dict)
    for row in table(ann_path):
        ident = int(row['gt_id'])
        if row['visible']=='1' and row['outside']=='0' and ident in (0,2):
            cx,cy,w,h = (float(row[k]) for k in ('cx_norm','cy_norm','w_norm','h_norm'))
            annotations[int(row['source_frame'])][ident] = [cx-w/2,cy-h/2,cx+w/2,cy+h/2]
    detail, layer = [], defaultdict(Counter)
    feature_counts = defaultdict(Counter)
    early = Counter()
    false_signals = defaultdict(Counter)
    cadp_proxy = {}
    for video in recent['videos']:
        ident, dataset = video['id'],video['dataset']
        run = output_path(ROOT,'system_evidence',video['run'])
        file = run/'signals.jsonl'
        assert sha256_file(file)==video['signal_sha256']
        receipt = read(run/'events.json')
        assert receipt['b0_checkpoint_sha256']==controls['checkpoint_sha256']
        with file.open(encoding='utf-8') as stream:
            rows = [json.loads(line) for line in stream]
        pts = [r['timestamp_s'] for r in rows]
        assert len(rows)==video['count'] and all(r['frame_index']==i for i,r in enumerate(rows))
        assert all(b>a for a,b in zip(pts,pts[1:]))
        flags = {'B0':[r['B0']['active'] for r in rows], 'B1':[r['B1']['kofn_on'] for r in rows],
                 'B2':[r['B2']['active'] for r in rows]}
        flags['Fusion OR'] = [a or b for a,b in zip(flags['B1'],flags['B2'])]
        flags['Fusion AND'] = [a and b for a,b in zip(flags['B1'],flags['B2'])]
        quiet = receipt['scene_rearm_quiet_frames']
        methods = video['methods']
        edges = {name:scene_edges(rows,raw,quiet) for name,raw in flags.items()}
        for name in flags:
            scored = score_episode_window(video,pts,flags[name],edges[name],policy)
            for field in ('alerts','matches','censored'):
                assert scored[field]==methods[name][field]
            assert [v['frame'] for v in scored['missed']]==[v['frame'] for v in methods[name]['missed']]
        windows = motion_windows(rows,ident,8)
        scope = dataset if video['label']=='negative' else 'positive'
        feature_counts[scope]['videos'] += 1
        feature_counts[scope]['frames'] += len(rows)
        feature_counts[scope]['candidate_windows'] += sum(map(len,windows))
        feature_counts[scope]['full_windows'] += sum(sum(w['observation_mask'])==8 for frame in windows for w in frame)
        feature_counts[scope]['nonempty_videos'] += bool(any(windows))
        if video['label']=='negative':
            for name in flags:
                false_signals[dataset][name+'_signal_frames'] += sum(flags[name])
                false_signals[dataset][name+'_fp_edges'] += len(edges[name])
            continue
        onset = video['onset']
        anchor = pts[onset]
        end = pts[video['end']] if video['label']=='interval' else anchor+policy['impact_detection_post_s']
        eligible = [i for i,t in enumerate(pts) if anchor<=t<=end+1e-8]
        feature_counts[scope]['windows_at_label'] += sum(len(windows[i]) for i in eligible)
        feature_counts[scope]['full_windows_at_label'] += sum(sum(w['observation_mask'])==8 for i in eligible for w in windows[i])
        info = dict(video=ident,dataset=dataset,run=video['run'],onset=onset,impact_pts=anchor,
                    match_end_frame=eligible[-1])
        for name,raw in flags.items():
            on, hit = any(raw[i] for i in eligible),bool(methods[name]['matches'])
            layer[name]['signal_at_anchor'] += raw[onset]
            layer[name]['signal_in_window'] += on
            layer[name]['tp'] += hit
            layer[name]['signal_without_new_edge'] += on and not hit
            layer[name]['no_signal'] += not on
            info[name+'_signal']=on
            info[name+'_tp']=hit
        delayed = [a for a in methods['B1']['alerts'] if a['frame']<onset and
                   any(flags['B1'][i] and i<=a['last_frame'] for i in eligible)]
        if not info['B1_tp'] and info['B1_signal']:
            assert len(delayed)==1
            prior = delayed[0]
            early[prior['classification']] += 1
            info.update(b1_prior_edge=prior['frame'],b1_prior_last=prior['last_frame'],
                        b1_prior_class=prior['classification'],
                        b1_lead_s=anchor-pts[prior['frame']],b1_on_at_impact=flags['B1'][onset])
        if dataset=='ACCIDENT v9':
            row = media_metadata[ident]
            dims = int(row['width']),int(row['height'])
            above = [b for b in rows[onset]['B0']['boxes'] if b['confidence']>controls['prediction_confidence']]
            normalized = [[v/dims[j%2] for j,v in enumerate(b['bbox_xyxy'])] for b in above]
            overlap = max((iou(box,video['author_bbox_norm']) for box in normalized),default=0)
            info.update(b0_onset_score=rows[onset]['B0']['max_confidence'], b0_onset_boxes=len(above),
                        b0_onset_iou=overlap,b0_onset_spatial='matched' if overlap>=controls['matching_iou']
                        else 'unmatched_boxes' if above else 'no_box_above_threshold')
        else:
            cadp_proxy = match_cadp(dict(video,rows=rows),windows,annotations)
        key = ('ACCIDENT' if dataset=='ACCIDENT v9' else dataset,ident)
        membership = exact[key]
        info.update(b0_exact_train_clip=any(s=='train' for s,f in membership),
                    b0_exact_train_impact=('train',onset) in membership,
                    b0_train_source_group='train' in groups[(key[0],group(ident))])
        info.update(b1_4of5_tp=bool(methods['B1 4-of-5']['matches']),
                    b1_first_tp=next((v['alert_frame'] for v in methods['B1']['matches']),None),
                    b1_4of5_first_tp=next((v['alert_frame'] for v in methods['B1 4-of-5']['matches']),None),
                    and_first_tp=next((v['alert_frame'] for v in methods['Fusion AND']['matches']),None),
                    or_prior_edge=next((a['frame'] for a in methods['Fusion OR']['alerts']
                                        if a['frame']<onset<=a['last_frame']),None))
        detail.append(info)
    leads = [r['b1_lead_s'] for r in detail if 'b1_lead_s' in r]
    audit = dict(report_sha256={p.parent.name:sha256_file(p) for p in root_reports},images_split=split_counts,
                 layers=layer,early_b1=early,lead_s=dict(min=min(leads),median=median(leads),max=max(leads)),
                 false_signals=false_signals,windows=feature_counts,cadp_proxy=cadp_proxy,
                 image_validation=read(opt)['models'][0], by_case=detail)
    target.mkdir(parents=True,exist_ok=False)
    write_json(target/'artifact_identity.json',dict(name='Phân tích nguyên nhân Event B0/B1/B2',kind='data_audit'))
    write_json(target/'audit.json',audit)
    csv_rows(target/'event_layers.csv',detail)
    print(json.dumps({k:v for k,v in audit.items() if k not in ('by_case','image_validation','cadp_proxy')},
                     ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
