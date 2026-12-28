"""Tái tính tín hiệu causal từ điểm B0 và track B2 đã lưu."""
from collections import deque

from scripts.evaluate_development_batch import history_branch
from scripts.score_expanded_development import scene_edges
from src.b0_diagnostics import CausalScoreFilter
from src.development_reconfirmation import renew_scene_edges
from src.motion_features import MotionFeatures


def image_trial(rows, settings, quiet, temporal, base_threshold):
    kind, threshold = settings['kind'], settings['on']
    enter = CausalScoreFilter(threshold, settings.get('k', temporal['k']), temporal['n'], temporal['ema_alpha'])
    low = CausalScoreFilter(settings.get('off', threshold), settings.get('k', temporal['k']),
                            temporal['n'], temporal['ema_alpha'])
    field = 'b0_on' if kind=='raw' else 'ema_on' if kind=='ema' else 'kofn_on'
    flags, points = [], []
    active = strong_before = False
    for i, row in enumerate(rows):
        score = row['B0']['max_confidence']
        strong = enter.step(i, score)[field]
        weak = low.step(i, score)[field]
        if kind == 'reconfirm':
            active = row['B1']['kofn_on']
            if active and strong and not strong_before and score > base_threshold:
                points.append(i)
            strong_before = strong
        else:
            active = strong or (active and weak)
        flags.append(active)
    edges = scene_edges(rows, flags, quiet)
    return flags, renew_scene_edges(rows, flags, edges, points, quiet) if points else edges


def replay_motion(rows, report, settings):
    """PTS dùng lại ngưỡng 25 FPS; lead-contact yêu cầu thấy tiếp cận trước khi hộp chồng."""
    feature = MotionFeatures({**report['b2_config'], 'reference_fps':settings['nominal_fps']})
    timed, contact = [], []
    approach_at = {}
    for i, row in enumerate(rows):
        ts, source = row['timestamp_s'], row['b2_details']
        timed.append({**row, 'b2_details':feature.step(i, source['tracks'], ts)})
        for ident in [t['track_id'] for t in source['tracks'] if t['track_age']==1]:
            approach_at = {k:v for k,v in approach_at.items() if ident not in k}
        eligible = []
        for pair in source['candidates']:
            key = tuple(pair['track_ids'])
            signal = pair['signals']
            previous = approach_at.get(key)
            if (previous is not None and ts-previous <= settings['history_s']+1e-8 and signal['overlap']
                    and (signal['speed_change'] or signal['direction_change'])):
                eligible.append(pair)
            if signal['approaching']:
                approach_at[key] = ts
        contact.append({**row, 'b2_details':{**source, 'candidates':eligible}})
    replayed = {}
    for name, cached, age in [('B2 PTS', timed, 0), ('B2 PTS history', timed, settings['history_s']),
                              ('B2 lead-contact', contact, settings['history_s'])]:
        trace = []
        flags, _ = history_branch(cached, report['b2_fsm'], age, trace=trace)
        replayed[name] = (flags, trace, cached)
    return replayed


def intersection(a, b):
    return (min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1]))


def match_region(regions, tracks, active_pairs, frame):
    """Một vùng phải chứa trung điểm và cắt cả hai hộp của đúng cặp cùng lúc."""
    local_tracking = False
    for region in regions:
        bbox = region['bbox_norm']
        available = {}
        for track in tracks:
            if (track['track_age']>=max(2, frame-region['frame']+1) and intersection(bbox, track['bbox_norm'])):
                available[track['track_id']] = track
        local_tracking |= len(available)>=2
        for pair in active_pairs:
            a,b = pair['track_ids']
            if a not in available or b not in available:
                continue
            x,y = (sum(available[k]['bbox_norm'][i] for k in (a,b) for i in (axis, axis+2))/4
                   for axis in (0,1))
            if bbox[0]<=x<=bbox[2] and bbox[1]<=y<=bbox[3]:
                return dict(status='confirmed', region=region, track_ids=[a,b], motion_score=pair['score'],
                            track_boxes=[available[k]['bbox_norm'] for k in (a,b)])
    status = 'unconfirmed_local_tracks' if local_tracking else 'tracking_insufficient' if regions else 'region_missing'
    return dict(status=status, region=regions[0] if regions else None)


def spatial_trial(rows, primary, motion_trace, motion_rows, dimensions, threshold, support_s, quiet, primary_edges):
    recent = deque()
    evidence, confirmations = [], []
    for i, row in enumerate(rows):
        ts = row['timestamp_s']
        while recent and ts-recent[0][0] > support_s+1e-8:
            recent.popleft()
        boxes = [dict(frame=i, confidence=b['confidence'],
                      bbox_norm=[v/dimensions[j%2] for j,v in enumerate(b['bbox_xyxy'])])
                 for b in row['B0']['boxes'] if b['confidence']>threshold]
        if boxes:
            recent.append((ts, boxes))
        found = match_region([b for _,items in reversed(recent) for b in items],
                             motion_rows[i]['b2_details']['tracks'], motion_trace[i]['active_pairs'], i)
        evidence.append(found)
        if primary[i] and found['status']=='confirmed' and any(
                p['track_ids']==found['track_ids'] for p in motion_trace[i]['emitted']):
            confirmations.append(i)
    additive = renew_scene_edges(rows, primary, primary_edges, confirmations, quiet)
    strict = [on and d['status']!='unconfirmed_local_tracks' for on,d in zip(primary,evidence,strict=True)]
    return [(primary,additive),(strict,scene_edges(rows,strict,quiet))], evidence
