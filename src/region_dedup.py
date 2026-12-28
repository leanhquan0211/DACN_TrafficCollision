"""Causal suppression of repeated region edges from a frozen detection replay."""
from src.region_events import iou


def overlapping_tracks(box, tracks, minimum):
    return {key for key,bbox in tracks.items() if iou(box,bbox)>=minimum}


def suppress_region_edges(edges, tracks_by_frame, policy, use_tracks):
    """Return unchanged representative edges and a trace of every edge decision."""
    groups, decisions = [], []
    spatial = policy['spatial']
    track = policy['track']
    for edge in edges:
        frame = edge['frame_index']
        box = edge['box_norm']
        ids = overlapping_tracks(box,tracks_by_frame[frame],track['min_box_iou'])
        selected = None
        for group in reversed(groups):
            root, last, last_ids = group
            age = edge['timestamp_s']-last['timestamp_s']
            if age>max(spatial['max_gap_s'],track['max_gap_s']):
                continue
            first_iou = iou(box,root['box_norm'])
            latest_iou = iou(box,last['box_norm'])
            conflicting = bool(ids and last_ids and ids.isdisjoint(last_ids))
            if not conflicting and age<=spatial['max_gap_s'] and min(first_iou,latest_iou)>=spatial['min_iou']:
                selected = group,'same_spatial_region',None,None
            elif use_tracks and 0<age<=track['max_gap_s'] and ids==last_ids and len(ids)==1:
                track_id = next(iter(ids))
                boxes = [row.get(track_id) for row in tracks_by_frame[last['frame_index']:frame+1]]
                if all(b is not None for b in boxes):
                    continuity = min(iou(a,b) for a,b in zip(boxes,boxes[1:]))
                    if continuity>=track['min_step_iou']:
                        selected = group,'continuous_vehicle_track',track_id,continuity
            if selected:
                break
        if selected:
            group,reason,matched_track,continuity = selected
            decisions.append(dict(edge,action='suppress',reason=reason,track_ids=sorted(ids),
                                  representative_region=group[0]['region_id'],reference_region=group[1]['region_id'],
                                  reference_frame=group[1]['frame_index'],anchor_iou=first_iou,
                                  reference_iou=latest_iou,reference_gap_seconds=age,
                                  matched_track=matched_track,min_track_step_iou=continuity))
            group[1:] = [edge,ids]
        else:
            groups.append([edge,edge,ids])
            decisions.append(dict(edge,action='keep',reason='no_supported_link',track_ids=sorted(ids)))
    return [g[0] for g in groups],decisions
