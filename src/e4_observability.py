"""Opt-in candidate rejection evidence without changing frozen B2 decisions."""
from __future__ import annotations

import itertools
import math
from collections import Counter
from src.motion_features import MotionFeatures, _iou


class ObservableMotionFeatures(MotionFeatures):
    def step(self, frame, observations, timestamp_s=None):
        details=super().step(frame, observations, timestamp_s)
        tracks=details['tracks'];cfg=self.cfg;roi=cfg['roi_normalized_xyxy']
        eligible=[t for t in tracks if t['track_age']>=cfg['min_track_age'] and
                  roi[0]<=t['center_norm'][0]<=roi[2] and roi[1]<=t['center_norm'][1]<=roi[3]]
        eligible.sort(key=lambda t:(-t['confidence'],t['track_id']))
        selected={t['track_id'] for t in eligible[:cfg['max_tracks_for_pairs']]}
        accepted={tuple(c['track_ids']) for c in details['candidates']}
        rejected=[];counts=Counter();limit=cfg.get('rejection_detail_limit')
        for a,b in itertools.combinations(tracks,2):
            ids=sorted([a['track_id'],b['track_id']]);reason=None
            dx=b['center_norm'][0]-a['center_norm'][0];dy=b['center_norm'][1]-a['center_norm'][1]
            distance=math.hypot(dx,dy);overlap=_iou(a['bbox_norm'],b['bbox_norm'])
            valid=a['velocity_valid'] and b['velocity_valid'] and distance>1e-9
            approach=-(dx*(b['vx_per_frame']-a['vx_per_frame'])+dy*(b['vy_per_frame']-a['vy_per_frame']))/distance if valid else None
            if min(a['track_age'],b['track_age'])<cfg['min_track_age']: reason='track_age'
            elif any(not(roi[0]<=t['center_norm'][0]<=roi[2] and roi[1]<=t['center_norm'][1]<=roi[3]) for t in [a,b]):reason='outside_roi'
            elif any(i not in selected for i in ids):reason='track_cap'
            elif distance>cfg['max_normalized_distance'] and not(cfg.get('overlap_bypasses_distance',False) and overlap>0):reason='distance'
            elif not((approach is not None and approach>=cfg['min_approach_per_frame']) or overlap>0):reason='no_approach_or_overlap'
            elif tuple(ids) not in accepted:reason='candidate_cap'
            if reason:
                counts[reason]+=1
                if limit is None or len(rejected)<limit:
                    rejected.append(dict(track_ids=ids,reason=reason,distance_norm=distance,
                        iou=overlap,approach_per_frame=approach,track_ages=[a['track_age'],b['track_age']]))
        details['pair_rejections']=rejected
        details['pair_rejection_schema']='e4-observability-v1'
        if limit is not None:
            details['pair_rejection_counts']=dict(counts)
            details['pair_rejections_truncated']=sum(counts.values())-len(rejected)
        return details
