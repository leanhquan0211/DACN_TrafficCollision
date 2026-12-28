"""B2-only collision proposals from observed track pairs and causal PTS history."""
from collections import deque
from itertools import combinations
from math import acos, hypot, isfinite

from src.motion_features import _iou


def geometry(first,second,aspect):
    a,b = first,second
    size = (hypot(aspect*(a[2]-a[0]),a[3]-a[1])+hypot(aspect*(b[2]-b[0]),b[3]-b[1]))/2
    relative = ((b[0]+b[2]-a[0]-a[2])*aspect/2,b[3]-a[3])
    xgap = max(0.,a[0]-b[2],b[0]-a[2])*aspect
    ygap = max(0.,a[1]-b[3],b[1]-a[3])
    gap = hypot(xgap,ygap)/size
    return relative,size,gap,_iou(a,b)


def candidate_pairs(tracks,aspect,config):
    """Geometric cover. Short track ages and opening motion do not discard pairs."""
    observed = {}
    for track in tracks:
        if not track.get('observed',True):
            continue
        box = track['bbox_norm']
        if len(box)!=4 or not (0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1):
            continue
        ident = track['track_id']
        if ident in observed:
            raise ValueError('Duplicate track ID')
        observed[ident] = track
    for a,b in combinations(sorted(observed),2):
        first,second = observed[a],observed[b]
        boxes = first['bbox_norm'],second['bbox_norm']
        # Fast axis bound avoids expensive geometry for other parts of the scene.
        dx = max(0.,boxes[0][0]-boxes[1][2],boxes[1][0]-boxes[0][2])
        dy = max(0.,boxes[0][1]-boxes[1][3],boxes[1][1]-boxes[0][3])
        if max(dx,dy)>config['candidate_absolute_distance']:
            continue
        relative,scale,gap,iou = geometry(*boxes,aspect)
        if gap<=config['candidate_gap_units']:
            yield (a,b),dict(relative=relative,scale=scale,gap=gap,iou=iou,
                             box_pair=boxes,confidence=min(first['confidence'],second['confidence']))


def evaluate_history(samples,cfg):
    """Three real observations are sufficient for two velocities; reject longer gaps."""
    if len(samples)<3:
        return 'short_history',None
    t2,p2 = samples[-1]
    step = cfg['min_velocity_step_seconds']
    middle = next((i for i in range(len(samples)-2,0,-1) if t2-samples[i][0]>=step),None)
    if middle is None:
        return 'short_history',None
    t1,p1 = samples[middle]
    first = next((i for i in range(middle-1,-1,-1) if t1-samples[i][0]>=step),None)
    if first is None:
        return 'short_history',None
    t0,p0 = samples[first]
    duplicate_iou = cfg.get('duplicate_track_iou')
    if duplicate_iou is not None and all(p['iou']>=duplicate_iou for p in (p0,p1,p2)):
        return 'duplicate_like_track_boxes',None
    scale = (p0['scale']+p1['scale']+p2['scale'])/3
    dv0 = tuple((b-a)/(t1-t0)/scale for a,b in zip(p0['relative'],p1['relative']))
    dv1 = tuple((b-a)/(t2-t1)/scale for a,b in zip(p1['relative'],p2['relative']))
    radial = [hypot(*p['relative'])/scale for p in (p0,p1,p2)]
    closing = (radial[0]-radial[1])/(t1-t0)
    after = (radial[1]-radial[2])/(t2-t1)
    change = hypot(*(b-a for a,b in zip(dv0,dv1)))
    s0,s1 = hypot(*dv0),hypot(*dv1)
    direction = acos(max(-1.,min(1.,sum(a*b for a,b in zip(dv0,dv1))/(s0*s1)))) if min(s0,s1)>=.15 else 0.
    def plausible_contact(p):
        bottoms = abs(p['relative'][1])/p['scale']<=cfg['max_contact_bottom_separation_units']
        near = p['gap']<=cfg['max_contact_gap_units'] and bottoms
        overlap = p['iou']>=cfg['min_contact_iou'] and (bottoms or not cfg.get('require_bottom_alignment'))
        return near or overlap
    contact = any(plausible_contact(p) for p in (p1,p2))
    disruption = change>=cfg['min_relative_velocity_change'] and (
        closing-after>=cfg['min_closing_drop'] or direction>=cfg['min_relative_turn_radians'])
    stats = dict(support_times=[t0,t1,t2],observations=len(samples),gap_units=p2['gap'],iou=p2['iou'],
                 relative_velocity=dv1,closing_rate=closing,closing_rate_after=after,
                 relative_velocity_change=change,relative_turn=direction,
                 relative_acceleration=change/((t2-t0)/2),min_detector_confidence=min(
                     p0['confidence'],p1['confidence'],p2['confidence']),
                 contact=contact,closing_supported=closing>=cfg['min_closing_units_per_second'],
                 disruption_supported=disruption,
                 largest_observation_gap=max(b[0]-a[0] for a,b in zip(samples,samples[1:])))
    if not contact:
        return 'no_contact_geometry',stats
    if not stats['closing_supported']:
        return 'no_prior_closing',stats
    if radial[0]-radial[1]<cfg.get('min_precontact_displacement_units',0):
        return 'small_precontact_displacement',stats
    if not disruption:
        return 'no_relative_motion_disruption',stats
    return 'accepted_motion_conflict',stats


class CollisionVerifier:
    """Independent per-pair event lifetime with a short PTS rearm gap."""
    def __init__(self,config,aspect):
        self.cfg,self.aspect = config,aspect
        self.history,self.open = {},{}
        self.pending = {}
        self.events,self.previous_pts = [],None

    def step(self,frame,pts,tracks):
        if not isfinite(pts) or (self.previous_pts is not None and pts<=self.previous_pts):
            raise ValueError('PTS must be finite and increasing')
        self.previous_pts = pts
        maximum = self.cfg['max_observation_gap_seconds']
        self.history = {k:v for k,v in self.history.items() if pts-v[-1][0]<=maximum}
        self.open = {k:v for k,v in self.open.items() if pts-v['last_signal_timestamp_s']<=self.cfg['rearm_seconds']}
        records,emitted = [],[]
        next_pending = {}
        for pair,current in candidate_pairs(tracks,self.aspect,self.cfg):
            samples = self.history.setdefault(pair,deque())
            samples.append((pts,current))
            while pts-samples[0][0]>self.cfg['history_seconds']:
                samples.popleft()
            reason,stats = evaluate_history(list(samples),self.cfg)
            if reason=='accepted_motion_conflict' and self.cfg.get('confirmation_hold_seconds'):
                first = self.pending.get(pair,pts)
                next_pending[pair] = first
                if pair not in self.open and pts-first<self.cfg['confirmation_hold_seconds']-1e-8:
                    reason = 'confirmation_pending'
            row = dict(track_ids=list(pair),reason=reason,features=stats,
                       age_s=pts-samples[0][0],observation_count=len(samples),
                       current_iou=current['iou'],current_gap=current['gap'])
            records.append(row)
            if reason!='accepted_motion_conflict':
                continue
            if pair not in self.open:
                boxes = current['box_pair']
                bounds = [min(a,b) if j<2 else max(a,b) for j,(a,b) in enumerate(zip(*boxes))]
                # Index of evidence strength. It is deliberately not calibrated as a probability.
                score = (1.+min(1.,stats['closing_rate']/(2*self.cfg['min_closing_units_per_second']))
                           +min(1.,stats['relative_velocity_change']/(2*self.cfg['min_relative_velocity_change'])))/3
                event = dict(id=len(self.events)+1,track_ids=list(pair),frame_index=frame,timestamp_s=pts,
                             event_region_norm=bounds,pair_boxes_norm=boxes,score=score,
                             score_kind='motion_evidence_index',reason=reason,features=stats)
                self.events.append(event)
                self.open[pair] = event
                emitted.append(event)
            self.open[pair].update(last_signal_frame=frame,last_signal_timestamp_s=pts)
        self.pending = next_pending
        return records,emitted
