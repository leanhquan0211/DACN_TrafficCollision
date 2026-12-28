"""Theo dõi vùng B0 theo PTS và sinh cảnh báo độc lập cho từng vùng."""
from dataclasses import dataclass, field
from math import hypot


def iou(a, b):
    w = max(0, min(a[2],b[2])-max(a[0],b[0]))
    h = max(0, min(a[3],b[3])-max(a[1],b[1]))
    union = area(a)+area(b)-w*h
    return w*h / union if union else 0.


def area(box):
    return (box[2]-box[0])*(box[3]-box[1])


def affinity(a,b,gap,config):
    ov = iou(a,b)
    scale = min(hypot(a[2]-a[0],a[3]-a[1]),hypot(b[2]-b[0],b[3]-b[1]))
    distance = hypot((a[0]+a[2]-b[0]-b[2])/2,(a[1]+a[3]-b[1]-b[3])/2)/scale
    if (distance > config['maximum_center_distance_in_box_diagonals'] or
            min(area(a),area(b))/max(area(a),area(b)) < config['minimum_area_ratio']):
        return None
    if ov < config['minimum_iou'] and gap > config['center_only_max_gap_s']:
        return None
    return ov, -distance


@dataclass
class Region:
    id: int
    observations: list = field(default_factory=list)
    transitions: list = field(default_factory=list)
    state: str = 'Candidate'
    onset_frame: int | None = None
    last_active_frame: int | None = None
    last_active_pts: float | None = None

    def transition(self,state,frame,pts,reason):
        self.state = state
        self.transitions.append(dict(state=state,frame=frame,timestamp_s=pts,reason=reason))

    def observe(self,frame,pts,box):
        self.observations.append(dict(frame=frame,timestamp_s=pts,**box))


class RegionEvents:
    """Một quan sát gán tối đa một vùng, mỗi vòng đời phát tối đa một cạnh."""

    def __init__(self, config, quiet_frames):
        self.config = config
        self.quiet_frames = quiet_frames
        self.live = {}
        self.regions = []
        self.edges = []
        self.suppressed = []
        self.previous_frame = -1
        self.previous_pts = None

    def step(self, frame, pts, boxes):
        if frame!=self.previous_frame+1 or (self.previous_pts is not None and pts<=self.previous_pts):
            raise ValueError('Region replay requires consecutive frames and increasing PTS')
        self.previous_frame, self.previous_pts = frame, pts
        # Trung tâm chỉ đủ để nối khi gián đoạn ngắn. Với gap dài phải có IoU.
        links = []
        for ident,region in list(self.live.items()):
            last = region.observations[-1]
            tail = region.last_active_frame if region.last_active_frame is not None else last['frame']
            if frame-tail>self.quiet_frames:
                region.transition('Resolved',frame,pts,'local_quiet_timeout')
                del self.live[ident]
                continue
            for i,box in enumerate(boxes):
                key = affinity(last['bbox_xyxy'],box['bbox_xyxy'],pts-last['timestamp_s'],self.config)
                if key is not None:
                    links.append((key,box['confidence'],-ident,-i))
        used, assigned = set(), set()
        for _,_,negative_id,negative_idx in sorted(links,reverse=True):
            ident,idx = -negative_id,-negative_idx
            if ident in assigned or idx in used:
                continue
            self.live[ident].observe(frame,pts,boxes[idx])
            assigned.add(ident)
            used.add(idx)
        for idx,box in sorted(enumerate(boxes), key=lambda item:-item[1]['confidence']):
            if idx in used:
                continue
            overlap = next((ident for ident in sorted(assigned) if iou(
                self.live[ident].observations[-1]['bbox_xyxy'],box['bbox_xyxy']) >= self.config['duplicate_iou']),None)
            if overlap is not None:
                self.suppressed.append(dict(frame=frame,region_id=overlap,**box,reason='overlap_same_frame'))
                continue
            ident = len(self.regions)+1
            region = Region(ident)
            region.transition('Candidate',frame,pts,'first_box')
            region.observe(frame,pts,box)
            self.live[ident] = region
            self.regions.append(region)
            assigned.add(ident)
        active = False
        window = self.config['confirm_window']
        for ident,region in self.live.items():
            hits = sum(r['frame']>frame-window for r in region.observations[-window:])
            if frame+1<window or hits<self.config['confirm_hits']:
                continue
            if region.state=='Candidate':
                if ident not in assigned:
                    continue
                region.onset_frame = frame
                region.transition('Confirmed',frame,pts,'local_k_of_n_with_current_box')
                self.edges.append(dict(frame_index=frame,timestamp_s=pts,region_id=ident))
            elif region.state=='Confirmed' and ident in assigned:
                region.transition('Active',frame,pts,'continued_observation')
            region.last_active_frame,region.last_active_pts = frame,pts
            active = True
        # Một frame vắng ngắn có thể giữ độ ổn định theo k-of-N, không tạo cạnh mới.
        return active

    def finish(self):
        for event in self.edges:
            region = self.regions[event['region_id']-1]
            event['last_signal_frame'] = region.last_active_frame
        # Trạng thái còn mở ở EOF được kiểm duyệt, không suy rằng va chạm đã kết thúc.
        return self.edges
