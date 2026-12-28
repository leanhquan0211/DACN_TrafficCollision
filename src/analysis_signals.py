"""Đọc lớp tín hiệu B2 và tái hiện máy trạng thái từ cache từng frame."""
from src.alert_fsm import AlertFSM


def motion_candidates(row, high):
    return [pair for pair in row.get('b2_details', {}).get('candidates', ())
            if pair['rule_score'] >= high]


class PairReplay:
    def __init__(self, policy):
        self.high = policy['high']
        self.fsm = AlertFSM({**policy, 'pre_frames': 0, 'post_frames': 0})

    def step(self, row):
        pairs = [dict(track_ids=p['track_ids'], score=p['rule_score'])
                 for p in row['b2_details']['candidates']]
        result = self.fsm.step('cache', row['frame_index'], pairs)
        return result['emitted'], result['states']
