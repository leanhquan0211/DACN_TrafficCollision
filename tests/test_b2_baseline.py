"""Kiểm thử lớp bàn giao B2 cũ và phân biệt match thời gian với đúng cặp."""
import json
from pathlib import Path
import unittest

from scripts.evaluate_b2_pairs import score_pair
from scripts.run_b2_collision import FrozenB2


def observation(*pairs, score=.75):
    ids = sorted({ident for pair in pairs for ident in pair})
    return dict(candidates=[dict(track_ids=list(pair), rule_score=score, signals={'overlap': True})
                            for pair in pairs],
                tracks=[dict(track_id=i, bbox_norm=[i*.1,.2,i*.1+.08,.4]) for i in ids])


class FrozenBaselineTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1]/'configs/alert_fsm_v2.json'
        self.b2 = FrozenB2(json.loads(path.read_text(encoding='utf-8')), 2, 'fixture')

    def test_no_alert_with_no_pairs_or_low_score(self):
        for index,item in enumerate((observation(),observation((1,2),score=.25),observation())):
            signal,events = self.b2.step(index,index/2,item)
            self.assertFalse(signal['active'])
            self.assertEqual(events,[])
        self.assertEqual(self.b2.events,[])

    def test_track_loss_breaks_confirmation(self):
        for index,item in enumerate((observation((1,2)),observation(),observation((1,2)))):
            self.assertEqual(self.b2.step(index,index/2,item)[1],[])
        signal,events = self.b2.step(3,1.5,observation((1,2)))
        self.assertTrue(signal['active'])
        self.assertEqual(events[0]['frame_index'],3)

    def test_multiple_pairs_same_edge_keeps_both_exact_id_pairs(self):
        for index in range(2):
            _,events = self.b2.step(index,index/2,observation((1,2),(3,4)))
        self.assertEqual(len(events),1)
        self.assertEqual([p['track_ids'] for p in events[0]['pairs_at_trigger']],[[1,2],[3,4]])
        self.assertEqual(len(events[0]['pair_boxes_norm']),4)
        self.assertEqual(events[0]['score_kind'],'max_pair_rule_score')
        self.assertEqual(self.b2.step(2,1.,observation((3,4)))[1],[])
        self.assertEqual(self.b2.events[0]['last_signal_frame'],2)


class PairMetricTests(unittest.TestCase):
    def test_wrong_pair_does_not_consume_tp_and_same_pair_repeat_is_duplicate(self):
        alerts = [dict(frame=i,timestamp_s=i/10,classification=kind,pairs=pairs)
                  for i,(kind,pairs) in enumerate([
                      ('early',[[1,2]]), ('tp',[[1,3],[2,4]]), ('duplicate',[[2,1]]),
                      ('duplicate',[[1,2],[4,5]]), ('duplicate',[]), ('unknown',[[1,2]])])]
        marks = score_pair([1,2],alerts,lambda alert:alert['pairs'])
        self.assertEqual([m['outcome'] for m in marks],[
            'correct_pair_outside_window','in_window_wrong_pair','correct_pair_tp',
            'correct_pair_duplicate','in_window_pair_unavailable','correct_pair_outside_window'])


if __name__=='__main__':
    unittest.main()
