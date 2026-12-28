"""Comprehensive HTTP + backend verification for scripts/serve_pair_review.py."""
from __future__ import annotations

from functools import partial
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request

from scripts.serve_pair_review import DEFAULT_QUEUE, ReviewHandler


class ServePairReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.out_json = Path(self.tmpdir.name) / 'test_review_out.json'
        handler = partial(ReviewHandler, DEFAULT_QUEUE, self.out_json)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        self.port = self.server.server_port
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmpdir.cleanup()

    def _get_json(self, path: str) -> dict:
        with self.opener.open(f'http://127.0.0.1:{self.port}{path}') as resp:
            return json.loads(resp.read().decode('utf-8'))

    def _post_json(self, path: str, body: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f'http://127.0.0.1:{self.port}{path}',
            data=json.dumps(body).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        try:
            with self.opener.open(req) as resp:
                return resp.status, json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode('utf-8'))

    def test_queue_count_is_64_and_endpoints_work(self):
        state = self._get_json('/api/state')
        queue = state['queue']
        self.assertEqual(len(queue), 64)

        pos_item = next(q for q in queue if q['review_group'] == 'A_positive_pseudo_stratified')
        neg_item = next(q for q in queue if q['review_group'] == 'C_hard_and_same_source_negatives')
        self.assertIn('window_start_frame', neg_item)
        self.assertIn('window_end_frame', neg_item)

        meta_pos = self._get_json(f"/api/frame_meta?video={urllib.parse.quote(pos_item['video'])}&frame={pos_item['onset']}")
        self.assertGreaterEqual(len(meta_pos['tracks']), 2)
        self.assertIn('bbox_norm', meta_pos['tracks'][0])

        with self.opener.open(f"http://127.0.0.1:{self.port}/api/frame?video={urllib.parse.quote(pos_item['video'])}&frame={pos_item['onset']}&raw=1") as r:
            self.assertEqual(r.status, 200)
            self.assertGreater(len(r.read()), 5000)

    def test_all_four_buttons_and_validation(self):
        queue = self._get_json('/api/state')['queue']
        pos_a = next(q for q in queue if q['review_group'] == 'A_positive_pseudo_stratified' and q.get('status') == 'pseudo_label')
        pos_b = queue[1]
        neg_c = next(q for q in queue if q['review_group'] == 'C_hard_and_same_source_negatives')
        unc_d = next(q for q in queue if q['review_group'] == 'B_near_onset_and_uncertain')

        # 1. Verify Positive without 2 distinct tracks -> must fail 400
        code, err = self._post_json('/api/decision', {'video': pos_a['video'], 'status': 'verified_positive', 'track_ids': [1]})
        self.assertEqual(code, 400)
        self.assertFalse(err['ok'])

        # 2. Verify Positive with matching pseudo-label pair + adjusted impact frame (even if failure_reason sent -> must be null!)
        code, res = self._post_json('/api/decision', {
            'video': pos_a['video'],
            'status': 'verified_positive',
            'track_ids': pos_a['track_ids'],
            'actual_impact_frame': pos_a['onset'] + 1,
            'failure_reason': 'occlusion',
        })
        self.assertEqual(code, 200)
        d1 = res['decision']
        self.assertIsNone(d1['failure_reason'])
        self.assertEqual(d1['original_onset_frame'], pos_a['onset'])
        self.assertEqual(d1['actual_impact_frame'], pos_a['onset'] + 1)
        self.assertTrue(d1['impact_frame_adjusted'])
        self.assertEqual(d1['pseudo_label_comparison'], 'exact_match')
        self.assertTrue(d1['pseudo_label_match'])

        # 3. Verify Negative -> failure_reason must be null
        code, res = self._post_json('/api/decision', {
            'video': neg_c['video'],
            'status': 'verified_negative',
            'track_ids': neg_c['track_ids'],
            'failure_reason': 'no_valid_pair',
        })
        self.assertEqual(code, 200)
        self.assertIsNone(res['decision']['failure_reason'])
        self.assertEqual(res['decision']['status'], 'verified_negative')

        # 4. Uncertain without failure_reason -> must fail 400; with reason -> 200
        code, _ = self._post_json('/api/decision', {'video': unc_d['video'], 'status': 'uncertain', 'track_ids': []})
        self.assertEqual(code, 400)
        code, res = self._post_json('/api/decision', {'video': unc_d['video'], 'status': 'uncertain', 'track_ids': [], 'failure_reason': 'occlusion'})
        self.assertEqual(code, 200)
        self.assertEqual(res['decision']['failure_reason'], 'occlusion')

        # 5. Rejected without failure_reason -> must fail 400; with reason -> 200
        code, _ = self._post_json('/api/decision', {'video': pos_b['video'], 'status': 'rejected', 'track_ids': []})
        self.assertEqual(code, 400)
        code, res = self._post_json('/api/decision', {'video': pos_b['video'], 'status': 'rejected', 'track_ids': [], 'failure_reason': 'detector_failure'})
        self.assertEqual(code, 200)
        self.assertEqual(res['decision']['failure_reason'], 'detector_failure')

        # 6. Go back and edit pos_a with mismatched pair -> updates in-place, total saved stays 4
        code, res = self._post_json('/api/decision', {
            'video': pos_a['video'],
            'status': 'verified_positive',
            'track_ids': [998, 999],
            'actual_impact_frame': pos_a['onset'],
        })
        self.assertEqual(code, 200)
        self.assertEqual(res['decision']['pseudo_label_comparison'], 'pair_mismatch')
        self.assertFalse(res['decision']['pseudo_label_match'])

        saved_disk = json.loads(self.out_json.read_text(encoding='utf-8'))
        self.assertEqual(len(saved_disk['decisions']), 4)


if __name__ == '__main__':
    unittest.main()
