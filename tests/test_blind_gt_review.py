"""Phase 3 & State Isolation Regression Tests for Blind GT-Only Review UI (Dev videos only)."""
from __future__ import annotations

from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from urllib.request import ProxyHandler, Request, build_opener

from scripts.serve_blind_gt_review import (
    HTML_PAGE,
    load_cohort_items,
    load_decisions,
    make_handler,
    sanitize_blind_queue_item,
)


class BlindGtReviewTests(unittest.TestCase):
    def test_sanitize_strips_original_annotations_and_model_fields(self) -> None:
        items = load_cohort_items('dev_smoke')
        self.assertEqual(len(items), 2)
        for it in items:
            clean = sanitize_blind_queue_item(it)
            self.assertNotIn('original_annotation', clean)
            self.assertNotIn('accident_frame', clean)
            self.assertNotIn('accident_time_s', clean)
            self.assertNotIn('track_ids', clean)
            self.assertNotIn('candidate_scores', clean)

    def test_html_contains_strict_state_isolation_guards(self) -> None:
        # Verify critical state-isolation mechanisms exist in served JS
        self.assertIn('function resetTransientState()', HTML_PAGE)
        self.assertIn('activeRenderToken++', HTML_PAGE)
        self.assertIn('const targetId=body.source_id;', HTML_PAGE)
        self.assertIn('decisions[targetId]=saved;', HTML_PAGE)
        self.assertIn('if(tok===activeRenderToken && cur()?.source_id===targetId)', HTML_PAGE)
        self.assertIn('if(!videoReady || vid.seeking)', HTML_PAGE)
        self.assertIn("document.getElementById('scrub').value='0';", HTML_PAGE)
        self.assertIn('manualBox=null;', HTML_PAGE)

    def test_http_state_isolation_multievent_negative_and_resume(self) -> None:
        items = load_cohort_items('dev_smoke')
        with tempfile.TemporaryDirectory() as td:
            save_p = Path(td) / 'blind_gt_review_v1.json'
            srv = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(items, save_p))
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            opener = build_opener(ProxyHandler({}))
            try:
                # 1. Initial queue: 2 dev videos, unreviewed
                with opener.open(f'http://127.0.0.1:{port}/api/queue') as resp:
                    qdata = json.loads(resp.read().decode('utf-8'))
                self.assertEqual(len(qdata['items']), 2)
                self.assertEqual(qdata['decisions'], {})

                # 2. Video A (positive): 2 events with distinct manual boxes
                payload_a = {
                    'source_id': 'cadp_001407_clean_display20fps',
                    'human_confirmed_collision': True,
                    'review_status': 'confirmed_collision',
                    'events': [
                        {'corrected_impact_frame': 95, 'corrected_timestamp_s': 4.75, 'timestamp_uncertainty_s': 0.1, 'optional_region_norm': [0.3, 0.4, 0.5, 0.8]},
                        {'corrected_impact_frame': 110, 'corrected_timestamp_s': 5.5, 'timestamp_uncertainty_s': 0.2, 'optional_region_norm': [0.1, 0.2, 0.3, 0.4]},
                    ],
                    'review_notes': 'two events distinct boxes',
                }
                req_a = Request(
                    f'http://127.0.0.1:{port}/api/decision',
                    data=json.dumps(payload_a).encode('utf-8'),
                    headers={'Content-Type': 'application/json'},
                    method='POST',
                )
                with opener.open(req_a) as resp:
                    saved_a = json.loads(resp.read().decode('utf-8'))
                self.assertEqual(len(saved_a['events']), 2)
                self.assertEqual(saved_a['events'][0]['optional_region_norm'], [0.3, 0.4, 0.5, 0.8])
                self.assertEqual(saved_a['events'][1]['optional_region_norm'], [0.1, 0.2, 0.3, 0.4])

                # 3. Video B (negative): verify decisions only has Video A so far, then mark Video B no_collision
                with opener.open(f'http://127.0.0.1:{port}/api/queue') as resp:
                    q2 = json.loads(resp.read().decode('utf-8'))
                self.assertNotIn('MVI_20011', q2['decisions'])

                payload_b = {
                    'source_id': 'MVI_20011',
                    'human_confirmed_collision': False,
                    'review_status': 'no_collision',
                    'events': [],
                    'review_notes': 'normal traffic',
                }
                req_b = Request(
                    f'http://127.0.0.1:{port}/api/decision',
                    data=json.dumps(payload_b).encode('utf-8'),
                    headers={'Content-Type': 'application/json'},
                    method='POST',
                )
                with opener.open(req_b) as resp:
                    saved_b = json.loads(resp.read().decode('utf-8'))
                self.assertEqual(saved_b['events'], [])
                self.assertEqual(saved_b['review_status'], 'no_collision')

                # 4. Reload /api/queue: both A and B restored accurately without cross-contamination
                with opener.open(f'http://127.0.0.1:{port}/api/queue') as resp:
                    q3 = json.loads(resp.read().decode('utf-8'))
                self.assertEqual(len(q3['decisions']['cadp_001407_clean_display20fps']['events']), 2)
                self.assertEqual(len(q3['decisions']['MVI_20011']['events']), 0)

                # 5. Range 206 streaming on dev MP4
                vreq = Request(f'http://127.0.0.1:{port}/api/video/cadp_001407_clean_display20fps', headers={'Range': 'bytes=0-1023'})
                with opener.open(vreq) as vresp:
                    self.assertEqual(vresp.status, 206)
                    self.assertEqual(len(vresp.read()), 1024)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_real_js_dom_state_isolation_with_node(self) -> None:
        node = shutil.which('node')
        if not node:
            self.skipTest('node not available')
        script_m = re.search(r'<script>(.*?)</script>', HTML_PAGE, re.S)
        self.assertIsNotNone(script_m)
        ui_js = script_m.group(1)

        items = load_cohort_items('dev_smoke')
        with tempfile.TemporaryDirectory() as td:
            save_p = Path(td) / 'blind_gt_review_v1.json'
            srv = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(items, save_p))
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                harness = f"""
const assert = require('assert');
const BASE = 'http://127.0.0.1:{port}';
let strokeRects = [];
const mockCtx = {{
  clearRect: () => {{ strokeRects = []; }},
  strokeRect: (x,y,w,h) => {{ strokeRects.push([x,y,w,h]); }},
}};
const els = {{}};
for (const id of ['title','progressText','pbar','saveBadge','vid','ov','spd','zm','scrub','fnum','pts','uncS','notes','evCount','evList']) {{
  els[id] = {{ id, textContent:'', innerHTML:'', value:'', style:{{}}, clientWidth:640, clientHeight:360,
    getBoundingClientRect: () => ({{left:0, top:0, width:640, height:360}}),
    getContext: () => mockCtx,
    pause: function() {{ this.paused = true; }},
    play: function() {{ this.paused = false; }},
    load: function() {{}},
    paused: true, currentTime: 0, duration: 10, seeking: false
  }};
}}
global.document = {{ getElementById: (id) => els[id] }};
const _origFetch = global.fetch;
global.fetch = (url, opts) => _origFetch(BASE + url, opts);
{ui_js}
(async () => {{
  await new Promise(r => setTimeout(r, 150));
  assert.strictEqual(cur().source_id, 'cadp_001407_clean_display20fps');
  els.vid.onloadedmetadata();
  step(10);
  assert.strictEqual(els.fnum.textContent, 10);
  // Draw box 1 & confirm
  els.ov.onmousedown({{clientX: 64, clientY: 36}});
  els.ov.onmouseup({{clientX: 192, clientY: 144}});
  assert.strictEqual(strokeRects.length, 1);
  confirmEvent(false);
  await new Promise(r => setTimeout(r, 80));
  assert.strictEqual(els.evCount.textContent, 1);
  assert.strictEqual(manualBox, null);

  // Switch to Video B (unreviewed): canvas, events, frame/pts, scrub MUST reset immediately
  nextItem();
  assert.strictEqual(cur().source_id, 'MVI_20011');
  assert.strictEqual(Number(els.evCount.textContent), 0);
  assert.strictEqual(els.evList.innerHTML, '');
  assert.strictEqual(Number(els.fnum.textContent), 0);
  assert.strictEqual(els.pts.textContent, '0.000');
  assert.strictEqual(els.scrub.value, '0');
  assert.strictEqual(strokeRects.length, 0);

  // Back to Video A: restores saved event & box, then test async race on fast Next
  prevItem();
  els.vid.onloadedmetadata();
  assert.strictEqual(Number(els.evCount.textContent), 1);
  assert.strictEqual(strokeRects.length, 1);
  step(10);
  els.ov.onmousedown({{clientX: 320, clientY: 180}});
  els.ov.onmouseup({{clientX: 448, clientY: 288}});
  confirmEvent(true);
  nextItem(); // Immediately switch BEFORE async save finishes!
  await new Promise(r => setTimeout(r, 100));
  assert.strictEqual(cur().source_id, 'MVI_20011');
  assert.strictEqual(Number(els.evCount.textContent), 0);
  assert.strictEqual(strokeRects.length, 0);
  assert.strictEqual(decisions['cadp_001407_clean_display20fps'].events.length, 2);

  // Mark Video B negative, reload, verify persistence
  markStatus('no_collision', false);
  await new Promise(r => setTimeout(r, 80));
  await loadAll();
  assert.strictEqual(decisions['MVI_20011'].review_status, 'no_collision');
  assert.strictEqual(decisions['cadp_001407_clean_display20fps'].events.length, 2);
  console.log('NODE_JS_UI_ISOLATION_PASSED');
}})().catch(e => {{ console.error(e); process.exit(1); }});
"""
                hp = Path(td) / 'ui_test.js'
                hp.write_text(harness, encoding='utf-8')
                res = subprocess.run([node, str(hp)], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, msg=f'STDERR: {res.stderr}\nSTDOUT: {res.stdout}')
                self.assertIn('NODE_JS_UI_ISOLATION_PASSED', res.stdout)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == '__main__':
    unittest.main()
