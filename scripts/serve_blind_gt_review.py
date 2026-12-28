"""Phase 3: Blind Ground-Truth-Only Review Server (No Model Predictions, No Original Impact Anchoring)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from typing import Any
from urllib.parse import urlparse

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ANNOTATION_VERSION = 'blind-gt-review-v1'
DEFAULT_SAVE_PATH = ROOT / 'data/reviews/blind_gt_review_v1.json'

DEV_SMOKE_ITEMS = [
    {
        'source_id': 'cadp_001407_clean_display20fps',
        'cohort': 'dev_smoke',
        'mp4_rel_path': 'data_samples/cadp/cadp_001407_clean_display20fps.mp4',
        'original_annotation': {'accident_frame': 96, 'accident_time_s': 4.8},
    },
    {
        'source_id': 'MVI_20011',
        'cohort': 'dev_smoke',
        'mp4_rel_path': 'data_samples/ua_detrac/MVI_20011.mp4',
        'original_annotation': {'label': 'negative'},
    },
]


def load_cohort_items(cohort: str) -> list[dict[str, Any]]:
    """Load review items for 'dev_smoke', 'independent_15', or 'reserved_50'."""
    if cohort == 'dev_smoke':
        items = DEV_SMOKE_ITEMS
    elif cohort == 'independent_15':
        man = json.loads((ROOT / 'outputs/data_audits/v027_independent_final_cohort/independent_positive_50_manifest.json').read_text(encoding='utf-8'))
        items = [
            {
                'source_id': v['video_id'],
                'cohort': 'independent_15',
                'mp4_rel_path': f"data_raw/accident/public_selected/{v['rel_path']}",
                'original_annotation': {'accident_frame': v['accident_frame'], 'accident_time_s': v['accident_time_s'], 'author_bbox_norm': v['author_bbox_norm']},
            }
            for v in man['videos']
        ]
    elif cohort == 'reserved_50':
        man = json.loads((ROOT / 'outputs/data_audits/v027_independent_final_cohort/supplementary_reserved_50_manifest.json').read_text(encoding='utf-8'))
        items = [
            {
                'source_id': v['video_id'],
                'cohort': 'reserved_50',
                'mp4_rel_path': f"data_raw/accident/public_selected/{v['rel_path']}",
                'original_annotation': {'accident_frame': v['accident_frame'], 'accident_time_s': v['accident_time_s'], 'author_bbox_norm': v['author_bbox_norm']},
            }
            for v in man['videos']
        ]
    elif cohort == 'unified_54':
        man = json.loads((ROOT / 'outputs/data_audits/v028_global_inventory_and_cohorts/blind_gt_unified_queue_54.json').read_text(encoding='utf-8'))
        items = [
            {
                'source_id': v['source_id'],
                'cohort': 'blind_unified_54',
                'mp4_rel_path': v['mp4_rel_path'],
                'original_annotation': {'hidden_cohort': v['hidden_cohort']},
            }
            for v in man['items']
        ]
    elif cohort == 'corrected_v2':
        man = json.loads((ROOT / 'outputs/data_audits/v031_collision_eligibility_correction/blind_gt_corrected_queue_v2.json').read_text(encoding='utf-8'))
        items = [
            {
                'source_id': v['source_id'],
                'cohort': 'blind_corrected_v2',
                'mp4_rel_path': v['mp4_rel_path'],
                'original_annotation': {'hidden_cohort': v['hidden_cohort']},
            }
            for v in man['items']
        ]
    elif cohort == 'unified_49':
        man = json.loads((ROOT / 'outputs/data_audits/v028_global_inventory_and_cohorts/blind_gt_unified_queue_45.json').read_text(encoding='utf-8'))
        items = [
            {
                'source_id': v['source_id'],
                'cohort': f"unified_49:{v['source']}",
                'mp4_rel_path': v.get('mp4_rel_path') or f"data_raw/tad/public_selected/{v.get('zip_member', '')}",
                'original_annotation': {'source': v['source'], 'note': 'hidden_during_blind_review'},
            }
            for v in man['items']
        ]
    else:
        raise ValueError(f'Unknown cohort: {cohort}')

    enriched = []
    for it in items:
        vp = ROOT / it['mp4_rel_path']
        fps = 25.0
        n_frames = 0
        if vp.is_file():
            cap = cv2.VideoCapture(str(vp))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
        enriched.append({**it, 'fps': round(fps, 4), 'total_frames': n_frames, 'duration_s': round(n_frames / max(1e-6, fps), 3)})
    return enriched


def sanitize_blind_queue_item(item: dict[str, Any]) -> dict[str, Any]:
    """Strip original impact annotations and any model outputs before sending to UI."""
    return {
        'source_id': item['source_id'],
        'cohort': item['cohort'],
        'video_url': f"/api/video/{item['source_id']}",
        'fps': item['fps'],
        'total_frames': item['total_frames'],
        'duration_s': item['duration_s'],
    }


def load_decisions(save_path: Path) -> dict[str, Any]:
    if save_path.is_file():
        return json.loads(save_path.read_text(encoding='utf-8'))
    return {'annotation_version': ANNOTATION_VERSION, 'updated_at': None, 'decisions': {}}


def save_decision_record(save_path: Path, item: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    store = load_decisions(save_path)
    sid = item['source_id']
    events = payload.get('events') or []
    clean_events = []
    for idx, ev in enumerate(events, start=1):
        clean_events.append({
            'event_id': f'{sid}_gt_ev_{idx:02d}',
            'corrected_impact_frame': int(ev['corrected_impact_frame']),
            'corrected_timestamp_s': round(float(ev['corrected_timestamp_s']), 4),
            'timestamp_uncertainty_s': float(ev.get('timestamp_uncertainty_s', 0.0) or 0.0),
            'optional_region_norm': ev.get('optional_region_norm'),
        })
    record = {
        'source_id': sid,
        'cohort': item['cohort'],
        'original_annotation': item['original_annotation'],
        'human_confirmed_collision': payload.get('human_confirmed_collision'),
        'events': clean_events,
        'review_status': str(payload.get('review_status', 'unreviewed')),
        'review_notes': str(payload.get('review_notes', '')),
        'annotation_version': ANNOTATION_VERSION,
        'updated_at': datetime.now(timezone.utc).isoformat(),
    }
    store['decisions'][sid] = record
    store['updated_at'] = record['updated_at']
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding='utf-8')
    return record


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Blind GT-Only Collision Review</title>
<style>
  body { font-family: system-ui, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:16px; }
  .wrap { max-width:1180px; margin:0 auto; display:grid; grid-template-columns: 2fr 1fr; gap:16px; }
  .card { background:#1e293b; border-radius:10px; padding:14px; }
  .stage { position:relative; overflow:hidden; background:#000; border-radius:8px; }
  video { width:100%; display:block; transform-origin:center center; }
  canvas { position:absolute; inset:0; width:100%; height:100%; cursor:crosshair; }
  .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; margin:8px 0; }
  button { background:#334155; color:#fff; border:0; padding:7px 12px; border-radius:6px; cursor:pointer; }
  button.primary { background:#16a34a; } button.warn { background:#dc2626; } button.unc { background:#d97706; }
  input, select, textarea { background:#0f172a; color:#e2e8f0; border:1px solid #475569; border-radius:6px; padding:6px; }
  .prog { height:8px; background:#334155; border-radius:4px; overflow:hidden; margin-bottom:10px; }
  .prog > div { height:100%; background:#38bdf8; }
</style>
</head>
<body>
<div class="prog"><div id="pbar" style="width:0%"></div></div>
<div class="wrap">
  <div class="card">
    <div class="row">
      <strong id="title">Loading...</strong>
      <span id="progressText"></span>
      <span style="margin-left:auto" id="saveBadge">Saved</span>
    </div>
    <div class="stage">
      <video id="vid" preload="metadata"></video>
      <canvas id="ov"></canvas>
    </div>
    <div id="videoErr" style="display:none;background:#7f1d1d;color:#fecaca;padding:8px 10px;border-radius:6px;margin-top:8px;font-size:13px;"></div>
    <div class="row">
      <button onclick="step(-10)">-10f</button>
      <button onclick="step(-1)">-1f</button>
      <button onclick="togglePlay()">Play/Pause</button>
      <button onclick="step(1)">+1f</button>
      <button onclick="step(10)">+10f</button>
      <button onclick="reloadVideo()">Reload Video</button>
      <label>Speed <select id="spd" onchange="vid.playbackRate=parseFloat(this.value)">
        <option value="0.25">0.25x</option><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option>
      </select></label>
      <label>Zoom <select id="zm" onchange="applyZoom(this.value)">
        <option value="1" selected>1x</option><option value="1.5">1.5x</option><option value="2">2x</option>
      </select></label>
    </div>
    <div class="row">
      <input id="scrub" type="range" min="0" max="100" value="0" style="flex:1" oninput="seekPct(this.value)"/>
      <span>Frame: <b id="fnum">0</b> | PTS: <b id="pts">0.000</b>s</span>
    </div>
  </div>
  <div class="card">
    <h3>Blind GT Annotation (No Model Outputs)</h3>
    <div class="row">
      <button onclick="prevItem()">&larr; Prev</button>
      <button onclick="nextItem()">Next &rarr;</button>
      <button onclick="resumeFirst()">Resume Unreviewed</button>
    </div>
    <div class="row">
      <button class="primary" onclick="confirmEvent(false)">1. Confirm Collision &amp; Impact (Here)</button>
      <button onclick="confirmEvent(true)">2. Add Another Collision Event</button>
      <button class="warn" onclick="markStatus('no_collision', false)">3. No Collision</button>
      <button class="unc" onclick="markStatus('uncertain', null)">4. Uncertain</button>
    </div>
    <div class="row">
      <button class="unc" onclick="markStatus('aftermath_only', false)">5. Aftermath Only / Collision Not Observed</button>
      <button class="unc" onclick="markStatus('collision_timing_uncertain', true)">6. Collision Observed / Timing Uncertain</button>
    </div>
    <div class="row">
      <label>Uncertainty (s): <input id="uncS" type="number" step="0.1" value="0.0" style="width:70px"/></label>
      <button onclick="clearBox()">Clear Manual Box</button>
    </div>
    <textarea id="notes" rows="3" style="width:100%" placeholder="Optional notes..." onchange="autosaveCurrent()"></textarea>
    <h4>Confirmed Events (<span id="evCount">0</span>)</h4>
    <div id="evList"></div>
  </div>
</div>
<script>
let queue=[], decisions={}, idx=0, manualBox=null, dragStart=null, selectedEventIdx=null, activeRenderToken=0, videoReady=false;
const vid=document.getElementById('vid'), ov=document.getElementById('ov'), ctx=ov.getContext('2d');
function cur(){ return queue[idx]; }
function curFrame(){ return Math.round((vid.currentTime||0)*(cur()?.fps||25)); }
function applyZoom(z){ vid.style.transform=`scale(${z})`; ov.style.transform=`scale(${z})`; }
function togglePlay(){ if(!videoReady) return; vid.paused?vid.play():vid.pause(); }
function syncTimeUI(){
  const t=Number.isFinite(vid.currentTime)?vid.currentTime:0;
  document.getElementById('fnum').textContent=curFrame();
  document.getElementById('pts').textContent=t.toFixed(3);
  if(vid.duration && Number.isFinite(vid.duration) && vid.duration>0){
    document.getElementById('scrub').value=String((t/vid.duration)*100);
  } else {
    document.getElementById('scrub').value='0';
  }
}
function step(df){
  if(!videoReady) return;
  vid.pause();
  const fps=cur()?.fps||25;
  const f=Math.max(0, curFrame()+df);
  vid.currentTime=Math.min(vid.duration||1e9, f/fps);
  syncTimeUI();
}
function seekPct(p){
  if(!videoReady || !vid.duration) return;
  vid.currentTime=(parseFloat(p)/100)*vid.duration;
  syncTimeUI();
}
function clearBox(){ manualBox=null; dragStart=null; drawOverlay(); }
function drawOverlay(){
  ov.width=ov.clientWidth||640; ov.height=ov.clientHeight||360;
  ctx.clearRect(0,0,ov.width,ov.height);
  const dec=cur()?decisions[cur().source_id]:null;
  const evBox=(dec && selectedEventIdx!==null && dec.events && dec.events[selectedEventIdx])?dec.events[selectedEventIdx].optional_region_norm:null;
  const boxToDraw=manualBox||evBox;
  if(boxToDraw && Array.isArray(boxToDraw) && boxToDraw.length===4){
    ctx.strokeStyle=manualBox?'#22c55e':'#38bdf8'; ctx.lineWidth=3;
    ctx.strokeRect(boxToDraw[0]*ov.width, boxToDraw[1]*ov.height, (boxToDraw[2]-boxToDraw[0])*ov.width, (boxToDraw[3]-boxToDraw[1])*ov.height);
  }
}
ov.onmousedown=e=>{ const r=ov.getBoundingClientRect(); dragStart=[(e.clientX-r.left)/r.width,(e.clientY-r.top)/r.height]; };
ov.onmouseup=e=>{
  if(!dragStart) return; const r=ov.getBoundingClientRect();
  const x2=(e.clientX-r.left)/r.width, y2=(e.clientY-r.top)/r.height;
  manualBox=[Math.min(dragStart[0],x2),Math.min(dragStart[1],y2),Math.max(dragStart[0],x2),Math.max(dragStart[1],y2)];
  dragStart=null; drawOverlay();
};
function showVideoError(msg){
  const el=document.getElementById('videoErr');
  if(!el) return;
  el.style.display='block';
  el.innerHTML=`<strong>Video Playback Error:</strong> ${msg} <button style="margin-left:8px" onclick="reloadVideo()">Reload Video</button>`;
}
function hideVideoError(){
  const el=document.getElementById('videoErr');
  if(!el) return;
  el.style.display='none';
  el.textContent='';
}
function reloadVideo(){
  const it=cur(); if(!it) return;
  hideVideoError();
  videoReady=false;
  vid.src=`${it.video_url}?t=${Date.now()}`;
  vid.load();
}
vid.onloadedmetadata=()=>{ videoReady=true; hideVideoError(); syncTimeUI(); drawOverlay(); };
vid.onloadeddata=()=>{ videoReady=true; hideVideoError(); };
vid.oncanplay=()=>{ videoReady=true; hideVideoError(); };
vid.onerror=()=>{
  videoReady=false;
  const it=cur();
  const sid=it?it.source_id:'unknown';
  const code=vid.error?vid.error.code:0;
  const names={1:'MEDIA_ERR_ABORTED',2:'MEDIA_ERR_NETWORK',3:'MEDIA_ERR_DECODE',4:'MEDIA_ERR_SRC_NOT_SUPPORTED'};
  const msg=`[${sid}] ${names[code]||'MEDIA_ERR_UNKNOWN'} (code=${code})${vid.error&&vid.error.message?': '+vid.error.message:''}`;
  showVideoError(msg);
};
vid.onseeked=()=>{ syncTimeUI(); };
vid.ontimeupdate=()=>{ syncTimeUI(); };
async function loadAll(){
  const r=await fetch('/api/queue'); const d=await r.json();
  queue=d.items; decisions=d.decisions||{}; resumeFirst();
}
function updateProgress(){
  const done=Object.values(decisions).filter(x=>x.review_status && x.review_status!=='unreviewed').length;
  document.getElementById('progressText').textContent=`Reviewed ${done}/${queue.length}`;
  document.getElementById('pbar').style.width=`${(done/Math.max(1,queue.length))*100}%`;
}
function resetTransientState(){
  activeRenderToken++;
  videoReady=false;
  hideVideoError();
  manualBox=null;
  dragStart=null;
  selectedEventIdx=null;
  vid.pause();
  document.getElementById('fnum').textContent='0';
  document.getElementById('pts').textContent='0.000';
  document.getElementById('scrub').value='0';
  document.getElementById('uncS').value='0.0';
  document.getElementById('notes').value='';
  document.getElementById('evCount').textContent='0';
  document.getElementById('evList').innerHTML='';
  drawOverlay();
}
function render(){
  const it=cur(); if(!it) return;
  resetTransientState();
  const tok=activeRenderToken;
  document.getElementById('title').textContent=`${it.source_id} (${idx+1}/${queue.length})`;
  updateProgress();
  vid.src=it.video_url;
  vid.load();
  const dec=decisions[it.source_id]||{events:[],review_status:'unreviewed',review_notes:''};
  document.getElementById('notes').value=dec.review_notes||'';
  if(dec.events && dec.events.length>0){ selectedEventIdx=0; }
  renderEvents(dec.events||[]);
  drawOverlay();
}
function selectEvent(i){
  selectedEventIdx=i;
  manualBox=null;
  const dec=cur()?decisions[cur().source_id]:null;
  if(dec && dec.events && dec.events[i]){
    const ev=dec.events[i];
    document.getElementById('uncS').value=String(ev.timestamp_uncertainty_s||0);
    if(videoReady){ vid.pause(); vid.currentTime=ev.corrected_timestamp_s||0; syncTimeUI(); }
  }
  renderEvents(dec?dec.events||[]:[]);
  drawOverlay();
}
function renderEvents(evs){
  document.getElementById('evCount').textContent=evs.length;
  document.getElementById('evList').innerHTML=evs.map((e,i)=>{
    const sel=i===selectedEventIdx?' style="background:#334155;padding:4px;border-radius:4px;"':'';
    const bTag=e.optional_region_norm?' [box]':'';
    return `<div class="row"${sel}><span style="cursor:pointer" onclick="selectEvent(${i})">#${i+1}: f=${e.corrected_impact_frame} (${e.corrected_timestamp_s}s)${bTag}</span><button onclick="delEv(${i})">x</button></div>`;
  }).join('');
}
async function postDecision(body){
  const targetId=body.source_id;
  const tok=activeRenderToken;
  document.getElementById('saveBadge').textContent='Saving...';
  const r=await fetch('/api/decision',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const saved=await r.json();
  decisions[targetId]=saved;
  updateProgress();
  if(tok===activeRenderToken && cur()?.source_id===targetId){
    document.getElementById('saveBadge').textContent='Saved';
    selectedEventIdx=(saved.events&&saved.events.length>0)?saved.events.length-1:null;
    manualBox=null;
    renderEvents(saved.events||[]);
    drawOverlay();
  }
}
function confirmEvent(append){
  const it=cur(); if(!it) return;
  if(!videoReady || vid.seeking){
    document.getElementById('saveBadge').textContent='Wait for video/seek...';
    return;
  }
  const dec=decisions[it.source_id]||{events:[]};
  const evs=append?[...(dec.events||[])]:[];
  const boxForThisEvent=manualBox? [...manualBox] : null;
  evs.push({corrected_impact_frame:curFrame(),corrected_timestamp_s:vid.currentTime||0,timestamp_uncertainty_s:parseFloat(document.getElementById('uncS').value||0),optional_region_norm:boxForThisEvent});
  manualBox=null;
  postDecision({source_id:it.source_id,human_confirmed_collision:true,review_status:'confirmed_collision',events:evs,review_notes:document.getElementById('notes').value});
}
function delEv(i){
  const it=cur(); if(!it) return;
  const dec=decisions[it.source_id]||{events:[]}; const evs=[...(dec.events||[])]; evs.splice(i,1);
  selectedEventIdx=evs.length>0?0:null;
  postDecision({source_id:it.source_id,human_confirmed_collision:evs.length>0,review_status:evs.length>0?'confirmed_collision':'unreviewed',events:evs,review_notes:document.getElementById('notes').value});
}
function markStatus(st, conf){
  const it=cur(); if(!it) return;
  manualBox=null; selectedEventIdx=null;
  postDecision({source_id:it.source_id,human_confirmed_collision:conf,review_status:st,events:[],review_notes:document.getElementById('notes').value});
}
function autosaveCurrent(){
  const it=cur(); if(!it) return;
  const dec=decisions[it.source_id]; if(!dec) return;
  postDecision({...dec, source_id:it.source_id, review_notes:document.getElementById('notes').value});
}
function prevItem(){ if(idx>0){idx--; render();} }
function nextItem(){ if(idx<queue.length-1){idx++; render();} }
function resumeFirst(){
  const f=queue.findIndex(x=>!decisions[x.source_id]||decisions[x.source_id].review_status==='unreviewed');
  idx=f>=0?f:0; render();
}
loadAll();
</script>
</body>
</html>
"""


def make_handler(items: list[dict[str, Any]], save_path: Path):
    by_id = {it['source_id']: it for it in items}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _json(self, code: int, data: Any) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            p = urlparse(self.path).path
            if p == '/':
                raw = HTML_PAGE.encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif p == '/api/queue':
                store = load_decisions(save_path)
                self._json(200, {
                    'annotation_version': ANNOTATION_VERSION,
                    'items': [sanitize_blind_queue_item(it) for it in items],
                    'decisions': store['decisions'],
                })
            elif p.startswith('/api/video/'):
                sid = p.split('/api/video/', 1)[1].split('?', 1)[0]
                it = by_id.get(sid)
                if not it:
                    self.send_error(404)
                    return
                proxy_vp = ROOT / 'outputs/data_audits/v028_global_inventory_and_cohorts/review_proxies' / f'{sid}.mp4'
                vp = proxy_vp if proxy_vp.is_file() else (ROOT / it['mp4_rel_path'])
                if not vp.is_file():
                    self.send_error(404)
                    return
                size = vp.stat().st_size
                rng = self.headers.get('Range')
                start, end = 0, size - 1
                status = 200
                if rng and rng.startswith('bytes='):
                    parts = rng[6:].split('-', 1)
                    start = int(parts[0]) if parts[0] else 0
                    end = int(parts[1]) if len(parts) > 1 and parts[1] else size - 1
                    end = min(end, size - 1)
                    if start >= size or end < start:
                        self.send_response(416)
                        self.send_header('Content-Range', f'bytes */{size}')
                        self.end_headers()
                        return
                    status = 206
                length = max(0, end - start + 1)
                self.send_response(status)
                self.send_header('Content-Type', 'video/mp4')
                self.send_header('Accept-Ranges', 'bytes')
                self.send_header('Content-Length', str(length))
                self.send_header('Cache-Control', 'no-store')
                if status == 206:
                    self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
                self.end_headers()
                try:
                    with vp.open('rb') as f:
                        f.seek(start)
                        remaining = length
                        while remaining > 0:
                            chunk = f.read(min(65536, remaining))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            p = urlparse(self.path).path
            if p == '/api/decision':
                ln = int(self.headers.get('Content-Length', '0'))
                body = json.loads(self.rfile.read(ln).decode('utf-8'))
                it = by_id.get(body.get('source_id'))
                if not it:
                    self._json(404, {'error': 'unknown source_id'})
                    return
                saved = save_decision_record(save_path, it, body)
                self._json(200, saved)
            else:
                self.send_error(404)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description='Serve Blind GT-only Review UI.')
    parser.add_argument('--cohort', choices=['dev_smoke', 'independent_15', 'reserved_50', 'unified_49', 'unified_54', 'corrected_v2'], default='corrected_v2')
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--save-path', default=str(DEFAULT_SAVE_PATH))
    args = parser.parse_args()

    items = load_cohort_items(args.cohort)
    srv = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(items, Path(args.save_path)))
    print(f'Blind GT-Only Review UI ({args.cohort}, {len(items)} videos) -> http://127.0.0.1:{args.port}/')
    srv.serve_forever()


if __name__ == '__main__':
    main()
