"""Lightweight batch visual review UI for positive and negative vehicle-pair labeling."""
from __future__ import annotations

import argparse
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_QUEUE = ROOT / 'outputs/data_audits/v021_pair_temporal_pilot_ready/centralized_review_queue.json'
DEFAULT_OUTPUT = ROOT / 'data/reviews/b2_pair_visual_review_batch_v1.json'

VALID_STATUSES = {'verified_positive', 'verified_negative', 'uncertain', 'rejected', 'verified'}

HTML_PAGE = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>Batch Pair Visual Review · DACN TrafficCollision</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }
  header { padding: 10px 18px; background: #1e293b; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; border-bottom: 1px solid #334155; }
  select, input, button { padding: 6px 10px; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #e2e8f0; font-size: 13px; }
  button { cursor: pointer; background: #2563eb; border-color: #2563eb; font-weight: 600; }
  button:hover { filter: brightness(1.1); }
  button.ok { background: #16a34a; border-color: #16a34a; }
  button.neg { background: #0284c7; border-color: #0284c7; }
  button.warn { background: #d97706; border-color: #d97706; }
  button.bad { background: #dc2626; border-color: #dc2626; }
  button.ghost { background: #334155; border-color: #475569; }
  button.active-zoom { background: #2563eb; border-color: #60a5fa; }
  main { padding: 14px 18px; max-width: 1520px; margin: 0 auto; }
  .meta { display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 8px; font-size: 13px; color: #cbd5e1; align-items: center; }
  .progress-wrap { width: 100%; height: 6px; background: #334155; border-radius: 4px; overflow: hidden; margin-bottom: 10px; }
  .progress-bar { height: 100%; background: #22c55e; transition: width 0.2s; }
  .banner-neg { background: #172554; border: 1px solid #3b82f6; color: #bfdbfe; padding: 8px 12px; border-radius: 8px; margin-bottom: 10px; font-size: 13px; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  .banner-toast { position: fixed; bottom: 18px; right: 18px; background: #166534; color: #ecfdf5; border: 1px solid #22c55e; padding: 10px 16px; border-radius: 8px; font-size: 13px; font-weight: 600; z-index: 999; box-shadow: 0 8px 24px rgba(0,0,0,0.45); display: none; }
  .workspace { display: grid; grid-template-columns: 1.45fr 1fr; gap: 14px; align-items: start; margin-bottom: 12px; }
  .zoom-toolbar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; font-size: 13px; }
  .zoom-viewport { width: 100%; max-height: 540px; overflow: auto; background: #020617; border: 1px solid #334155; border-radius: 8px; }
  .zoom-stage { position: relative; display: block; transform-origin: top left; }
  .zoom-stage img { width: 100%; height: auto; display: block; user-select: none; }
  .zoom-stage svg { position: absolute; inset: 0; width: 100%; height: 100%; }
  .bbox-group { cursor: pointer; }
  .bbox-group:hover rect.box-rect { stroke-width: 0.006 !important; fill-opacity: 0.16; }
  .strip { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-top: 8px; }
  .frame-card { background: #1e293b; border-radius: 6px; overflow: hidden; border: 2px solid #334155; cursor: pointer; }
  .frame-card.active { border-color: #38bdf8; }
  .frame-card img { width: 100%; display: block; }
  .frame-card .cap { padding: 3px 6px; font-size: 11px; color: #cbd5e1; text-align: center; }
  video { width: 100%; max-height: 360px; border-radius: 8px; border: 1px solid #334155; background: #000; }
  .panel { background: #1e293b; padding: 12px 14px; border-radius: 8px; border: 1px solid #334155; display: flex; flex-direction: column; gap: 10px; }
  .chips { display: flex; gap: 7px; flex-wrap: wrap; }
  .chip { background: #334155; border: 1px solid #475569; padding: 5px 10px; border-radius: 16px; cursor: pointer; font-size: 12px; user-select: none; }
  .chip:hover { background: #475569; }
  .chip.sel-a { background: #0369a1; border-color: #38bdf8; color: #fff; font-weight: 700; }
  .chip.sel-b { background: #15803d; border-color: #4ade80; color: #fff; font-weight: 700; }
  .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .badge { padding: 2px 8px; border-radius: 10px; font-size: 12px; font-weight: 600; background: #334155; }
  .badge.verified_positive, .badge.verified { background: #166534; }
  .badge.verified_negative { background: #075985; }
  .badge.uncertain { background: #92400e; }
  .badge.rejected { background: #991b1b; }
  .err-inline { color: #fca5a5; font-size: 12px; font-weight: 600; display: none; }
</style>
</head>
<body>
<header>
  <strong>Batch Pair Review</strong>
  <select id="priorityFilter">
    <option value="all" selected>Tất cả (Centralized Stratified Queue)</option>
    <option value="group_a_positive_pseudo">Nhóm A: Pseudo-Label Dương (28)</option>
    <option value="group_b_near_onset_pm2">Nhóm B1: Có candidate tại onset ± 2 frames (11)</option>
    <option value="group_b_uncertain_at_onset">Nhóm B2: Uncertain có candidate tại onset (7)</option>
    <option value="group_c_same_source_negative">Nhóm C1: Same-source Negative trong ACCIDENT (10)</option>
    <option value="group_c_hard_negative">Nhóm C2: Hard Negative TAD / DETRAC (8)</option>
  </select>
  <button class="ghost" onclick="step(-1)">← Trước</button>
  <select id="jumpSelect" onchange="jumpTo(this.value)" style="max-width:250px"></select>
  <button class="ghost" onclick="step(1)">Sau →</button>
  <label style="font-size:13px;display:flex;align-items:center;gap:5px;cursor:pointer;">
    <input type="checkbox" id="blindMode" checked onchange="render()"> Ẩn gợi ý Pseudo-label (Blind Mode)
  </label>
  <span id="stats" style="margin-left:auto;font-size:13px;color:#94a3b8;"></span>
</header>
<main id="app">Đang tải...</main>
<div id="toast" class="banner-toast"></div>
<script>
let QUEUE = [], SAVED = {}, FILTERED = [], IDX = 0;
let ZOOM = 1.0;
let CURRENT_META = null;
window._customCenterFrame = {};

async function init() {
  const res = await fetch('/api/state');
  const data = await res.json();
  QUEUE = data.queue || [];
  SAVED = data.saved || {};
  document.getElementById('priorityFilter').addEventListener('change', applyFilter);
  applyFilter();
}

function applyFilter() {
  const f = document.getElementById('priorityFilter').value;
  FILTERED = QUEUE.filter(q => f === 'all' || q.priority === f);
  IDX = 0;
  render();
}

function step(d) {
  if (!FILTERED.length) return;
  IDX = (IDX + d + FILTERED.length) % FILTERED.length;
  render();
}

function jumpTo(idxStr) {
  const i = parseInt(idxStr, 10);
  if (!isNaN(i) && i >= 0 && i < FILTERED.length) {
    IDX = i;
    render();
  }
}

function setZoom(z) {
  ZOOM = Math.max(1.0, Math.min(3.5, z));
  const stage = document.getElementById('zoomStage');
  if (stage) stage.style.width = `${Math.round(ZOOM * 100)}%`;
  document.querySelectorAll('.zoom-btn').forEach(btn => {
    btn.classList.toggle('active-zoom', parseFloat(btn.dataset.z) === ZOOM);
  });
}

function showToast(msg, isError=false) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.style.background = isError ? '#991b1b' : '#166534';
  el.style.borderColor = isError ? '#ef4444' : '#22c55e';
  el.style.display = 'block';
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.style.display = 'none'; }, 3200);
}

function setCenter(frameIdx) {
  const q = FILTERED[IDX];
  if (!q) return;
  const maxF = q.total_frames ? q.total_frames - 1 : 999999;
  window._customCenterFrame[q.video] = Math.max(0, Math.min(maxF, frameIdx));
  render();
}

function shiftCenter(delta, reset=false) {
  const q = FILTERED[IDX];
  if (!q) return;
  const cur = window._customCenterFrame[q.video] ?? q.onset;
  setCenter(reset ? q.onset : cur + delta);
}

function pickPair(a, b) {
  document.getElementById('trackA').value = a;
  document.getElementById('trackB').value = b;
  refreshSelectionVisuals();
}

function swapPair() {
  const aEl = document.getElementById('trackA');
  const bEl = document.getElementById('trackB');
  const tmp = aEl.value;
  aEl.value = bEl.value;
  bEl.value = tmp;
  refreshSelectionVisuals();
}

function clearPair() {
  document.getElementById('trackA').value = '';
  document.getElementById('trackB').value = '';
  refreshSelectionVisuals();
}

function toggleTrack(tid) {
  const aEl = document.getElementById('trackA');
  const bEl = document.getElementById('trackB');
  const a = parseInt(aEl.value, 10);
  const b = parseInt(bEl.value, 10);
  if (a === tid) {
    aEl.value = '';
  } else if (b === tid) {
    bEl.value = '';
  } else if (isNaN(a)) {
    aEl.value = tid;
  } else if (isNaN(b)) {
    bEl.value = tid;
  } else {
    bEl.value = tid;
  }
  refreshSelectionVisuals();
}

async function setActualImpactToCurrent() {
  const q = FILTERED[IDX];
  if (!q) return;
  const centerFrame = window._customCenterFrame?.[q.video] ?? q.onset;
  document.getElementById('actualImpactFrame').value = centerFrame;
  await updateActualTimestampPreview();
}

async function updateActualTimestampPreview() {
  const q = FILTERED[IDX];
  if (!q) return;
  const f = parseInt(document.getElementById('actualImpactFrame').value, 10);
  const tsEl = document.getElementById('actualImpactTs');
  if (isNaN(f) || f < 0) { tsEl.textContent = '?'; return; }
  try {
    const res = await fetch(`/api/frame_meta?video=${encodeURIComponent(q.video)}&frame=${f}`);
    const meta = await res.json();
    tsEl.textContent = (meta.timestamp_s ?? 0).toFixed(2) + 's';
    tsEl.dataset.ts = meta.timestamp_s ?? 0;
  } catch {
    tsEl.textContent = '?';
  }
}

function refreshSelectionVisuals() {
  const a = parseInt(document.getElementById('trackA')?.value || '', 10);
  const b = parseInt(document.getElementById('trackB')?.value || '', 10);
  document.querySelectorAll('.track-pill').forEach(el => {
    const tid = parseInt(el.dataset.tid, 10);
    el.classList.toggle('sel-a', tid === a);
    el.classList.toggle('sel-b', tid === b);
  });
  if (CURRENT_META) {
    renderSvgOverlay(CURRENT_META);
  }
}

function renderSvgOverlay(meta) {
  const svg = document.getElementById('bboxSvg');
  if (!svg || !meta) return;
  const a = parseInt(document.getElementById('trackA')?.value || '', 10);
  const b = parseInt(document.getElementById('trackB')?.value || '', 10);
  const palette = ['#fbbf24', '#c084fc', '#fb923c', '#f472b6', '#a3e635'];
  let html = '';

  if (meta.author_bbox_norm && meta.author_bbox_norm.length === 4) {
    const [gx1, gy1, gx2, gy2] = meta.author_bbox_norm;
    html += `<rect x="${gx1}" y="${gy1}" width="${gx2-gx1}" height="${gy2-gy1}" fill="none" stroke="#facc15" stroke-width="0.003" stroke-dasharray="0.012,0.008" />`;
    html += `<text x="${gx1}" y="${Math.max(0.025, gy1 - 0.008)}" fill="#facc15" font-size="0.026" font-weight="700" stroke="#000" stroke-width="0.004" paint-order="stroke">GT_ZONE</text>`;
  }

  for (const t of (meta.tracks || [])) {
    const tid = parseInt(t.track_id, 10);
    const [x1, y1, x2, y2] = t.bbox_norm;
    const isA = tid === a;
    const isB = tid === b;
    const color = isA ? '#38bdf8' : (isB ? '#4ade80' : palette[tid % palette.length]);
    const sw = (isA || isB) ? 0.0055 : 0.0035;
    const prefix = isA ? 'A ' : (isB ? 'B ' : '');
    const label = `${prefix}#${tid}`;
    const labelY = Math.max(0.038, y1 - 0.008);
    html += `
      <g class="bbox-group" onclick="toggleTrack(${tid})">
        <rect class="box-rect" x="${x1}" y="${y1}" width="${x2-x1}" height="${y2-y1}"
              fill="${color}" fill-opacity="${(isA || isB) ? 0.18 : 0.04}"
              stroke="${color}" stroke-width="${sw}" />
        <rect x="${x1}" y="${Math.max(0, labelY - 0.032)}" width="${Math.max(0.055, label.length * 0.021 + 0.016)}" height="0.038"
              rx="0.005" fill="#0f172a" fill-opacity="0.88" stroke="${color}" stroke-width="0.002" />
        <text x="${x1 + 0.008}" y="${labelY - 0.004}" fill="${color}"
              font-size="0.030" font-weight="800" font-family="system-ui, sans-serif">${label}</text>
      </g>`;
  }
  svg.innerHTML = html;
}

async function loadActiveFrameMeta(videoId, frameIdx) {
  try {
    const res = await fetch(`/api/frame_meta?video=${encodeURIComponent(videoId)}&frame=${frameIdx}`);
    const meta = await res.json();
    CURRENT_META = meta;
    renderSvgOverlay(meta);
    const bar = document.getElementById('activeTracksBar');
    if (bar) {
      const a = parseInt(document.getElementById('trackA')?.value || '', 10);
      const b = parseInt(document.getElementById('trackB')?.value || '', 10);
      if (!meta.tracks || !meta.tracks.length) {
        bar.innerHTML = '<em>Không có track nào được phát hiện tại frame này.</em>';
      } else {
        bar.innerHTML = meta.tracks.map(t => {
          const tid = t.track_id;
          const cls = tid === a ? 'sel-a' : (tid === b ? 'sel-b' : '');
          return `<span class="chip track-pill ${cls}" data-tid="${tid}" onclick="toggleTrack(${tid})">#${tid} · ${t.class_name} · age ${t.track_age} · ${(t.confidence*100).toFixed(0)}%</span>`;
        }).join('');
      }
    }
  } catch (e) {
    console.error(e);
  }
}

async function submitDecision(status) {
  const item = FILTERED[IDX];
  if (!item) return;
  const errEl = document.getElementById('errInline');
  errEl.style.display = 'none';

  const a = parseInt(document.getElementById('trackA').value, 10);
  const b = parseInt(document.getElementById('trackB').value, 10);
  const reason = document.getElementById('reason').value;
  const notes = document.getElementById('notes').value.trim();
  const actualImpactRaw = parseInt(document.getElementById('actualImpactFrame').value, 10);
  const actualImpact = isNaN(actualImpactRaw) ? item.onset : actualImpactRaw;

  const isVerify = (status === 'verified_positive' || status === 'verified_negative');
  if (isVerify && (isNaN(a) || isNaN(b) || a < 0 || b < 0 || a === b)) {
    errEl.textContent = '⚠ Cần chọn đủ 2 Track ID khác nhau (bấm trực tiếp lên bbox hoặc danh sách track) trước khi Verify.';
    errEl.style.display = 'block';
    return;
  }
  if ((status === 'uncertain' || status === 'rejected') && !reason) {
    errEl.textContent = '⚠ Vui lòng chọn lý do phù hợp khi đánh dấu Uncertain hoặc Reject.';
    errEl.style.display = 'block';
    document.getElementById('reason').focus();
    return;
  }

  const payload = {
    video: item.video,
    raw_video_id: item.raw_video_id || item.video,
    video_sha256: item.video_sha256,
    cache_sha256: item.cache_sha256,
    status,
    track_ids: (!isNaN(a) && !isNaN(b) && a !== b) ? [a, b].sort((x,y)=>x-y) : [],
    reviewed_frames: [item.onset, item.end ?? item.onset],
    actual_impact_frame: actualImpact,
    camera_group: item.source_group,
    failure_reason: isVerify ? null : reason,
    notes: notes || '',
  };
  const res = await fetch('/api/decision', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  const out = await res.json();
  if (!out.ok) {
    errEl.textContent = '⚠ ' + (out.error || 'Lưu thất bại');
    errEl.style.display = 'block';
    return;
  }
  SAVED[item.video] = out.decision;
  let toastMsg = `Đã lưu [${item.video}] → ${out.decision.status}`;
  if (out.decision.pseudo_label_comparison && out.decision.pseudo_label_comparison !== 'not_applicable') {
    toastMsg += ` | Pseudo-label: ${out.decision.pseudo_label_comparison}`;
  }
  showToast(toastMsg);
  step(1);
}

function renderJumpSelect() {
  const sel = document.getElementById('jumpSelect');
  sel.innerHTML = FILTERED.map((q, i) => {
    const s = SAVED[q.video];
    const mark = s ? (s.status.startsWith('verified') ? '✓ ' : (s.status === 'uncertain' ? '? ' : '✕ ')) : '';
    return `<option value="${i}" ${i === IDX ? 'selected' : ''}>${i + 1}/${FILTERED.length} · ${mark}${q.video}</option>`;
  }).join('');
}

function render() {
  const totalSaved = Object.keys(SAVED).length;
  const verifiedPos = Object.values(SAVED).filter(d => d.status === 'verified_positive' || d.status === 'verified').length;
  const verifiedNeg = Object.values(SAVED).filter(d => d.status === 'verified_negative').length;
  const filterReviewed = FILTERED.filter(q => Boolean(SAVED[q.video])).length;
  const pct = FILTERED.length ? Math.round((filterReviewed / FILTERED.length) * 100) : 0;
  document.getElementById('stats').textContent = `Tiến độ lọc: ${filterReviewed}/${FILTERED.length} (${pct}%) | Đã lưu: ${totalSaved} (Pos: ${verifiedPos}, Neg: ${verifiedNeg})`;
  renderJumpSelect();

  const app = document.getElementById('app');
  if (!FILTERED.length) { app.innerHTML = '<p>Không có mục nào trong bộ lọc này.</p>'; return; }
  const q = FILTERED[IDX];
  const saved = SAVED[q.video];
  const isNeg = (q.review_group === 'C_hard_and_same_source_negatives' || q.status === 'negative_candidate');
  const blind = document.getElementById('blindMode')?.checked;

  const centerFrame = window._customCenterFrame?.[q.video] ?? q.onset;
  const offsets = [-4, -2, 0, 2, 4];
  const frames = offsets.map(o => Math.max(0, centerFrame + o));

  // Default pair: saved -> (if negative sample: target negative pair) -> (if not blind: proposal) -> blank
  const defPair = saved?.track_ids?.length === 2
    ? saved.track_ids
    : (isNeg && q.track_ids?.length === 2
        ? q.track_ids
        : (blind ? ['', ''] : (q.proposals?.[0]?.track_ids || ['', ''])));

  const defActualImpact = saved?.actual_impact_frame ?? q.onset;
  const defActualTs = saved?.actual_impact_timestamp_s ?? q.impact_timestamp_s ?? 0;

  const chips = (blind && !isNeg)
    ? '<em>(Blind Mode đang bật: gợi ý pseudo-label được ẩn. Sau khi bấm Verify Positive (V), hệ thống sẽ tự đối chiếu với pseudo-label.)</em>'
    : (q.proposals || []).map(p =>
        `<span class="chip" onclick="pickPair(${p.track_ids[0]}, ${p.track_ids[1]})">Pair [${p.track_ids.join(', ')}] · GT_IoU: ${(p.overlap_with_impact_region ?? 0).toFixed(2)} · ages: ${(p.track_ages || ['?','?']).join('/')}</span>`
      ).join('');

  const statusBadge = saved
    ? ('Đã lưu: ' + saved.status + (saved.pseudo_label_comparison && saved.pseudo_label_comparison !== 'not_applicable' ? ` (${saved.pseudo_label_comparison})` : ''))
    : (blind && !isNeg ? 'Blind Review' : `${q.priority}`);

  const negBanner = isNeg ? `
    <div class="banner-neg">
      <span><strong>NEGATIVE SAMPLE:</strong> Xác minh cặp xe <strong>#${q.track_ids[0]} &amp; #${q.track_ids[1]}</strong> trong khoảng <strong>Frame ${q.window_start_frame} → ${q.window_end_frame}</strong> (${q.window_start_s}s → ${q.window_end_s}s) <strong>không có va chạm</strong>.</span>
      <button class="ghost" onclick="setCenter(${q.window_start_frame})">Đầu khoảng (f${q.window_start_frame})</button>
      <button class="ghost" onclick="setCenter(${q.window_end_frame})">Cuối khoảng (f${q.window_end_frame})</button>
    </div>` : '';

  const videoStartSec = isNeg ? Math.max(0, (q.window_start_s ?? 0) - 1.0) : Math.max(0, (q.impact_timestamp_s ?? 0) - 1.5);

  app.innerHTML = `
    <div class="progress-wrap"><div class="progress-bar" style="width:${pct}%"></div></div>
    <div class="meta">
      <span><strong>${q.video}</strong> (${q.dataset || q.batch || 'ACCIDENT'})</span>
      <span>Group: <code>${q.source_group}</code></span>
      <span>Annotation gốc: <strong>Frame ${q.onset}</strong> (${(q.impact_timestamp_s || 0).toFixed(2)}s) | Đang xem: <strong>Frame ${centerFrame}</strong></span>
      <span>Tracks@onset: <strong>${q.track_count_at_onset}</strong> | Cands: <strong>${q.candidate_count_at_onset}</strong></span>
      <span class="badge ${saved ? saved.status : ''}">${statusBadge}</span>
    </div>
    ${negBanner}
    <div class="workspace">
      <div>
        <div class="zoom-toolbar">
          <span>Frame tâm:</span>
          <button class="ghost" onclick="shiftCenter(-10)">-10</button>
          <button class="ghost" onclick="shiftCenter(-2)">-2</button>
          <button class="ghost" onclick="shiftCenter(-1)">-1</button>
          <button class="ghost" onclick="shiftCenter(0, true)">Reset (${q.onset})</button>
          <button class="ghost" onclick="shiftCenter(1)">+1</button>
          <button class="ghost" onclick="shiftCenter(2)">+2</button>
          <button class="ghost" onclick="shiftCenter(10)">+10</button>
          <span style="margin-left:auto">Phóng to:</span>
          <button class="ghost zoom-btn ${ZOOM===1.0?'active-zoom':''}" data-z="1" onclick="setZoom(1.0)">1x</button>
          <button class="ghost zoom-btn ${ZOOM===1.5?'active-zoom':''}" data-z="1.5" onclick="setZoom(1.5)">1.5x</button>
          <button class="ghost zoom-btn ${ZOOM===2.0?'active-zoom':''}" data-z="2" onclick="setZoom(2.0)">2x</button>
          <button class="ghost zoom-btn ${ZOOM===3.0?'active-zoom':''}" data-z="3" onclick="setZoom(3.0)">3x</button>
        </div>
        <div class="zoom-viewport">
          <div id="zoomStage" class="zoom-stage" style="width:${Math.round(ZOOM * 100)}%">
            <img src="/api/frame?video=${encodeURIComponent(q.video)}&frame=${centerFrame}&raw=1" alt="frame ${centerFrame}">
            <svg id="bboxSvg" viewBox="0 0 1 1" preserveAspectRatio="none"></svg>
          </div>
        </div>
        <div class="strip">
          ${frames.map((f, i) => `
            <div class="frame-card ${f === centerFrame ? 'active' : ''}" onclick="setCenter(${f})">
              <img src="/api/frame?video=${encodeURIComponent(q.video)}&frame=${f}" alt="frame ${f}">
              <div class="cap">Frame ${f} ${f === q.onset ? '★ ONSET' : `(${offsets[i] >= 0 ? '+' : ''}${offsets[i]})`}</div>
            </div>`).join('')}
        </div>
      </div>
      <div style="display:flex;flex-direction:column;gap:10px;">
        <div>
          <video id="clipPlayer" controls preload="metadata" src="/api/video?video=${encodeURIComponent(q.video)}#t=${videoStartSec.toFixed(2)}"></video>
          <div style="font-size:12px;color:#94a3b8;margin-top:4px">Video gốc tua sẵn gần mốc (${videoStartSec.toFixed(2)}s)</div>
        </div>
        <div class="panel">
          <div><strong>Tracks đang tồn tại tại Frame ${centerFrame} (bấm để chọn A / B):</strong></div>
          <div id="activeTracksBar" class="chips"><em>Đang tải danh sách track...</em></div>
          <div style="border-top:1px solid #334155;padding-top:8px;"><strong>Gợi ý từ hệ thống:</strong></div>
          <div class="chips">${chips || '<em>Không có candidate</em>'}</div>
          <div class="row">
            <label>Track A: <input id="trackA" type="number" style="width:76px" value="${defPair[0]}" oninput="refreshSelectionVisuals()"></label>
            <label>Track B: <input id="trackB" type="number" style="width:76px" value="${defPair[1]}" oninput="refreshSelectionVisuals()"></label>
            <button class="ghost" onclick="swapPair()">Đổi A↔B</button>
            <button class="ghost" onclick="clearPair()">Xóa</button>
          </div>
          <div class="row">
            <label>Impact frame thực tế: <input id="actualImpactFrame" type="number" style="width:84px" value="${defActualImpact}" oninput="updateActualTimestampPreview()"></label>
            <button class="ghost" onclick="setActualImpactToCurrent()">📌 Lấy frame đang xem (${centerFrame})</button>
            <span style="font-size:12px;color:#94a3b8">TS thực tế: <strong id="actualImpactTs">${defActualTs.toFixed(2)}s</strong></span>
          </div>
          <div class="row">
            <label style="flex:1">Lý do (chỉ bắt buộc khi Uncertain / Reject):
              <select id="reason" style="width:100%;margin-top:4px">
                <option value="">-- Chọn lý do (bỏ qua khi bấm V / N) --</option>
                <option value="detector_failure" ${saved?.failure_reason==='detector_failure'?'selected':''}>Detector bỏ sót / gộp hộp (detector_failure)</option>
                <option value="tracker_id_switch" ${saved?.failure_reason==='tracker_id_switch'?'selected':''}>Mất ID / Đổi ID (tracker_id_switch)</option>
                <option value="missing_candidate" ${saved?.failure_reason==='missing_candidate'?'selected':''}>Có 2 track nhưng thiếu candidate (missing_candidate)</option>
                <option value="occlusion" ${saved?.failure_reason==='occlusion'?'selected':''}>Che khuất nặng (occlusion)</option>
                <option value="ambiguous_crowd" ${saved?.failure_reason==='ambiguous_crowd'?'selected':''}>Đông xe khó phân biệt (ambiguous_crowd)</option>
                <option value="incorrect_pseudo_label" ${saved?.failure_reason==='incorrect_pseudo_label'?'selected':''}>Không phải va chạm / sai cặp (incorrect_pseudo_label)</option>
                <option value="no_valid_pair" ${saved?.failure_reason==='no_valid_pair'?'selected':''}>Không có cặp hợp lệ (no_valid_pair)</option>
              </select>
            </label>
          </div>
          <input id="notes" type="text" placeholder="Ghi chú ngắn (tuỳ chọn)" value="${saved?.notes || ''}">
          <div id="errInline" class="err-inline"></div>
          <div class="row">
            <button class="ok" onclick="submitDecision('verified_positive')">✓ Verify Positive (V)</button>
            <button class="neg" onclick="submitDecision('verified_negative')">✓ Verify Negative (N)</button>
            <button class="warn" onclick="submitDecision('uncertain')">? Uncertain (U)</button>
            <button class="bad" onclick="submitDecision('rejected')">✕ Reject (R)</button>
          </div>
        </div>
      </div>
    </div>`;

  loadActiveFrameMeta(q.video, centerFrame);
}

document.addEventListener('keydown', e => {
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement.tagName)) return;
  if (e.key === 'ArrowRight') step(1);
  if (e.key === 'ArrowLeft') step(-1);
  if (e.key.toLowerCase() === 'v') submitDecision('verified_positive');
  if (e.key.toLowerCase() === 'n') submitDecision('verified_negative');
  if (e.key.toLowerCase() === 'u') submitDecision('uncertain');
  if (e.key.toLowerCase() === 'r') submitDecision('rejected');
});
init();
</script>
</body>
</html>
"""


def _resolve_signal_path(item: dict) -> Path:
    if item.get('signal_rel_path'):
        return ROOT / item['signal_rel_path']
    return ROOT / 'outputs/system_evidence' / item['run'] / 'signals.jsonl'


def _read_signal_row(sig_path: Path, frame_idx: int) -> dict | None:
    with sig_path.open(encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if idx == frame_idx:
                return json.loads(line)
    return None


def _render_annotated_frame(item: dict, frame_idx: int, *, raw: bool = False) -> bytes:
    import cv2

    video_path = ROOT / item['path']
    sig_path = _resolve_signal_path(item)
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise FileNotFoundError(f'Cannot read frame {frame_idx} from {video_path}')

    if not raw:
        h, w = frame.shape[:2]
        row = _read_signal_row(sig_path, frame_idx)
        zone = item.get('author_bbox_norm')
        if zone and len(zone) == 4:
            x1, y1, x2, y2 = int(zone[0] * w), int(zone[1] * h), int(zone[2] * w), int(zone[3] * h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(frame, 'GT_ZONE', (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        if row:
            palette = [(0, 255, 0), (255, 180, 0), (255, 0, 255), (0, 165, 255), (255, 255, 0)]
            for t in row['b2_details']['tracks']:
                if not t.get('observed', True):
                    continue
                tid = int(t['track_id'])
                bx = t['bbox_norm']
                x1, y1, x2, y2 = int(bx[0] * w), int(bx[1] * h), int(bx[2] * w), int(bx[3] * h)
                color = palette[tid % len(palette)]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f'#{tid}'
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                ly = max(th + 8, y1 - 4)
                cv2.rectangle(frame, (x1, ly - th - 6), (x1 + tw + 8, ly + 2), (15, 23, 42), -1)
                cv2.putText(frame, label, (x1 + 4, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    ok_enc, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok_enc:
        raise RuntimeError('JPEG encode failed')
    return buf.tobytes()


def _load_combined_queue(queue_path: Path) -> list[dict]:
    queue = json.loads(queue_path.read_text(encoding='utf-8'))
    # Only merge legacy v013 pair_annotations when loading a legacy review_queue without centralized review_group tags
    if any('review_group' in q for q in queue):
        return queue

    pairs_path = queue_path.parent / 'pair_annotations.json'
    report_path = ROOT / 'outputs/shared_evaluations/v011_development_batch/development_report.json'
    if pairs_path.is_file() and report_path.is_file():
        report_videos = {v['id']: v for v in json.loads(report_path.read_text(encoding='utf-8')).get('videos', [])}
        existing = {q['video'] for q in queue}
        for p in json.loads(pairs_path.read_text(encoding='utf-8')):
            if p.get('label_provenance') == 'pseudo_label' and p['video'] not in existing:
                v = report_videos.get(p['video'])
                if not v:
                    continue
                queue.append({
                    'video': p['video'],
                    'dataset': p['dataset'],
                    'run': v['run'],
                    'path': v['path'],
                    'video_sha256': v['sha256'],
                    'cache_sha256': v['signal_sha256'],
                    'source_group': p['source_group'],
                    'onset': p['impact_frame'],
                    'end': v.get('end') or p['impact_frame'],
                    'impact_timestamp_s': p['impact_timestamp_s'],
                    'author_bbox_norm': v.get('author_bbox_norm'),
                    'priority': 'pseudo_label_audit',
                    'track_count_at_onset': 2,
                    'candidate_count_at_onset': 1,
                    'proposals': [{'track_ids': p['track_ids'], 'overlap_with_impact_region': 1.0, 'track_ages': ['?', '?']}],
                })
    return queue


class ReviewHandler(BaseHTTPRequestHandler):
    def __init__(self, queue_path: Path, output_path_json: Path, *args, **kwargs):
        self.queue_path = queue_path
        self.output_path_json = output_path_json
        super().__init__(*args, **kwargs)

    def _send_json(self, payload: dict, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _load_saved(self) -> dict[str, dict]:
        if not self.output_path_json.is_file():
            return {}
        data = json.loads(self.output_path_json.read_text(encoding='utf-8'))
        return {d['video']: d for d in data.get('decisions', [])}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == '/':
            raw = HTML_PAGE.encode('utf-8')
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if parsed.path == '/api/state':
            queue = _load_combined_queue(self.queue_path)
            self._send_json({'queue': queue, 'saved': self._load_saved()})
            return
        if parsed.path == '/api/frame_meta':
            qs = parse_qs(parsed.query)
            video_id = qs.get('video', [''])[0]
            frame_idx = int(qs.get('frame', ['0'])[0])
            queue = _load_combined_queue(self.queue_path)
            item = next((q for q in queue if q['video'] == video_id), None)
            if not item:
                self._send_json({'error': 'Unknown video'}, status=404)
                return
            sig_path = _resolve_signal_path(item)
            row = _read_signal_row(sig_path, frame_idx)
            tracks = []
            candidates = []
            ts = float(item.get('impact_timestamp_s', 0.0))
            if row:
                ts = float(row.get('timestamp_s', ts))
                tracks = [
                    {
                        'track_id': int(t['track_id']),
                        'class_name': t.get('class_name', 'vehicle'),
                        'confidence': float(t.get('confidence', 0.0)),
                        'track_age': int(t.get('track_age', 1)),
                        'bbox_norm': t['bbox_norm'],
                    }
                    for t in row.get('b2_details', {}).get('tracks', [])
                    if t.get('observed', True)
                ]
                candidates = row.get('b2_details', {}).get('candidates', [])
            self._send_json({
                'video': video_id,
                'frame': frame_idx,
                'timestamp_s': ts,
                'author_bbox_norm': item.get('author_bbox_norm'),
                'tracks': tracks,
                'candidates': candidates,
            })
            return
        if parsed.path == '/api/frame':
            qs = parse_qs(parsed.query)
            video_id = qs.get('video', [''])[0]
            frame_idx = int(qs.get('frame', ['0'])[0])
            raw_flag = qs.get('raw', ['0'])[0] == '1'
            queue = _load_combined_queue(self.queue_path)
            item = next((q for q in queue if q['video'] == video_id), None)
            if not item:
                self.send_error(HTTPStatus.NOT_FOUND, 'Unknown video')
                return
            jpg = _render_annotated_frame(item, frame_idx, raw=raw_flag)
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(jpg)))
            self.end_headers()
            self.wfile.write(jpg)
            return
        if parsed.path == '/api/video':
            qs = parse_qs(parsed.query)
            video_id = qs.get('video', [''])[0]
            queue = _load_combined_queue(self.queue_path)
            item = next((q for q in queue if q['video'] == video_id), None)
            if not item:
                self.send_error(HTTPStatus.NOT_FOUND, 'Unknown video')
                return
            vpath = ROOT / item['path']
            if not vpath.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, 'Video file missing')
                return
            size = vpath.stat().st_size
            rng = self.headers.get('Range')
            start, end = 0, size - 1
            status = HTTPStatus.OK
            if rng and rng.startswith('bytes='):
                parts = rng[6:].split('-')
                start = int(parts[0]) if parts[0] else 0
                end = int(parts[1]) if len(parts) > 1 and parts[1] else size - 1
                status = HTTPStatus.PARTIAL_CONTENT
            length = end - start + 1
            self.send_response(status)
            self.send_header('Content-Type', 'video/mp4')
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Length', str(length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            with vpath.open('rb') as f:
                f.seek(start)
                self.wfile.write(f.read(length))
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path != '/api/decision':
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        length = int(self.headers.get('Content-Length', '0'))
        body = json.loads(self.rfile.read(length).decode('utf-8'))

        status = body.get('status')
        if status not in VALID_STATUSES:
            self._send_json({'ok': False, 'error': f'Invalid status: {status}'}, status=400)
            return

        raw_tids = body.get('track_ids', [])
        try:
            tids = sorted(int(x) for x in raw_tids)
        except (TypeError, ValueError):
            tids = []

        is_verify = status in ('verified_positive', 'verified_negative', 'verified')
        if is_verify and (len(tids) != 2 or tids[0] == tids[1] or tids[0] < 0):
            self._send_json({'ok': False, 'error': 'Verify Positive/Negative requires 2 distinct valid Track IDs.'}, status=400)
            return

        failure_reason = None if is_verify else (body.get('failure_reason') or None)
        if status in ('uncertain', 'rejected') and not failure_reason:
            self._send_json({'ok': False, 'error': 'Uncertain/Reject requires a valid failure_reason.'}, status=400)
            return

        queue = _load_combined_queue(self.queue_path)
        item = next((q for q in queue if q['video'] == body['video']), None)
        orig_onset = int(item['onset']) if item else int(body.get('reviewed_frames', [0])[0])
        orig_ts = float(item.get('impact_timestamp_s', 0.0)) if item else 0.0

        actual_impact = int(body.get('actual_impact_frame', orig_onset))
        actual_ts = orig_ts
        if item is not None:
            sig_path = _resolve_signal_path(item)
            if sig_path.is_file():
                row_act = _read_signal_row(sig_path, actual_impact)
                if row_act and row_act.get('timestamp_s') is not None:
                    actual_ts = float(row_act['timestamp_s'])

        # Auto-compare verified pair against pseudo-label when available (for Blind Mode)
        pseudo_pair = None
        pseudo_match = None
        pseudo_comp = 'not_applicable'
        if item and item.get('status') == 'pseudo_label' and len(item.get('track_ids', [])) == 2:
            pseudo_pair = sorted(int(x) for x in item['track_ids'])
            if status in ('verified_positive', 'verified'):
                pseudo_match = (tids == pseudo_pair)
                pseudo_comp = 'exact_match' if pseudo_match else 'pair_mismatch'
            else:
                pseudo_match = False
                pseudo_comp = f'marked_{status}'

        saved = self._load_saved()
        decision = {
            'video': body['video'],
            'raw_video_id': body.get('raw_video_id', body['video']),
            'video_sha256': body.get('video_sha256', ''),
            'cache_sha256': body.get('cache_sha256', ''),
            'status': status,
            'reviewer': 'user_batch_review',
            'review_basis': 'batch_visual_pair_review_ui',
            'notes': body.get('notes', ''),
            'failure_reason': failure_reason,
            'track_ids': tids,
            'reviewed_frames': body.get('reviewed_frames', [orig_onset, orig_onset]),
            'original_onset_frame': orig_onset,
            'original_impact_timestamp_s': round(orig_ts, 4),
            'actual_impact_frame': actual_impact,
            'actual_impact_timestamp_s': round(actual_ts, 4),
            'impact_frame_adjusted': actual_impact != orig_onset,
            'pseudo_label_pair': pseudo_pair,
            'pseudo_label_match': pseudo_match,
            'pseudo_label_comparison': pseudo_comp,
            'camera_group': body.get('camera_group'),
        }
        saved[decision['video']] = decision
        self.output_path_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {'schema_version': 1, 'decisions': list(saved.values())}
        self.output_path_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
        self._send_json({'ok': True, 'decision': decision})

    def log_message(self, format: str, *args) -> None:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue', type=Path, default=DEFAULT_QUEUE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--port', type=int, default=8770)
    args = parser.parse_args()

    handler = partial(ReviewHandler, args.queue, args.output)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler)
    print(f'Batch Pair Review UI running at http://127.0.0.1:{args.port}/')
    print(f'Queue: {args.queue}')
    print(f'Output: {args.output}')
    server.serve_forever()


if __name__ == '__main__':
    main()
