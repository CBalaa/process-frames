#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lattice.preprocess import preprocess_image
from lattice.utils import Config


HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Lattice Event Viewer</title>
  <link rel="stylesheet" href="style.css">
</head>
<body>
  <header class="topbar">
    <div class="title-block">
      <h1>Lattice Event Viewer</h1>
      <div id="statusLine" class="status-line">Loading</div>
    </div>
    <div class="summary-grid">
      <div><span>Total frames</span><strong id="sumFrames">-</strong></div>
      <div><span>Sites</span><strong id="sumSites">-</strong></div>
      <div><span>Events</span><strong id="sumEvents">-</strong></div>
      <div><span>Appeared</span><strong id="sumAppeared">-</strong></div>
      <div><span>Disappeared</span><strong id="sumDisappeared">-</strong></div>
      <div><span>Min cc</span><strong id="sumMinCc">-</strong></div>
      <div><span>Missing</span><strong id="sumMissing">-</strong></div>
      <div><span>Filtered</span><strong id="sumFiltered">-</strong></div>
    </div>
  </header>

  <section class="timeline-panel">
    <canvas id="timelineCanvas"></canvas>
    <div id="timelineTip" class="timeline-tip"></div>
  </section>

  <main class="workspace">
    <aside class="filters-panel">
      <h2>Filters</h2>
      <div class="filter-grid">
        <label>Frame start <input id="frameStart" type="number"></label>
        <label>Frame end <input id="frameEnd" type="number"></label>
        <label>Confidence min <input id="confidenceMin" type="number" step="0.05" min="0" max="1" value="0"></label>
        <label>Registration cc min <input id="ccMin" type="number" step="0.05" min="0" max="1" value="0"></label>
        <label>Site id <input id="siteIdFilter" type="number" placeholder="any"></label>
        <label>Max events/frame <input id="maxPerFrame" type="number" placeholder="any"></label>
      </div>
      <div class="check-row">
        <label><input id="showAppeared" type="checkbox" checked> appeared</label>
        <label><input id="showDisappeared" type="checkbox" checked> disappeared</label>
      </div>
      <h3>Region</h3>
      <div class="filter-grid">
        <label>x min <input id="xMin" type="number" placeholder="any"></label>
        <label>x max <input id="xMax" type="number" placeholder="any"></label>
        <label>y min <input id="yMin" type="number" placeholder="any"></label>
        <label>y max <input id="yMax" type="number" placeholder="any"></label>
      </div>
      <div class="button-row">
        <button id="applyFilters">Apply</button>
        <button id="resetFilters">Reset</button>
      </div>
      <h2>Frame</h2>
      <div class="frame-controls">
        <button id="prevFrame">Prev</button>
        <input id="currentFrameInput" type="number">
        <button id="nextFrame">Next</button>
      </div>
      <div id="frameMeta" class="frame-meta">-</div>
      <div id="candidateMeta" class="candidate-meta">-</div>
    </aside>

    <section class="viewer-panel">
      <div class="viewer-toolbar">
        <div class="mode-buttons">
          <button id="modeFrame" class="active">Frame <span class="hint" data-tip="显示单个已对齐帧，并在图上标出这一帧检测到的事件。">?</span></button>
          <button id="modeSpatial">Spatial overview <span class="hint" data-tip="在一张参考图上汇总显示所有筛选后的事件位置。绿色表示出现，红色表示消失。">?</span></button>
          <button id="modeRegistration">Registration <span class="hint" data-tip="把当前已对齐帧与参考帧或上一帧进行对比，用来检查配准质量。">?</span></button>
        </div>
        <div class="source-buttons">
          <button id="sourceRaw" class="active">Raw <span class="hint" data-tip="原始的已对齐黑白图，用于人工复核。">?</span></button>
          <button id="sourceEnhanced">Enhanced <span class="hint" data-tip="预处理增强图，使用 CLAHE、white top-hat 和锐化，让白点更明显。">?</span></button>
          <button id="sourceSplit">Split <span class="hint" data-tip="左半边显示 Raw，右半边显示 Enhanced，方便直接比较增强效果。">?</span></button>
        </div>
        <div id="registrationControls" class="registration-controls">
          <div class="registration-row">
            <span class="control-label">Compare</span>
            <button id="compareRef" class="active">Ref 126 <span class="hint" data-tip="把当前已对齐帧与参考帧 126 对比，用来看长期漂移和全局配准效果。">?</span></button>
            <button id="comparePrev">Previous <span class="hint" data-tip="把当前已对齐帧与上一张可用帧对比，用来看相邻帧有没有突然跳动。">?</span></button>
          </div>
          <div class="registration-row">
            <span class="control-label">View</span>
            <button id="regOverlay" class="active">Overlay <span class="hint" data-tip="对比帧显示为红色，当前帧显示为绿色；如果配准好，白点会偏黄或白，错位时会出现红绿分离。">?</span></button>
            <button id="regDiff">Difference <span class="hint" data-tip="显示两帧差异，越亮表示两帧越不一致，错位的边缘会特别明显。">?</span></button>
            <button id="regChecker">Checker <span class="hint" data-tip="用棋盘格交替显示两帧；如果配准不好，棋盘边界上的点阵会断开或错位。">?</span></button>
            <button id="regBlink">Blink <span class="hint" data-tip="在两帧之间来回闪烁；如果白点跳动明显，说明局部仍有残余错位。点 Overlay、Difference 或 Checker 可停止闪烁。">?</span></button>
            <label class="inline-check"><input id="showChangeCandidates" type="checkbox" checked> Candidates <span class="hint" data-tip="显示相邻帧差分候选。绿色小圈表示当前帧相对上一张可用帧新变亮的位置，红色小圈表示变暗的位置；这是用于人工复核的候选，不计入正式事件统计。">?</span></label>
            <label>Alpha <input id="registrationAlpha" type="range" min="0" max="1" step="0.05" value="0.5"></label>
          </div>
        </div>
        <div id="frameInfo" class="frame-info">-</div>
        <button id="resetView">Reset view</button>
      </div>
      <canvas id="mainCanvas"></canvas>
    </section>

    <aside class="detail-panel">
      <h2>Event detail</h2>
      <div id="detailEmpty" class="empty-state">No event selected</div>
      <dl id="detailList" class="detail-list"></dl>
      <div class="review-panel">
        <label>Review status
          <select id="reviewStatus">
            <option value="not_reviewed">not_reviewed</option>
            <option value="true_positive">true_positive</option>
            <option value="false_positive">false_positive</option>
            <option value="uncertain">uncertain</option>
          </select>
        </label>
        <label>Note <textarea id="reviewNote" rows="3"></textarea></label>
        <div class="button-row">
          <button id="saveReview">Save review</button>
          <button id="exportReview">Export review CSV</button>
        </div>
      </div>
      <h3>Event window <span class="hint" data-tip="显示用于判定这个事件的完整 before/after 稳定窗口。点击任意小图，会在中间主图打开对应帧。">?</span></h3>
      <div id="eventExplain" class="event-explain">Select an event to inspect its stable before and after frames.</div>
      <div class="crop-controls">
        <label>Local zoom <input id="cropZoom" type="range" min="1" max="4" step="0.25" value="1.5"></label>
      </div>
      <div id="cropGrid" class="crop-grid"></div>
    </aside>
  </main>

  <section class="table-panel">
    <div class="table-toolbar">
      <h2>Events</h2>
      <div>
        <button data-sort="event_frame">Sort frame</button>
        <button data-sort="confidence">Sort confidence</button>
        <button data-sort="event_type">Sort type</button>
        <button data-sort="registration_cc">Sort cc</button>
      </div>
      <div class="pager">
        <button id="prevPage">Prev page</button>
        <span id="pageInfo">-</span>
        <button id="nextPage">Next page</button>
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>event_id <span class="hint" data-tip="事件编号。只是列表里的唯一 ID，方便引用和人工复核，不代表时间顺序以外的物理含义。">?</span></th>
            <th>frame <span class="hint" data-tip="事件被记录的帧号。对于 appeared/disappeared，它是 after_frames 的第一帧，也就是程序认为新状态开始稳定的第一帧。">?</span></th>
            <th>type <span class="hint" data-tip="事件类型。appeared 表示白点从无到有，disappeared 表示白点从有到无。">?</span></th>
            <th>site_id <span class="hint" data-tip="白点位置对应的 site 编号。site 是把多帧检测到的相近白点聚类到参考坐标系后得到的位置。">?</span></th>
            <th>x <span class="hint" data-tip="该事件在参考坐标系中的 x 坐标。所有帧对齐后都用这套坐标。">?</span></th>
            <th>y <span class="hint" data-tip="该事件在参考坐标系中的 y 坐标。所有帧对齐后都用这套坐标。">?</span></th>
            <th>confidence <span class="hint" data-tip="事件判定窗口内的平均占位置信度。越接近 1，说明 before/after 的有无判断越清楚。">?</span></th>
            <th>registration_cc <span class="hint" data-tip="事件帧的配准相关性指标，来自 OpenCV ECC。越接近 1，说明当前帧和用于配准的 anchor/上一可靠帧在图像强度上越吻合；偏低表示这帧的坐标对齐更不可靠。">?</span></th>
            <th>review_status <span class="hint" data-tip="人工复核状态。not_reviewed 表示未检查，true_positive 表示确认是真事件，false_positive 表示误报，uncertain 表示暂时不能确定。">?</span></th>
          </tr>
        </thead>
        <tbody id="eventTableBody"></tbody>
      </table>
    </div>
  </section>

  <script src="viewer_data.js"></script>
  <script src="app.js"></script>
</body>
</html>
"""


CSS = r""":root {
  color-scheme: light;
  --bg: #eef1f4;
  --panel: #ffffff;
  --line: #c8d0d9;
  --text: #17202a;
  --muted: #667381;
  --green: #1f9d55;
  --red: #d13b31;
  --yellow: #d6a300;
  --blue: #2868a8;
  --dark: #202833;
}

* {
  box-sizing: border-box;
}

body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  font-size: 14px;
}

button,
input,
select,
textarea {
  font: inherit;
}

button {
  border: 1px solid var(--line);
  background: #f8fafc;
  color: var(--text);
  border-radius: 6px;
  padding: 6px 10px;
  cursor: pointer;
}

button:hover,
button.active {
  border-color: var(--blue);
  color: var(--blue);
}

input,
select,
textarea {
  width: 100%;
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 6px 8px;
  background: white;
  color: var(--text);
}

h1,
h2,
h3 {
  margin: 0;
  letter-spacing: 0;
}

h1 {
  font-size: 20px;
}

h2 {
  font-size: 15px;
  margin-bottom: 10px;
}

h3 {
  font-size: 13px;
  margin: 14px 0 8px;
  color: var(--muted);
}

.topbar {
  display: grid;
  grid-template-columns: minmax(240px, 1fr) 3fr;
  gap: 16px;
  padding: 14px 18px;
  background: var(--dark);
  color: #f6f8fa;
  border-bottom: 1px solid #111820;
}

.status-line {
  margin-top: 6px;
  color: #b9c3ce;
  font-size: 13px;
}

.summary-grid {
  display: grid;
  grid-template-columns: repeat(8, minmax(88px, 1fr));
  gap: 8px;
}

.summary-grid div {
  border: 1px solid #3c4652;
  border-radius: 6px;
  padding: 8px;
  background: #283241;
}

.summary-grid span {
  display: block;
  font-size: 11px;
  color: #afbac6;
}

.summary-grid strong {
  display: block;
  margin-top: 3px;
  font-size: 17px;
}

.timeline-panel {
  position: relative;
  height: 112px;
  padding: 10px 18px;
  background: #fbfcfe;
  border-bottom: 1px solid var(--line);
}

#timelineCanvas {
  width: 100%;
  height: 88px;
  display: block;
}

.timeline-tip {
  display: none;
  position: absolute;
  pointer-events: none;
  z-index: 5;
  padding: 6px 8px;
  border-radius: 6px;
  background: rgba(20, 27, 36, 0.92);
  color: white;
  font-size: 12px;
  line-height: 1.4;
}

.workspace {
  display: grid;
  grid-template-columns: 260px minmax(520px, 1fr) 430px;
  gap: 12px;
  padding: 12px 18px;
}

.filters-panel,
.viewer-panel,
.detail-panel,
.table-panel {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
}

.filters-panel,
.detail-panel {
  padding: 12px;
}

.filter-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
}

label {
  display: grid;
  gap: 4px;
  color: var(--muted);
  font-size: 12px;
}

.check-row {
  display: flex;
  gap: 12px;
  margin: 10px 0;
}

.check-row label {
  display: flex;
  align-items: center;
  gap: 6px;
}

.check-row input {
  width: auto;
}

.button-row,
.frame-controls,
.viewer-toolbar,
.table-toolbar,
.pager,
.mode-buttons,
.source-buttons,
.registration-controls {
  display: flex;
  align-items: center;
  gap: 8px;
}

.button-row {
  margin-top: 10px;
}

.frame-controls {
  display: grid;
  grid-template-columns: 64px 1fr 64px;
}

.frame-meta {
  margin-top: 8px;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.45;
}

.candidate-meta {
  margin-top: 10px;
  border-top: 1px solid var(--line);
  padding-top: 8px;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.45;
}

.candidate-meta strong {
  color: var(--text);
}

.candidate-meta .candidate-appeared {
  color: var(--green);
}

.candidate-meta .candidate-disappeared {
  color: var(--red);
}

.viewer-panel {
  min-height: 520px;
  overflow: hidden;
}

.viewer-toolbar {
  justify-content: space-between;
  flex-wrap: wrap;
  padding: 10px;
  border-bottom: 1px solid var(--line);
}

.source-buttons {
  gap: 4px;
}

.source-buttons button {
  padding: 5px 8px;
}

.registration-controls {
  display: none;
  flex-wrap: wrap;
  gap: 6px;
  width: 100%;
}

.registration-controls.active {
  display: flex;
}

.registration-row {
  display: flex;
  align-items: center;
  gap: 4px;
  width: 100%;
  flex-wrap: wrap;
}

.control-label {
  min-width: 62px;
  color: var(--muted);
  font-size: 12px;
  font-weight: 650;
}

.registration-controls button {
  padding: 5px 8px;
}

.registration-controls label {
  min-width: 160px;
}

.registration-controls label.inline-check {
  display: flex;
  align-items: center;
  gap: 5px;
  min-width: auto;
}

.registration-controls label.inline-check input {
  width: auto;
}

.frame-info {
  color: var(--muted);
}

#mainCanvas {
  width: 100%;
  height: 520px;
  display: block;
  background: #10151c;
  cursor: crosshair;
}

.detail-list {
  display: grid;
  grid-template-columns: 130px 1fr;
  gap: 6px 10px;
  margin: 0 0 12px;
  font-size: 13px;
}

.detail-list dt {
  color: var(--muted);
}

.detail-list dd {
  margin: 0;
  overflow-wrap: anywhere;
}

.empty-state {
  color: var(--muted);
  padding: 10px 0;
}

.review-panel {
  display: grid;
  gap: 8px;
  border-top: 1px solid var(--line);
  padding-top: 12px;
}

.event-explain {
  margin-bottom: 8px;
  border: 1px solid #dde4ec;
  border-radius: 6px;
  background: #f6f8fa;
  color: var(--muted);
  font-size: 12px;
  line-height: 1.45;
  padding: 8px;
}

.crop-controls {
  margin-bottom: 8px;
}

.crop-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}

.crop-card {
  display: grid;
  gap: 0;
  padding: 0;
  overflow: visible;
  text-align: left;
  background: #f8fafc;
  border: 1px solid var(--line);
  border-radius: 6px;
}

.crop-card:hover,
.crop-card.active {
  border-color: var(--blue);
}

.crop-card.event-card {
  border-color: var(--yellow);
}

.crop-card canvas {
  width: 100%;
  aspect-ratio: 1;
  background: #111820;
  border-radius: 6px 6px 0 0;
  display: block;
}

.crop-card span {
  display: flex;
  justify-content: space-between;
  gap: 6px;
  padding: 6px 8px;
  color: var(--muted);
  font-size: 12px;
}

.crop-card strong,
.crop-card em {
  font-style: normal;
  color: var(--text);
}

.crop-card.before-card strong {
  color: var(--muted);
}

.crop-card.event-card strong {
  color: var(--yellow);
}

.hint {
  position: relative;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 15px;
  height: 15px;
  margin-left: 4px;
  border: 1px solid var(--line);
  border-radius: 50%;
  color: var(--muted);
  background: #fff;
  font-size: 10px;
  font-weight: 700;
  line-height: 1;
  cursor: help;
  vertical-align: text-top;
}

.hint::after {
  content: attr(data-tip);
  display: none;
  position: absolute;
  left: 0;
  top: 20px;
  z-index: 20;
  width: min(260px, 70vw);
  padding: 8px 9px;
  border-radius: 6px;
  background: rgba(20, 27, 36, 0.95);
  color: white;
  font-size: 12px;
  font-weight: 400;
  line-height: 1.35;
  box-shadow: 0 8px 20px rgba(20, 27, 36, 0.2);
}

.hint:hover::after,
.hint:focus::after {
  display: block;
}

.table-panel {
  margin: 0 18px 18px;
}

.table-toolbar {
  justify-content: space-between;
  padding: 10px;
  border-bottom: 1px solid var(--line);
}

.table-wrap {
  max-height: 330px;
  overflow: auto;
}

table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}

th,
td {
  padding: 7px 9px;
  border-bottom: 1px solid #e3e8ee;
  text-align: left;
  white-space: nowrap;
}

th {
  position: sticky;
  top: 0;
  z-index: 1;
  background: #f5f7fa;
  color: var(--muted);
}

tr:hover {
  background: #f2f7fc;
}

tr.selected {
  background: #e4f0fb;
}

.type-appeared {
  color: var(--green);
  font-weight: 650;
}

.type-disappeared {
  color: var(--red);
  font-weight: 650;
}

@media (max-width: 1180px) {
  .topbar,
  .workspace {
    grid-template-columns: 1fr;
  }

  .summary-grid {
    grid-template-columns: repeat(4, 1fr);
  }
}
"""


APP_JS = r"""(() => {
  const DATA = window.VIEWER_DATA;
  const byId = (id) => document.getElementById(id);
  const state = {
    currentFrame: DATA.frames.find((f) => f.exists)?.frame ?? DATA.frames[0]?.frame,
    mode: 'frame',
    filteredEvents: [],
    sortedEvents: [],
    page: 0,
    pageSize: 100,
    sortKey: 'event_frame',
    sortDir: 1,
    selectedEvent: null,
    imageSource: 'raw',
    registrationCompare: 'ref',
    registrationView: 'overlay',
    registrationAlpha: 0.5,
    showChangeCandidates: true,
    blinkTimer: null,
    view: { scale: 1, offsetX: 0, offsetY: 0, fitted: false },
    markers: [],
    dragging: false,
    dragStart: null,
    image: null,
    timelineCounts: {},
  };

  const reviewKey = `lattice-event-review:${location.pathname}`;
  let reviews = loadReviews();
  const imageCache = new Map();
  const frames = DATA.frames;
  const frameMap = new Map(frames.map((frame) => [frame.frame, frame]));
  const eventById = new Map(DATA.events.map((event) => [event.event_id, event]));
  const canvas = byId('mainCanvas');
  const ctx = canvas.getContext('2d');
  const timelineCanvas = byId('timelineCanvas');
  const timelineCtx = timelineCanvas.getContext('2d');
  const timelineTip = byId('timelineTip');

  function loadReviews() {
    try {
      return JSON.parse(localStorage.getItem(reviewKey) || '{}');
    } catch {
      return {};
    }
  }

  function saveReviews() {
    localStorage.setItem(reviewKey, JSON.stringify(reviews));
  }

  function num(value, fallback = null) {
    if (value === '' || value === null || value === undefined) return fallback;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : fallback;
  }

  function fmt(value, digits = 3) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '-';
    return Number(value).toFixed(digits);
  }

  function escapeHtml(value) {
    return String(value ?? '').replace(/[&<>"']/g, (char) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    }[char]));
  }

  const TOOLTIP_TEXT = {
    event_id: '事件编号。只是列表里的唯一 ID，方便引用和人工复核。',
    site_id: '白点位置对应的 site 编号。site 是把多帧检测到的相近白点聚类到参考坐标系后得到的位置。',
    event_type: '事件类型。appeared 表示白点从无到有，disappeared 表示白点从有到无。',
    event_frame: 'after_frames 的第一帧。程序把事件记在这里，表示从这一帧开始，新状态已经进入稳定窗口。',
    before_frames: 'event_frame 之前的稳定帧。appeared 事件中这里应当没有白点；disappeared 事件中这里应当有白点。',
    after_frames: '从 event_frame 开始的稳定帧。appeared 事件中这里应当有白点；disappeared 事件中这里应当没有白点。',
    confidence: '事件判定窗口内的平均占位置信度。越接近 1，说明 before/after 的有无判断越清楚。',
    registration_cc: '事件帧的配准相关性指标，来自 OpenCV ECC。越接近 1，说明当前帧和用于配准的 anchor/上一可靠帧在图像强度上越吻合；偏低表示这帧的坐标对齐更不可靠。',
    x_ref: '该事件在参考坐标系中的 x 坐标。所有帧对齐后都用这套坐标。',
    y_ref: '该事件在参考坐标系中的 y 坐标。所有帧对齐后都用这套坐标。',
    before: 'before 稳定窗口中的一帧。',
    event: 'after 窗口的第一帧，也就是 event_frame。',
    after: 'after 稳定窗口中 event_frame 之后的帧。',
  };

  function hintHtml(key, overrideText = null) {
    const text = overrideText ?? TOOLTIP_TEXT[key];
    if (!text) return '';
    return ` <span class="hint" tabindex="0" data-tip="${escapeHtml(text)}">?</span>`;
  }

  function labelHtml(key) {
    return `${escapeHtml(key)}${hintHtml(key)}`;
  }

  function setStatus(text) {
    byId('statusLine').textContent = text;
  }

  function resizeCanvas(canvasEl) {
    const rect = canvasEl.getBoundingClientRect();
    const width = Math.max(320, Math.floor(rect.width));
    const height = Math.max(120, Math.floor(rect.height));
    if (canvasEl.width !== width || canvasEl.height !== height) {
      canvasEl.width = width;
      canvasEl.height = height;
      return true;
    }
    return false;
  }

  function initSummary() {
    byId('sumFrames').textContent = DATA.summary.frame_count ?? frames.filter((f) => f.exists).length;
    byId('sumSites').textContent = DATA.summary.site_count ?? '-';
    byId('sumEvents').textContent = DATA.summary.event_count ?? DATA.events.length;
    byId('sumAppeared').textContent = DATA.summary.appeared_count ?? DATA.events.filter((e) => e.event_type === 'appeared').length;
    byId('sumDisappeared').textContent = DATA.summary.disappeared_count ?? DATA.events.filter((e) => e.event_type === 'disappeared').length;
    byId('sumMinCc').textContent = fmt(DATA.derived.min_registration_cc, 4);
    byId('sumMissing').textContent = DATA.summary.missing_frame_count ?? frames.filter((f) => !f.exists).length;
  }

  function initFilters() {
    const first = DATA.derived.start_frame;
    const last = DATA.derived.end_frame;
    byId('frameStart').value = first;
    byId('frameEnd').value = last;
    byId('currentFrameInput').value = state.currentFrame;
  }

  function getFilters() {
    return {
      frameStart: num(byId('frameStart').value, DATA.derived.start_frame),
      frameEnd: num(byId('frameEnd').value, DATA.derived.end_frame),
      showAppeared: byId('showAppeared').checked,
      showDisappeared: byId('showDisappeared').checked,
      confidenceMin: num(byId('confidenceMin').value, 0),
      ccMin: num(byId('ccMin').value, 0),
      siteId: num(byId('siteIdFilter').value, null),
      xMin: num(byId('xMin').value, null),
      xMax: num(byId('xMax').value, null),
      yMin: num(byId('yMin').value, null),
      yMax: num(byId('yMax').value, null),
      maxPerFrame: num(byId('maxPerFrame').value, null),
    };
  }

  function eventPasses(event, filters) {
    if (event.event_frame < filters.frameStart || event.event_frame > filters.frameEnd) return false;
    if (event.event_type === 'appeared' && !filters.showAppeared) return false;
    if (event.event_type === 'disappeared' && !filters.showDisappeared) return false;
    if (event.confidence < filters.confidenceMin) return false;
    if ((event.registration_cc ?? 0) < filters.ccMin) return false;
    if (filters.siteId !== null && event.site_id !== filters.siteId) return false;
    if (filters.xMin !== null && event.x_ref < filters.xMin) return false;
    if (filters.xMax !== null && event.x_ref > filters.xMax) return false;
    if (filters.yMin !== null && event.y_ref < filters.yMin) return false;
    if (filters.yMax !== null && event.y_ref > filters.yMax) return false;
    if (filters.maxPerFrame !== null) {
      const rawTotal = DATA.eventsByFrame[String(event.event_frame)]?.total_events ?? 0;
      if (rawTotal > filters.maxPerFrame) return false;
    }
    return true;
  }

  function applyFilters() {
    const filters = getFilters();
    state.filteredEvents = DATA.events.filter((event) => eventPasses(event, filters));
    state.page = 0;
    rebuildTimelineCounts();
    sortEvents();
    byId('sumFiltered').textContent = state.filteredEvents.length;
    drawTimeline();
    renderTable();
    drawMain();
    updateFrameMeta();
  }

  function resetFilters() {
    byId('frameStart').value = DATA.derived.start_frame;
    byId('frameEnd').value = DATA.derived.end_frame;
    byId('showAppeared').checked = true;
    byId('showDisappeared').checked = true;
    byId('confidenceMin').value = 0;
    byId('ccMin').value = 0;
    byId('siteIdFilter').value = '';
    byId('xMin').value = '';
    byId('xMax').value = '';
    byId('yMin').value = '';
    byId('yMax').value = '';
    byId('maxPerFrame').value = '';
    applyFilters();
  }

  function rebuildTimelineCounts() {
    const counts = {};
    for (const frame of frames) {
      counts[frame.frame] = {
        frame: frame.frame,
        appeared_count: 0,
        disappeared_count: 0,
        total_events: 0,
        registration_cc: frame.registration_cc,
        exists: frame.exists,
        missing: frame.missing,
      };
    }
    for (const event of state.filteredEvents) {
      const item = counts[event.event_frame];
      if (!item) continue;
      if (event.event_type === 'appeared') item.appeared_count += 1;
      if (event.event_type === 'disappeared') item.disappeared_count += 1;
      item.total_events += 1;
    }
    state.timelineCounts = counts;
  }

  function sortEvents() {
    const dir = state.sortDir;
    const key = state.sortKey;
    state.sortedEvents = [...state.filteredEvents].sort((a, b) => {
      const av = a[key];
      const bv = b[key];
      if (typeof av === 'string' || typeof bv === 'string') {
        return String(av).localeCompare(String(bv)) * dir;
      }
      return ((av ?? -Infinity) - (bv ?? -Infinity)) * dir;
    });
  }

  function setSort(key) {
    if (state.sortKey === key) {
      state.sortDir *= -1;
    } else {
      state.sortKey = key;
      state.sortDir = key === 'confidence' ? -1 : 1;
    }
    sortEvents();
    renderTable();
  }

  function renderTable() {
    const body = byId('eventTableBody');
    const start = state.page * state.pageSize;
    const rows = state.sortedEvents.slice(start, start + state.pageSize);
    body.innerHTML = rows.map((event) => {
      const review = reviews[event.event_id]?.status ?? 'not_reviewed';
      const selected = state.selectedEvent?.event_id === event.event_id ? ' class="selected"' : '';
      return `<tr${selected} data-event-id="${event.event_id}">
        <td>${event.event_id}</td>
        <td>${event.event_frame}</td>
        <td class="type-${event.event_type}">${event.event_type}</td>
        <td>${event.site_id}</td>
        <td>${fmt(event.x_ref, 1)}</td>
        <td>${fmt(event.y_ref, 1)}</td>
        <td>${fmt(event.confidence, 4)}</td>
        <td>${fmt(event.registration_cc, 4)}</td>
        <td>${escapeHtml(review)}</td>
      </tr>`;
    }).join('');
    body.querySelectorAll('tr').forEach((row) => {
      row.addEventListener('click', () => {
        const event = eventById.get(Number(row.dataset.eventId));
        if (event) selectEvent(event, true);
      });
    });
    const totalPages = Math.max(1, Math.ceil(state.sortedEvents.length / state.pageSize));
    byId('pageInfo').textContent = `${state.page + 1} / ${totalPages}`;
  }

  function changePage(delta) {
    const totalPages = Math.max(1, Math.ceil(state.sortedEvents.length / state.pageSize));
    state.page = Math.max(0, Math.min(totalPages - 1, state.page + delta));
    renderTable();
  }

  function frameImagePath(frame, source = 'raw') {
    const item = frameMap.get(frame);
    if (source === 'enhanced') return item?.enhanced_image ?? item?.image ?? null;
    return item?.image ?? null;
  }

  function loadFrameImage(frame, source = null) {
    const resolvedSource = source ?? (state.imageSource === 'enhanced' ? 'enhanced' : 'raw');
    const path = frameImagePath(frame, resolvedSource);
    if (!path) return Promise.resolve(null);
    if (imageCache.has(path)) return imageCache.get(path);
    const promise = new Promise((resolve) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => resolve(null);
      image.src = path;
    });
    imageCache.set(path, promise);
    return promise;
  }

  function resetViewForImage(image) {
    if (!image) {
      state.view = { scale: 1, offsetX: 0, offsetY: 0, fitted: false };
      return;
    }
    resizeCanvas(canvas);
    const scale = Math.min(canvas.width / image.width, canvas.height / image.height) * 0.96;
    state.view = {
      scale,
      offsetX: (canvas.width - image.width * scale) / 2,
      offsetY: (canvas.height - image.height * scale) / 2,
      fitted: true,
    };
  }

  function imageToScreen(x, y) {
    return {
      x: x * state.view.scale + state.view.offsetX,
      y: y * state.view.scale + state.view.offsetY,
    };
  }

  function screenToImage(x, y) {
    return {
      x: (x - state.view.offsetX) / state.view.scale,
      y: (y - state.view.offsetY) / state.view.scale,
    };
  }

  function centerOnEvent(event) {
    if (!state.image) return;
    const fitScale = Math.min(canvas.width / state.image.width, canvas.height / state.image.height) * 0.96;
    const scale = Math.max(state.view.scale, fitScale * 2.2);
    state.view.scale = Math.min(scale, 16);
    state.view.offsetX = canvas.width / 2 - event.x_ref * state.view.scale;
    state.view.offsetY = canvas.height / 2 - event.y_ref * state.view.scale;
  }

  function drawSourceImage(ctxTarget, rawImage, enhancedImage, x, y, width, height, sx = 0, sy = 0, sw = null, sh = null) {
    const sourceMode = state.imageSource;
    const sourceWidth = sw ?? rawImage?.width ?? enhancedImage?.width ?? 0;
    const sourceHeight = sh ?? rawImage?.height ?? enhancedImage?.height ?? 0;
    if (sourceMode === 'enhanced' && enhancedImage) {
      ctxTarget.drawImage(enhancedImage, sx, sy, sourceWidth, sourceHeight, x, y, width, height);
      return;
    }
    if (sourceMode === 'split' && rawImage && enhancedImage) {
      const leftWidth = Math.floor(width / 2);
      const rightWidth = width - leftWidth;
      const sourceLeftWidth = sourceWidth / 2;
      ctxTarget.drawImage(rawImage, sx, sy, sourceLeftWidth, sourceHeight, x, y, leftWidth, height);
      ctxTarget.drawImage(
        enhancedImage,
        sx + sourceLeftWidth,
        sy,
        sourceWidth - sourceLeftWidth,
        sourceHeight,
        x + leftWidth,
        y,
        rightWidth,
        height
      );
      ctxTarget.save();
      ctxTarget.strokeStyle = 'rgba(40,104,168,0.95)';
      ctxTarget.lineWidth = 1;
      ctxTarget.beginPath();
      ctxTarget.moveTo(x + leftWidth + 0.5, y);
      ctxTarget.lineTo(x + leftWidth + 0.5, y + height);
      ctxTarget.stroke();
      ctxTarget.restore();
      return;
    }
    const fallback = rawImage ?? enhancedImage;
    if (fallback) ctxTarget.drawImage(fallback, sx, sy, sourceWidth, sourceHeight, x, y, width, height);
  }

  function drawSourceLabels(ctxTarget, width, height) {
    if (state.imageSource !== 'split') return;
    ctxTarget.save();
    ctxTarget.font = '12px system-ui';
    ctxTarget.fillStyle = 'rgba(20,27,36,0.76)';
    ctxTarget.fillRect(10, 10, 48, 22);
    ctxTarget.fillRect(Math.max(10, width / 2 + 10), 10, 82, 22);
    ctxTarget.fillStyle = '#fff';
    ctxTarget.fillText('Raw', 20, 25);
    ctxTarget.fillText('Enhanced', Math.max(20, width / 2 + 20), 25);
    ctxTarget.restore();
  }

  function sourceForRegistration() {
    return state.imageSource === 'enhanced' ? 'enhanced' : 'raw';
  }

  function previousAvailableFrame(frame) {
    const available = frames.filter((item) => item.exists && item.frame < frame).map((item) => item.frame);
    return available.length ? available[available.length - 1] : null;
  }

  function comparisonFrame() {
    if (state.registrationCompare === 'prev') {
      return previousAvailableFrame(state.currentFrame) ?? DATA.derived.reference_frame_asset ?? frames.find((f) => f.exists)?.frame;
    }
    return DATA.derived.reference_frame_asset ?? frames.find((f) => f.exists)?.frame;
  }

  function grayscaleFromImage(image) {
    const offscreen = document.createElement('canvas');
    offscreen.width = image.width;
    offscreen.height = image.height;
    const offCtx = offscreen.getContext('2d');
    offCtx.drawImage(image, 0, 0);
    const imageData = offCtx.getImageData(0, 0, image.width, image.height);
    const data = imageData.data;
    const gray = new Uint8ClampedArray(image.width * image.height);
    for (let index = 0, pixel = 0; index < data.length; index += 4, pixel += 1) {
      gray[pixel] = Math.round(0.299 * data[index] + 0.587 * data[index + 1] + 0.114 * data[index + 2]);
    }
    return gray;
  }

  function buildRegistrationCanvas(baseImage, currentImage, viewMode) {
    const width = currentImage.width;
    const height = currentImage.height;
    const offscreen = document.createElement('canvas');
    offscreen.width = width;
    offscreen.height = height;
    const offCtx = offscreen.getContext('2d');

    if (viewMode === 'blink') {
      const showCurrent = Math.floor(Date.now() / 650) % 2 === 0;
      offCtx.drawImage(showCurrent ? currentImage : baseImage, 0, 0);
      return { canvas: offscreen, label: showCurrent ? 'current' : 'compare' };
    }

    if (viewMode === 'checker') {
      const tile = 36;
      offCtx.drawImage(baseImage, 0, 0);
      offCtx.save();
      offCtx.beginPath();
      for (let y = 0; y < height; y += tile) {
        for (let x = 0; x < width; x += tile) {
          if (((x / tile) + (y / tile)) % 2 === 0) offCtx.rect(x, y, tile, tile);
        }
      }
      offCtx.clip();
      offCtx.drawImage(currentImage, 0, 0);
      offCtx.restore();
      return { canvas: offscreen, label: 'checker' };
    }

    const baseGray = grayscaleFromImage(baseImage);
    const currentGray = grayscaleFromImage(currentImage);
    const output = offCtx.createImageData(width, height);
    const out = output.data;
    const alpha = state.registrationAlpha;
    for (let pixel = 0, index = 0; pixel < baseGray.length; pixel += 1, index += 4) {
      const base = baseGray[pixel];
      const current = currentGray[pixel];
      if (viewMode === 'difference') {
        const diff = Math.min(255, Math.abs(base - current) * 2.5);
        out[index] = diff;
        out[index + 1] = diff;
        out[index + 2] = diff;
      } else {
        out[index] = Math.min(255, base * (2.0 - alpha));
        out[index + 1] = Math.min(255, current * (1.0 + alpha));
        out[index + 2] = Math.min(255, Math.min(base, current) * 0.35);
      }
      out[index + 3] = 255;
    }
    offCtx.putImageData(output, 0, 0);
    return { canvas: offscreen, label: viewMode === 'difference' ? 'difference' : 'overlay' };
  }

  function drawRegistrationLabels(baseFrame, currentFrame, label) {
    ctx.save();
    ctx.font = '12px system-ui';
    ctx.fillStyle = 'rgba(20,27,36,0.80)';
    const text = `compare ${baseFrame} -> current ${currentFrame} | ${label}`;
    const width = Math.min(canvas.width - 20, Math.max(280, ctx.measureText(text).width + 20));
    ctx.fillRect(10, 10, width, 24);
    ctx.fillStyle = '#fff';
    ctx.fillText(text, 20, 27);
    ctx.restore();
  }

  function currentFrameEvents() {
    return state.filteredEvents.filter((event) => event.event_frame === state.currentFrame);
  }

  function currentFrameCandidates() {
    return DATA.changeCandidates?.[String(state.currentFrame)] ?? [];
  }

  function candidateColor(candidate) {
    if (candidate.event_type === 'appeared') return { stroke: '#1f9d55', fill: 'rgba(31,157,85,0.10)' };
    return { stroke: '#d13b31', fill: 'rgba(209,59,49,0.10)' };
  }

  function eventWindowFrames(event) {
    const before = parseFrameList(event.before_frames);
    const after = parseFrameList(event.after_frames);
    const stableLen = DATA.summary.config?.stable_len ?? Math.max(before.length, after.length, 3);
    const beforeFrames = before.length
      ? before
      : Array.from({ length: stableLen }, (_, index) => event.event_frame - stableLen + index);
    const afterFrames = after.length
      ? after
      : Array.from({ length: stableLen }, (_, index) => event.event_frame + index);
    const result = [];
    const seen = new Set();
    const pushFrame = (frame, role) => {
      if (!Number.isFinite(frame) || seen.has(frame)) return;
      const resolvedRole = frame === event.event_frame ? 'event' : role;
      seen.add(frame);
      result.push({ frame, role: resolvedRole });
    };
    beforeFrames.forEach((frame) => pushFrame(frame, 'before'));
    afterFrames.forEach((frame) => pushFrame(frame, 'after'));
    pushFrame(event.event_frame, 'event');
    return result.sort((a, b) => a.frame - b.frame);
  }

  function selectedEventRoleForFrame(event, frame) {
    if (!event) return null;
    return eventWindowFrames(event).find((item) => item.frame === frame)?.role ?? null;
  }

  function eventStateText(event) {
    const beforeState = event.event_type === 'appeared' ? 'absent' : 'present';
    const afterState = event.event_type === 'appeared' ? 'present' : 'absent';
    return `${event.event_type}: before ${beforeState}, after ${afterState}`;
  }

  function eventColor(event) {
    const low = event.confidence < 0.8 || (event.registration_cc ?? 0) < 0.7;
    if (low) return { stroke: '#d6a300', fill: 'rgba(214,163,0,0.22)' };
    if (event.event_type === 'appeared') return { stroke: '#1f9d55', fill: 'rgba(31,157,85,0.22)' };
    return { stroke: '#d13b31', fill: 'rgba(209,59,49,0.20)' };
  }

  async function drawMain() {
    if (state.blinkTimer) {
      clearTimeout(state.blinkTimer);
      state.blinkTimer = null;
    }
    resizeCanvas(canvas);
    state.markers = [];
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (state.mode === 'registration') {
      await drawRegistration();
      return;
    }

    if (state.mode === 'spatial') {
      await drawSpatial();
      return;
    }

    const rawImage = await loadFrameImage(state.currentFrame, 'raw');
    const enhancedImage = await loadFrameImage(state.currentFrame, 'enhanced');
    const image = rawImage ?? enhancedImage;
    state.image = image;
    if (!image) {
      drawMissingFrame();
      return;
    }
    if (!state.view.fitted) resetViewForImage(image);

    ctx.save();
    ctx.setTransform(state.view.scale, 0, 0, state.view.scale, state.view.offsetX, state.view.offsetY);
    ctx.imageSmoothingEnabled = true;
    drawSourceImage(ctx, rawImage, enhancedImage, 0, 0, image.width, image.height);
    ctx.restore();
    drawSourceLabels(ctx, canvas.width, canvas.height);

    const events = currentFrameEvents();
    let selectedDrawn = false;
    for (const event of events) {
      if (state.selectedEvent?.event_id === event.event_id) selectedDrawn = true;
      drawEventMarker(event);
    }
    const selectedRole = selectedEventRoleForFrame(state.selectedEvent, state.currentFrame);
    if (state.selectedEvent && selectedRole && !selectedDrawn) {
      drawEventMarker(state.selectedEvent, { pinned: true });
    }
    const selectedInfo = selectedRole ? ` | selected ${selectedRole}` : '';
    byId('frameInfo').textContent = `frame ${state.currentFrame} | events ${events.length}${selectedInfo}`;
  }

  async function drawRegistration() {
    const baseFrame = comparisonFrame();
    const source = sourceForRegistration();
    const baseImage = await loadFrameImage(baseFrame, source);
    const currentImage = await loadFrameImage(state.currentFrame, source);
    state.image = currentImage ?? baseImage;
    if (!baseImage || !currentImage) {
      drawMissingFrame();
      return;
    }
    if (!state.view.fitted) resetViewForImage(currentImage);

    const rendered = buildRegistrationCanvas(baseImage, currentImage, state.registrationView);
    ctx.save();
    ctx.setTransform(state.view.scale, 0, 0, state.view.scale, state.view.offsetX, state.view.offsetY);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(rendered.canvas, 0, 0);
    ctx.restore();
    drawRegistrationLabels(baseFrame, state.currentFrame, `${rendered.label} | ${source}`);

    const qc = DATA.registrationQc[String(state.currentFrame)] ?? {};
    const candidates = state.registrationCompare === 'prev' && state.showChangeCandidates
      ? currentFrameCandidates()
      : [];
    for (const candidate of candidates) drawCandidateMarker(candidate);
    byId('frameInfo').textContent = [
      `registration ${state.registrationCompare}`,
      `frame ${state.currentFrame}`,
      `anchor ${qc.anchor_frame ?? '-'}`,
      `reliable ${qc.reliable === true ? 'yes' : 'no'}`,
      `cc ${fmt(qc.cc, 4)}`,
      `dot_rmse ${fmt(qc.dot_rmse, 3)}`,
      `inliers ${qc.dot_inliers ?? '-'}`,
      `prev_residual ${fmt(qc.prev_residual, 3)}`,
      `candidates ${candidates.length}`,
    ].join(' | ');

    if (state.registrationView === 'blink') {
      state.blinkTimer = setTimeout(() => {
        state.blinkTimer = null;
        if (state.mode === 'registration' && state.registrationView === 'blink') drawMain();
      }, 650);
    }
  }

  function drawMissingFrame() {
    ctx.fillStyle = '#10151c';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#d8dee7';
    ctx.font = '16px system-ui';
    ctx.fillText(`frame ${state.currentFrame} missing or no image asset`, 24, 40);
    byId('frameInfo').textContent = `frame ${state.currentFrame} | missing`;
  }

  function drawEventMarker(event, options = {}) {
    const point = imageToScreen(event.x_ref, event.y_ref);
    const selected = state.selectedEvent?.event_id === event.event_id;
    const radius = options.pinned ? 13 : (selected ? 11 : 7);
    const color = eventColor(event);
    ctx.save();
    if (options.pinned) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = options.pinned ? 'rgba(255,255,255,0.08)' : color.fill;
    ctx.strokeStyle = color.stroke;
    ctx.lineWidth = selected ? 3 : 2;
    ctx.fill();
    ctx.stroke();
    ctx.restore();
    state.markers.push({ event, sx: point.x, sy: point.y, radius: radius + 4 });
  }

  function drawCandidateMarker(candidate) {
    const point = imageToScreen(candidate.x_ref, candidate.y_ref);
    const color = candidateColor(candidate);
    const radius = 4 + Math.min(5, Math.max(0, Number(candidate.confidence ?? 0) * 5));
    ctx.save();
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = color.fill;
    ctx.strokeStyle = color.stroke;
    ctx.lineWidth = 1.5;
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  async function drawSpatial() {
    const refFrame = DATA.derived.reference_frame_asset ?? frames.find((f) => f.exists)?.frame;
    const rawImage = await loadFrameImage(refFrame, 'raw');
    const enhancedImage = await loadFrameImage(refFrame, 'enhanced');
    const image = rawImage ?? enhancedImage;
    state.image = image;
    if (!image) {
      drawMissingFrame();
      return;
    }
    if (!state.view.fitted) resetViewForImage(image);
    ctx.save();
    ctx.setTransform(state.view.scale, 0, 0, state.view.scale, state.view.offsetX, state.view.offsetY);
    drawSourceImage(ctx, rawImage, enhancedImage, 0, 0, image.width, image.height);
    ctx.restore();
    drawSourceLabels(ctx, canvas.width, canvas.height);

    const groups = new Map();
    for (const event of state.filteredEvents) {
      const key = `${Math.round(event.x_ref / 3) * 3},${Math.round(event.y_ref / 3) * 3},${event.event_type}`;
      if (!groups.has(key)) groups.set(key, { event, count: 0, confidence: 0 });
      const item = groups.get(key);
      item.count += 1;
      item.confidence += event.confidence;
    }
    for (const item of groups.values()) {
      const event = item.event;
      const point = imageToScreen(event.x_ref, event.y_ref);
      const avgConfidence = item.confidence / item.count;
      const radius = Math.min(18, 4 + Math.sqrt(item.count) * 2);
      const alpha = Math.max(0.25, Math.min(0.85, avgConfidence));
      const stroke = event.event_type === 'appeared' ? '#1f9d55' : '#d13b31';
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.beginPath();
      ctx.arc(point.x, point.y, radius, 0, Math.PI * 2);
      ctx.fillStyle = event.event_type === 'appeared' ? 'rgba(31,157,85,0.35)' : 'rgba(209,59,49,0.32)';
      ctx.strokeStyle = stroke;
      ctx.lineWidth = state.selectedEvent?.event_id === event.event_id ? 3 : 1.5;
      ctx.fill();
      ctx.stroke();
      ctx.restore();
      state.markers.push({ event, sx: point.x, sy: point.y, radius: radius + 4 });
    }
    byId('frameInfo').textContent = `spatial overview | events ${state.filteredEvents.length} | groups ${groups.size}`;
  }

  function hitMarker(x, y) {
    let best = null;
    let bestDist = Infinity;
    for (const marker of state.markers) {
      const dist = Math.hypot(marker.sx - x, marker.sy - y);
      if (dist <= marker.radius && dist < bestDist) {
        best = marker.event;
        bestDist = dist;
      }
    }
    return best;
  }

  function updateCropSelection() {
    document.querySelectorAll('.crop-card').forEach((card) => {
      card.classList.toggle('active', Number(card.dataset.frame) === state.currentFrame);
    });
  }

  function setCurrentFrame(frame, options = {}) {
    const clamped = Math.max(DATA.derived.start_frame, Math.min(DATA.derived.end_frame, Number(frame)));
    state.currentFrame = clamped;
    byId('currentFrameInput').value = clamped;
    const item = frameMap.get(clamped);
    if (!item?.exists) {
      setStatus(`frame ${clamped} missing`);
    } else {
      setStatus(`frame ${clamped}`);
    }
    if (!options.keepView) state.view.fitted = false;
    loadFrameImage(clamped).then((image) => {
      if (image) {
        state.image = image;
        if (!options.keepView) resetViewForImage(image);
        if (options.centerEvent) centerOnEvent(options.centerEvent);
      }
      drawMain();
    });
    updateFrameMeta();
    updateCropSelection();
  }

  function moveFrame(delta) {
    const available = frames.filter((f) => f.exists).map((f) => f.frame);
    let index = available.findIndex((frame) => frame >= state.currentFrame);
    if (index < 0) index = available.length - 1;
    let nextIndex = index;
    if (delta > 0) {
      nextIndex = available[index] === state.currentFrame ? index + 1 : index;
    } else if (delta < 0) {
      nextIndex = available[index] === state.currentFrame ? index - 1 : index - 1;
    }
    nextIndex = Math.max(0, Math.min(available.length - 1, nextIndex));
    setCurrentFrame(available[nextIndex] ?? state.currentFrame);
  }

  function selectEvent(event, jumpToFrame = false) {
    state.selectedEvent = event;
    if (jumpToFrame) {
      if (state.mode === 'spatial') {
        state.mode = 'frame';
        byId('modeFrame').classList.add('active');
        byId('modeSpatial').classList.remove('active');
      }
      setCurrentFrame(event.event_frame, { centerEvent: event });
    } else {
      drawMain();
    }
    renderDetail();
    renderTable();
  }

  function clearSelection() {
    state.selectedEvent = null;
    renderDetail();
    renderTable();
    drawMain();
  }

  function renderDetail() {
    const event = state.selectedEvent;
    const list = byId('detailList');
    if (!event) {
      byId('detailEmpty').style.display = 'block';
      list.innerHTML = '';
      clearCrops();
      return;
    }
    byId('detailEmpty').style.display = 'none';
    const fields = [
      ['event_id', event.event_id],
      ['site_id', event.site_id],
      ['event_type', event.event_type],
      ['event_frame', event.event_frame],
      ['x_ref', fmt(event.x_ref, 3)],
      ['y_ref', fmt(event.y_ref, 3)],
      ['confidence', fmt(event.confidence, 4)],
      ['registration_cc', fmt(event.registration_cc, 4)],
      ['before_frames', event.before_frames || '-'],
      ['after_frames', event.after_frames || '-'],
    ];
    list.innerHTML = fields.map(([key, value]) => `<dt>${labelHtml(key)}</dt><dd>${escapeHtml(value)}</dd>`).join('');
    byId('eventExplain').innerHTML = `${escapeHtml(eventStateText(event))}${hintHtml('event_frame')}`;
    const review = reviews[event.event_id] ?? { status: 'not_reviewed', note: '' };
    byId('reviewStatus').value = review.status;
    byId('reviewNote').value = review.note ?? '';
    drawCrops(event);
  }

  function parseFrameList(value) {
    return String(value ?? '').split('|').map((part) => Number(part)).filter(Number.isFinite);
  }

  async function drawCrops(event) {
    const cropGrid = byId('cropGrid');
    const framesToDraw = eventWindowFrames(event);
    cropGrid.innerHTML = framesToDraw.map((item, index) => {
      const roleTip = TOOLTIP_TEXT[item.role] ?? '';
      return `<button type="button" class="crop-card ${item.role}-card" data-frame="${item.frame}" data-index="${index}">
        <canvas width="180" height="180"></canvas>
        <span><strong>${escapeHtml(item.role)}${hintHtml(item.role, roleTip)}</strong><em>${item.frame}</em></span>
      </button>`;
    }).join('');
    cropGrid.querySelectorAll('.crop-card').forEach((card) => {
      card.addEventListener('click', () => jumpToEventFrame(Number(card.dataset.frame), event));
    });
    updateCropSelection();
    const canvases = cropGrid.querySelectorAll('canvas');
    for (const [index, canvasEl] of canvases.entries()) {
      const item = framesToDraw[index];
      await drawCrop(canvasEl, item.frame, event, item.role);
    }
  }

  function jumpToEventFrame(frame, event) {
    if (state.mode !== 'frame') {
      state.mode = 'frame';
      byId('modeFrame').classList.add('active');
      byId('modeSpatial').classList.remove('active');
    }
    setCurrentFrame(frame, { centerEvent: event });
  }

  async function drawCrop(cropCanvas, frame, event, role) {
    const cropCtx = cropCanvas.getContext('2d');
    cropCtx.clearRect(0, 0, cropCanvas.width, cropCanvas.height);
    cropCtx.fillStyle = '#111820';
    cropCtx.fillRect(0, 0, cropCanvas.width, cropCanvas.height);
    const rawImage = await loadFrameImage(frame, 'raw');
    const enhancedImage = await loadFrameImage(frame, 'enhanced');
    const image = rawImage ?? enhancedImage;
    if (!image) {
      cropCtx.fillStyle = '#d8dee7';
      cropCtx.font = '12px system-ui';
      cropCtx.fillText('missing', 10, 22);
      return;
    }
    const localZoom = num(byId('cropZoom').value, 1.5);
    const size = Math.max(28, Math.round(144 / Math.max(1, localZoom)));
    const sx = Math.max(0, Math.min(image.width - size, event.x_ref - size / 2));
    const sy = Math.max(0, Math.min(image.height - size, event.y_ref - size / 2));
    drawSourceImage(cropCtx, rawImage, enhancedImage, 0, 0, cropCanvas.width, cropCanvas.height, sx, sy, size, size);
    const cx = (event.x_ref - sx) / size * cropCanvas.width;
    const cy = (event.y_ref - sy) / size * cropCanvas.height;
    cropCtx.beginPath();
    cropCtx.arc(cx, cy, role === 'event' ? 15 : 12, 0, Math.PI * 2);
    cropCtx.strokeStyle = event.event_type === 'appeared' ? '#1f9d55' : '#d13b31';
    cropCtx.lineWidth = role === 'event' ? 3 : 2;
    cropCtx.stroke();
    cropCtx.beginPath();
    cropCtx.moveTo(cx - 10, cy);
    cropCtx.lineTo(cx + 10, cy);
    cropCtx.moveTo(cx, cy - 10);
    cropCtx.lineTo(cx, cy + 10);
    cropCtx.stroke();
  }

  function clearCrops() {
    byId('eventExplain').textContent = 'Select an event to inspect its stable before and after frames.';
    byId('cropGrid').innerHTML = '';
  }

  function saveCurrentReview() {
    const event = state.selectedEvent;
    if (!event) return;
    reviews[event.event_id] = {
      status: byId('reviewStatus').value,
      note: byId('reviewNote').value,
    };
    saveReviews();
    renderTable();
  }

  function setReviewStatus(status) {
    if (!state.selectedEvent) return;
    byId('reviewStatus').value = status;
    saveCurrentReview();
  }

  function exportReviewCsv() {
    const rows = [[
      'event_id',
      'site_id',
      'event_frame',
      'event_type',
      'x_ref',
      'y_ref',
      'confidence',
      'review_status',
      'note',
    ]];
    for (const event of DATA.events) {
      const review = reviews[event.event_id] ?? { status: 'not_reviewed', note: '' };
      rows.push([
        event.event_id,
        event.site_id,
        event.event_frame,
        event.event_type,
        event.x_ref,
        event.y_ref,
        event.confidence,
        review.status,
        review.note ?? '',
      ]);
    }
    const csv = rows.map((row) => row.map(csvCell).join(',')).join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'reviewed_events.csv';
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  function csvCell(value) {
    const text = String(value ?? '');
    if (/[",\n]/.test(text)) return `"${text.replace(/"/g, '""')}"`;
    return text;
  }

  function updateFrameMeta() {
    const frame = frameMap.get(state.currentFrame);
    const counts = state.timelineCounts[state.currentFrame] ?? DATA.eventsByFrame[String(state.currentFrame)];
    const qc = DATA.registrationQc[String(state.currentFrame)] ?? {};
    const cc = qc.cc ?? frame?.registration_cc ?? null;
    byId('frameMeta').innerHTML = [
      `frame: ${state.currentFrame}`,
      `events: ${counts?.total_events ?? 0}`,
      `appeared: ${counts?.appeared_count ?? 0}`,
      `disappeared: ${counts?.disappeared_count ?? 0}`,
      `reliable: ${qc.reliable === true ? 'yes' : 'no'}`,
      `anchor_frame: ${qc.anchor_frame ?? '-'}`,
      `registration_cc: ${fmt(cc, 4)}`,
      `dot_inliers: ${qc.dot_inliers ?? '-'}`,
      `dot_rmse: ${fmt(qc.dot_rmse, 3)}`,
      `prev_residual: ${fmt(qc.prev_residual, 3)}`,
      `neighbor_dx/dy: ${fmt(qc.neighbor_dx, 2)} / ${fmt(qc.neighbor_dy, 2)}`,
      `neighbor_translation: ${fmt(qc.neighbor_translation, 2)}`,
      `visible_fraction: ${fmt(qc.visible_fraction, 3)}`,
      `dx/dy: ${fmt(qc.dx, 2)} / ${fmt(qc.dy, 2)}`,
      frame?.missing ? 'status: missing' : 'status: available',
    ].join('<br>');

    const candidates = currentFrameCandidates();
    const appeared = candidates.filter((item) => item.event_type === 'appeared');
    const disappeared = candidates.filter((item) => item.event_type === 'disappeared');
    const top = candidates.slice(0, 8).map((item) => {
      const cls = item.event_type === 'appeared' ? 'candidate-appeared' : 'candidate-disappeared';
      const label = item.event_type === 'appeared' ? '+' : '-';
      return `<span class="${cls}">${label}</span> (${fmt(item.x_ref, 1)}, ${fmt(item.y_ref, 1)}) ${fmt(item.confidence, 2)}`;
    });
    byId('candidateMeta').innerHTML = [
      '<strong>Change candidates</strong>',
      `appeared: ${appeared.length} | disappeared: ${disappeared.length}`,
      ...top,
    ].join('<br>');
  }

  function drawTimeline() {
    resizeCanvas(timelineCanvas);
    const w = timelineCanvas.width;
    const h = timelineCanvas.height;
    timelineCtx.clearRect(0, 0, w, h);
    timelineCtx.fillStyle = '#fbfcfe';
    timelineCtx.fillRect(0, 0, w, h);

    const start = DATA.derived.start_frame;
    const end = DATA.derived.end_frame;
    const span = Math.max(1, end - start + 1);
    const counts = frames.map((frame) => state.timelineCounts[frame.frame]?.total_events ?? 0);
    const maxCount = Math.max(1, ...counts);
    const anomalyCutoff = DATA.derived.timeline_anomaly_cutoff ?? maxCount + 1;
    const barW = Math.max(1, w / span);
    const baseY = h - 18;
    timelineCtx.strokeStyle = '#b9c3ce';
    timelineCtx.beginPath();
    timelineCtx.moveTo(0, baseY + 0.5);
    timelineCtx.lineTo(w, baseY + 0.5);
    timelineCtx.stroke();

    for (const frame of frames) {
      const x = (frame.frame - start) / span * w;
      const item = state.timelineCounts[frame.frame] ?? { appeared_count: 0, disappeared_count: 0, total_events: 0 };
      if (frame.missing) {
        timelineCtx.fillStyle = '#c7ccd3';
        timelineCtx.fillRect(x, 6, Math.max(1, barW), baseY - 6);
        continue;
      }
      const totalH = Math.round((item.total_events / maxCount) * (baseY - 10));
      const appearedH = item.total_events ? Math.round(totalH * item.appeared_count / item.total_events) : 0;
      const disappearedH = Math.max(0, totalH - appearedH);
      timelineCtx.fillStyle = '#d13b31';
      timelineCtx.fillRect(x, baseY - disappearedH, Math.max(1, barW), disappearedH);
      timelineCtx.fillStyle = '#1f9d55';
      timelineCtx.fillRect(x, baseY - disappearedH - appearedH, Math.max(1, barW), appearedH);
      if (item.total_events >= anomalyCutoff && item.total_events > 0) {
        timelineCtx.fillStyle = '#d6a300';
        timelineCtx.fillRect(x, 2, Math.max(1, barW), 4);
      }
    }

    const cx = (state.currentFrame - start) / span * w;
    timelineCtx.strokeStyle = '#2868a8';
    timelineCtx.lineWidth = 2;
    timelineCtx.beginPath();
    timelineCtx.moveTo(cx, 0);
    timelineCtx.lineTo(cx, h);
    timelineCtx.stroke();
  }

  function frameFromTimelineX(x) {
    const start = DATA.derived.start_frame;
    const end = DATA.derived.end_frame;
    const span = Math.max(1, end - start + 1);
    return Math.max(start, Math.min(end, Math.floor(start + (x / timelineCanvas.width) * span)));
  }

  function showTimelineTip(event) {
    const rect = timelineCanvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const frame = frameFromTimelineX(x);
    const item = state.timelineCounts[frame] ?? DATA.eventsByFrame[String(frame)] ?? {};
    timelineTip.style.display = 'block';
    timelineTip.style.left = `${event.clientX - rect.left + 24}px`;
    timelineTip.style.top = `${event.clientY - rect.top + 4}px`;
    timelineTip.innerHTML = [
      `frame: ${frame}`,
      `appeared: ${item.appeared_count ?? 0}`,
      `disappeared: ${item.disappeared_count ?? 0}`,
      `total: ${item.total_events ?? 0}`,
      `registration_cc: ${fmt(item.registration_cc, 4)}`,
    ].join('<br>');
  }

  function attachEvents() {
    byId('applyFilters').addEventListener('click', applyFilters);
    byId('resetFilters').addEventListener('click', resetFilters);
    for (const id of [
      'frameStart', 'frameEnd', 'confidenceMin', 'ccMin', 'siteIdFilter',
      'xMin', 'xMax', 'yMin', 'yMax', 'maxPerFrame', 'showAppeared', 'showDisappeared',
    ]) {
      byId(id).addEventListener('change', applyFilters);
    }
    byId('prevFrame').addEventListener('click', () => moveFrame(-1));
    byId('nextFrame').addEventListener('click', () => moveFrame(1));
    byId('currentFrameInput').addEventListener('change', (event) => setCurrentFrame(Number(event.target.value)));
    byId('resetView').addEventListener('click', () => {
      state.view.fitted = false;
      drawMain();
    });
    byId('modeFrame').addEventListener('click', () => setMode('frame'));
    byId('modeSpatial').addEventListener('click', () => setMode('spatial'));
    byId('modeRegistration').addEventListener('click', () => setMode('registration'));
    byId('sourceRaw').addEventListener('click', () => setImageSource('raw'));
    byId('sourceEnhanced').addEventListener('click', () => setImageSource('enhanced'));
    byId('sourceSplit').addEventListener('click', () => setImageSource('split'));
    byId('compareRef').addEventListener('click', () => setRegistrationCompare('ref'));
    byId('comparePrev').addEventListener('click', () => setRegistrationCompare('prev'));
    byId('regOverlay').addEventListener('click', () => setRegistrationView('overlay'));
    byId('regDiff').addEventListener('click', () => setRegistrationView('difference'));
    byId('regChecker').addEventListener('click', () => setRegistrationView('checker'));
    byId('regBlink').addEventListener('click', () => setRegistrationView('blink'));
    byId('registrationAlpha').addEventListener('input', (event) => {
      state.registrationAlpha = num(event.target.value, 0.5);
      if (state.mode === 'registration') drawMain();
    });
    byId('showChangeCandidates').addEventListener('change', (event) => {
      state.showChangeCandidates = event.target.checked;
      if (state.mode === 'registration') drawMain();
    });
    byId('saveReview').addEventListener('click', saveCurrentReview);
    byId('exportReview').addEventListener('click', exportReviewCsv);
    byId('cropZoom').addEventListener('input', () => {
      if (state.selectedEvent) drawCrops(state.selectedEvent);
    });
    byId('prevPage').addEventListener('click', () => changePage(-1));
    byId('nextPage').addEventListener('click', () => changePage(1));
    document.querySelectorAll('[data-sort]').forEach((button) => {
      button.addEventListener('click', () => setSort(button.dataset.sort));
    });

    canvas.addEventListener('wheel', onWheel, { passive: false });
    canvas.addEventListener('mousedown', onMouseDown);
    window.addEventListener('mousemove', onMouseMove);
    window.addEventListener('mouseup', onMouseUp);
    canvas.addEventListener('dblclick', () => {
      state.view.fitted = false;
      drawMain();
    });

    timelineCanvas.addEventListener('click', (event) => {
      const rect = timelineCanvas.getBoundingClientRect();
      setCurrentFrame(frameFromTimelineX(event.clientX - rect.left));
    });
    timelineCanvas.addEventListener('mousemove', showTimelineTip);
    timelineCanvas.addEventListener('mouseleave', () => {
      timelineTip.style.display = 'none';
    });

    window.addEventListener('resize', () => {
      state.view.fitted = false;
      drawTimeline();
      drawMain();
    });
    window.addEventListener('keydown', onKeyDown);
  }

  function setMode(mode) {
    if (mode === 'registration' && state.imageSource === 'split') {
      state.imageSource = 'raw';
      updateImageSourceButtons();
    }
    state.mode = mode;
    byId('modeFrame').classList.toggle('active', mode === 'frame');
    byId('modeSpatial').classList.toggle('active', mode === 'spatial');
    byId('modeRegistration').classList.toggle('active', mode === 'registration');
    byId('registrationControls').classList.toggle('active', mode === 'registration');
    state.view.fitted = false;
    drawMain();
  }

  function setRegistrationCompare(compare) {
    state.registrationCompare = compare;
    byId('compareRef').classList.toggle('active', compare === 'ref');
    byId('comparePrev').classList.toggle('active', compare === 'prev');
    if (state.mode === 'registration') drawMain();
  }

  function setRegistrationView(view) {
    state.registrationView = view;
    byId('regOverlay').classList.toggle('active', view === 'overlay');
    byId('regDiff').classList.toggle('active', view === 'difference');
    byId('regChecker').classList.toggle('active', view === 'checker');
    byId('regBlink').classList.toggle('active', view === 'blink');
    if (state.mode === 'registration') drawMain();
  }

  function updateImageSourceButtons() {
    byId('sourceRaw').classList.toggle('active', state.imageSource === 'raw');
    byId('sourceEnhanced').classList.toggle('active', state.imageSource === 'enhanced');
    byId('sourceSplit').classList.toggle('active', state.imageSource === 'split');
  }

  function setImageSource(source) {
    if (state.mode === 'registration' && source === 'split') source = 'raw';
    state.imageSource = source;
    updateImageSourceButtons();
    drawMain();
    if (state.selectedEvent) drawCrops(state.selectedEvent);
  }

  function onWheel(event) {
    event.preventDefault();
    if (!state.image) return;
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    const before = screenToImage(x, y);
    const factor = event.deltaY < 0 ? 1.18 : 0.85;
    state.view.scale = Math.max(0.1, Math.min(24, state.view.scale * factor));
    state.view.offsetX = x - before.x * state.view.scale;
    state.view.offsetY = y - before.y * state.view.scale;
    drawMain();
  }

  function onMouseDown(event) {
    const rect = canvas.getBoundingClientRect();
    state.dragging = true;
    state.dragStart = {
      x: event.clientX - rect.left,
      y: event.clientY - rect.top,
      offsetX: state.view.offsetX,
      offsetY: state.view.offsetY,
      moved: false,
    };
  }

  function onMouseMove(event) {
    if (!state.dragging || !state.dragStart) return;
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    const dx = x - state.dragStart.x;
    const dy = y - state.dragStart.y;
    if (Math.hypot(dx, dy) > 3) state.dragStart.moved = true;
    state.view.offsetX = state.dragStart.offsetX + dx;
    state.view.offsetY = state.dragStart.offsetY + dy;
    drawMain();
  }

  function onMouseUp(event) {
    if (!state.dragging || !state.dragStart) return;
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    const wasClick = !state.dragStart.moved;
    state.dragging = false;
    state.dragStart = null;
    if (wasClick) {
      const eventHit = hitMarker(x, y);
      if (eventHit) selectEvent(eventHit, state.mode === 'spatial');
    }
  }

  function onKeyDown(event) {
    if (event.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(event.target.tagName)) return;
    if (event.key === 'ArrowLeft') moveFrame(-1);
    if (event.key === 'ArrowRight') moveFrame(1);
    if (event.key.toLowerCase() === 'a') {
      byId('showAppeared').checked = !byId('showAppeared').checked;
      applyFilters();
    }
    if (event.key.toLowerCase() === 'd') {
      byId('showDisappeared').checked = !byId('showDisappeared').checked;
      applyFilters();
    }
    if (event.key.toLowerCase() === 'f' && state.selectedEvent) {
      setCurrentFrame(state.selectedEvent.event_frame, { centerEvent: state.selectedEvent });
    }
    if (event.key === '1') setReviewStatus('true_positive');
    if (event.key === '2') setReviewStatus('false_positive');
    if (event.key === '3') setReviewStatus('uncertain');
    if (event.key === 'Escape') clearSelection();
  }

  function init() {
    initSummary();
    initFilters();
    attachEvents();
    applyFilters();
    setCurrentFrame(state.currentFrame);
    setStatus(`loaded ${DATA.events.length} events`);
  }

  init();
})();
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a local static event viewer.")
    parser.add_argument("--input", default="movie1-0710", help="Original input folder, used for messages only.")
    parser.add_argument("--output", default="output_movie1_0710", help="Detection output folder.")
    parser.add_argument("--viewer", default="output_movie1_0710/event_viewer", help="Viewer output folder.")
    parser.add_argument("--jpg-quality", type=int, default=88, help="JPEG quality for frame assets.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing viewer directory.")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def to_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def to_float(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def require_file(path: Path) -> None:
    if not path.is_file():
        raise SystemExit(f"Missing required file: {path}")


def find_aligned_path(aligned_dir: Path, frame: int) -> Path | None:
    for suffix in [".jpg", ".jpeg", ".png", ".tif", ".tiff"]:
        path = aligned_dir / f"frame_{frame:04d}{suffix}"
        if path.is_file():
            return path
    return None


def config_from_summary(summary: dict[str, Any], input_dir: Path, output_dir: Path) -> Config:
    raw_config = dict(summary.get("config", {}))
    raw_config["input_dir"] = Path(raw_config.get("input_dir") or input_dir)
    raw_config["output_dir"] = Path(raw_config.get("output_dir") or output_dir)
    if isinstance(raw_config.get("roi"), list):
        raw_config["roi"] = tuple(raw_config["roi"])
    allowed = Config.__dataclass_fields__
    return Config(**{key: raw_config[key] for key in allowed if key in raw_config})


def load_summary(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def build_registration_qc(rows: list[dict[str, str]]) -> dict[int, dict[str, Any]]:
    qc: dict[int, dict[str, Any]] = {}
    for row in rows:
        frame = to_int(row.get("frame"))
        qc[frame] = {
            "frame": frame,
            "cc": to_float(row.get("cc"), None),
            "motion_model": row.get("motion_model", ""),
            "success": str(row.get("success", "")).lower() == "true",
            "reliable": str(row.get("reliable", "")).lower() == "true",
            "anchor_frame": to_int(row.get("anchor_frame")),
            "frame_gap": to_int(row.get("frame_gap")),
            "dx": to_float(row.get("dx"), None),
            "dy": to_float(row.get("dy"), None),
            "a00": to_float(row.get("a00"), None),
            "a01": to_float(row.get("a01"), None),
            "a10": to_float(row.get("a10"), None),
            "a11": to_float(row.get("a11"), None),
            "neighbor_dx": to_float(row.get("neighbor_dx"), None),
            "neighbor_dy": to_float(row.get("neighbor_dy"), None),
            "neighbor_translation": to_float(row.get("neighbor_translation"), None),
            "ecc_dot_delta": to_float(row.get("ecc_dot_delta"), None),
            "prev_residual": to_float(row.get("prev_residual"), None),
            "ref_residual": to_float(row.get("ref_residual"), None),
            "dot_success": str(row.get("dot_success", "")).lower() == "true",
            "dot_matches": to_int(row.get("dot_matches")),
            "dot_inliers": to_int(row.get("dot_inliers")),
            "dot_rmse": to_float(row.get("dot_rmse"), None),
            "visible_fraction": to_float(row.get("visible_fraction"), None),
            "notes": row.get("notes", ""),
        }
    return qc


def build_events(rows: list[dict[str, str]], registration_qc: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        frame = to_int(row.get("event_frame"))
        qc = registration_qc.get(frame, {})
        event_id = to_int(row.get("event_id"), index)
        events.append(
            {
                "event_id": event_id,
                "site_id": to_int(row.get("site_id")),
                "event_type": row.get("event_type", ""),
                "event_frame": frame,
                "x_ref": to_float(row.get("x_ref"), 0.0),
                "y_ref": to_float(row.get("y_ref"), 0.0),
                "confidence": to_float(row.get("confidence"), 0.0),
                "registration_cc": qc.get("cc"),
                "before_frames": row.get("before_frames", ""),
                "after_frames": row.get("after_frames", ""),
            }
        )
    return events


def derive_frame_range(summary: dict[str, Any], registration_qc: dict[int, dict[str, Any]], events: list[dict[str, Any]]) -> tuple[int, int]:
    config = summary.get("config", {})
    start = config.get("start")
    end = config.get("end")
    if start is not None and end is not None:
        return int(start), int(end)
    frames = set(registration_qc)
    frames.update(event["event_frame"] for event in events)
    if not frames:
        raise SystemExit("Cannot derive frame range from summary, registration_qc, or events.")
    return min(frames), max(frames)


def build_events_by_frame(
    start: int,
    end: int,
    events: list[dict[str, Any]],
    registration_qc: dict[int, dict[str, Any]],
    missing_frames: set[int],
) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for frame in range(start, end + 1):
        result[frame] = {
            "frame": frame,
            "appeared_count": 0,
            "disappeared_count": 0,
            "total_events": 0,
            "registration_cc": registration_qc.get(frame, {}).get("cc"),
            "missing": frame in missing_frames or frame not in registration_qc,
        }
    for event in events:
        item = result.setdefault(
            event["event_frame"],
            {
                "frame": event["event_frame"],
                "appeared_count": 0,
                "disappeared_count": 0,
                "total_events": 0,
                "registration_cc": registration_qc.get(event["event_frame"], {}).get("cc"),
                "missing": False,
            },
        )
        if event["event_type"] == "appeared":
            item["appeared_count"] += 1
        elif event["event_type"] == "disappeared":
            item["disappeared_count"] += 1
        item["total_events"] += 1
    return result


def write_events_by_frame_csv(path: Path, rows: dict[int, dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["frame", "appeared_count", "disappeared_count", "total_events", "registration_cc"],
        )
        writer.writeheader()
        for frame in sorted(rows):
            row = rows[frame]
            writer.writerow(
                {
                    "frame": frame,
                    "appeared_count": row["appeared_count"],
                    "disappeared_count": row["disappeared_count"],
                    "total_events": row["total_events"],
                    "registration_cc": "" if row["registration_cc"] is None else f"{float(row['registration_cc']):.8f}",
                }
            )


def write_high_confidence_csv(path: Path, events: list[dict[str, Any]]) -> None:
    fieldnames = [
        "event_id",
        "site_id",
        "event_type",
        "event_frame",
        "x_ref",
        "y_ref",
        "confidence",
        "registration_cc",
        "before_frames",
        "after_frames",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for event in events:
            confidence = event.get("confidence")
            cc = event.get("registration_cc")
            if confidence is None or confidence < 0.8:
                continue
            if cc is not None and cc < 0.7:
                continue
            writer.writerow({key: event.get(key, "") for key in fieldnames})


def convert_frame_assets(
    aligned_dir: Path,
    viewer_dir: Path,
    frames: list[dict[str, Any]],
    jpg_quality: int,
    preprocess_config: Config,
) -> tuple[int, int | None, int | None]:
    frames_dir = viewer_dir / "assets" / "frames"
    enhanced_dir = viewer_dir / "assets" / "enhanced"
    frames_dir.mkdir(parents=True, exist_ok=True)
    enhanced_dir.mkdir(parents=True, exist_ok=True)
    converted = 0
    width: int | None = None
    height: int | None = None
    for frame_info in frames:
        if not frame_info["exists"]:
            continue
        frame = frame_info["frame"]
        source = find_aligned_path(aligned_dir, frame)
        if source is None:
            frame_info["exists"] = False
            frame_info["missing"] = True
            frame_info["image"] = None
            continue
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            frame_info["exists"] = False
            frame_info["missing"] = True
            frame_info["image"] = None
            continue
        height, width = image.shape[:2]
        target = frames_dir / f"frame_{frame:04d}.jpg"
        ok = cv2.imwrite(str(target), image, [cv2.IMWRITE_JPEG_QUALITY, int(jpg_quality)])
        if not ok:
            raise OSError(f"Could not write frame asset: {target}")
        frame_info["image"] = f"assets/frames/frame_{frame:04d}.jpg"

        preprocessed = preprocess_image(image, preprocess_config)
        enhanced = (np.clip(preprocessed["norm"], 0.0, 1.0) * 255).astype(np.uint8)
        enhanced_target = enhanced_dir / f"frame_{frame:04d}.jpg"
        ok = cv2.imwrite(str(enhanced_target), enhanced, [cv2.IMWRITE_JPEG_QUALITY, int(jpg_quality)])
        if not ok:
            raise OSError(f"Could not write enhanced frame asset: {enhanced_target}")
        frame_info["enhanced_image"] = f"assets/enhanced/frame_{frame:04d}.jpg"
        converted += 1
    return converted, width, height


def _change_peak_candidates(
    prev_pre: dict[str, np.ndarray],
    current_pre: dict[str, np.ndarray],
    frame: int,
    compare_frame: int,
    event_type: str,
    percentile_threshold: float = 99.7,
    min_score: float = 0.11,
    max_per_type: int = 60,
) -> list[dict[str, Any]]:
    if event_type == "appeared":
        dog_delta = np.maximum(current_pre["dog"] - prev_pre["dog"], 0.0)
        intensity_delta = np.maximum(current_pre["norm"] - prev_pre["norm"], 0.0)
    else:
        dog_delta = np.maximum(prev_pre["dog"] - current_pre["dog"], 0.0)
        intensity_delta = np.maximum(prev_pre["norm"] - current_pre["norm"], 0.0)

    mask = prev_pre["mask"] & current_pre["mask"]
    score = dog_delta * (0.5 + intensity_delta)
    valid = score[mask]
    valid = valid[np.isfinite(valid)]
    if valid.size == 0:
        return []

    threshold = max(float(min_score), float(np.percentile(valid, percentile_threshold)))
    work = score.copy()
    work[~mask] = -np.inf
    kernel = np.ones((9, 9), dtype=np.uint8)
    local_max = cv2.dilate(work, kernel)
    peak_mask = (work == local_max) & (work >= threshold) & mask
    ys, xs = np.where(peak_mask)
    candidates = [
        {
            "candidate_id": f"{frame}:{event_type}:{index}",
            "event_type": event_type,
            "event_frame": int(frame),
            "compare_frame": int(compare_frame),
            "x_ref": float(x),
            "y_ref": float(y),
            "score": float(score[y, x]),
            "confidence": float(np.clip(score[y, x] / 0.25, 0.0, 1.0)),
            "source": "adjacent_diff",
        }
        for index, (x, y) in enumerate(zip(xs, ys))
    ]
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[:max_per_type]


def build_change_candidates(
    aligned_dir: Path,
    frames: list[dict[str, Any]],
    preprocess_config: Config,
) -> dict[int, list[dict[str, Any]]]:
    result: dict[int, list[dict[str, Any]]] = {}
    previous_frame: int | None = None
    previous_pre: dict[str, np.ndarray] | None = None

    for frame_info in frames:
        if not frame_info["exists"]:
            continue
        frame = int(frame_info["frame"])
        source = find_aligned_path(aligned_dir, frame)
        if source is None:
            continue
        image = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        current_pre = preprocess_image(image, preprocess_config)
        if previous_frame is not None and previous_pre is not None:
            candidates = []
            candidates.extend(_change_peak_candidates(previous_pre, current_pre, frame, previous_frame, "appeared"))
            candidates.extend(_change_peak_candidates(previous_pre, current_pre, frame, previous_frame, "disappeared"))
            candidates.sort(key=lambda item: item["score"], reverse=True)
            result[frame] = candidates
        previous_frame = frame
        previous_pre = current_pre

    return result


def write_change_candidates_csv(path: Path, candidates_by_frame: dict[int, list[dict[str, Any]]]) -> None:
    fieldnames = [
        "candidate_id",
        "event_type",
        "event_frame",
        "compare_frame",
        "x_ref",
        "y_ref",
        "score",
        "confidence",
        "source",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for frame in sorted(candidates_by_frame):
            for candidate in candidates_by_frame[frame]:
                row = dict(candidate)
                row["x_ref"] = f"{float(row['x_ref']):.3f}"
                row["y_ref"] = f"{float(row['y_ref']):.3f}"
                row["score"] = f"{float(row['score']):.6f}"
                row["confidence"] = f"{float(row['confidence']):.4f}"
                writer.writerow(row)


def percentile(values: list[int], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * pct / 100.0
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    ratio = index - lower
    return ordered[lower] * (1.0 - ratio) + ordered[upper] * ratio


def write_static_files(viewer_dir: Path) -> None:
    version = str(int(time.time()))
    html = (
        HTML.replace('href="style.css"', f'href="style.css?v={version}"')
        .replace('src="viewer_data.js"', f'src="viewer_data.js?v={version}"')
        .replace('src="app.js"', f'src="app.js?v={version}"')
    )
    (viewer_dir / "index.html").write_text(html)
    (viewer_dir / "style.css").write_text(CSS)
    (viewer_dir / "app.js").write_text(APP_JS)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output)
    viewer_dir = Path(args.viewer)
    aligned_dir = output_dir / "aligned"

    for path in [
        output_dir / "events.csv",
        output_dir / "sites.csv",
        output_dir / "registration_qc.csv",
        output_dir / "summary.json",
    ]:
        require_file(path)

    if not aligned_dir.is_dir():
        raise SystemExit(
            "Aligned frames are required because events use reference-frame coordinates.\n"
            f"Missing: {aligned_dir}\n"
            "Run first:\n"
            "python detect_lattice_occupancy.py "
            f"--input {args.input} --start 126 --end 866 --ref 126 --out {output_dir} --save-aligned"
        )

    if viewer_dir.exists() and args.force:
        shutil.rmtree(viewer_dir)
    viewer_dir.mkdir(parents=True, exist_ok=True)

    summary = load_summary(output_dir / "summary.json")
    registration_qc = build_registration_qc(read_csv(output_dir / "registration_qc.csv"))
    events = build_events(read_csv(output_dir / "events.csv"), registration_qc)
    start, end = derive_frame_range(summary, registration_qc, events)
    missing_frames = set(int(frame) for frame in summary.get("missing_frames", []))
    events_by_frame = build_events_by_frame(start, end, events, registration_qc, missing_frames)

    frames: list[dict[str, Any]] = []
    for frame in range(start, end + 1):
        qc = registration_qc.get(frame, {})
        missing = frame in missing_frames or frame not in registration_qc
        frames.append(
            {
                "frame": frame,
                "exists": not missing,
                "missing": missing,
                "registration_cc": qc.get("cc"),
                "image": None,
                "enhanced_image": None,
            }
        )

    preprocess_config = config_from_summary(summary, Path(args.input), output_dir)
    converted, image_width, image_height = convert_frame_assets(
        aligned_dir,
        viewer_dir,
        frames,
        args.jpg_quality,
        preprocess_config,
    )
    change_candidates = build_change_candidates(aligned_dir, frames, preprocess_config)
    write_events_by_frame_csv(viewer_dir / "events_by_frame.csv", events_by_frame)
    write_high_confidence_csv(viewer_dir / "events_filtered_high_confidence.csv", events)
    write_change_candidates_csv(viewer_dir / "change_candidates.csv", change_candidates)
    write_static_files(viewer_dir)

    summary_for_viewer = dict(summary)
    if isinstance(summary_for_viewer.get("outputs"), dict):
        outputs = dict(summary_for_viewer["outputs"])
        outputs.pop("occupancy_long", None)
        summary_for_viewer["outputs"] = outputs

    cc_values = [row["cc"] for row in registration_qc.values() if row.get("cc") is not None]
    total_counts = [row["total_events"] for row in events_by_frame.values()]
    first_asset_frame = next((frame["frame"] for frame in frames if frame.get("image")), None)
    derived = {
        "start_frame": start,
        "end_frame": end,
        "min_registration_cc": min(cc_values) if cc_values else None,
        "timeline_anomaly_cutoff": max(1, int(percentile(total_counts, 95))),
        "image_width": image_width,
        "image_height": image_height,
        "converted_frame_count": converted,
        "reference_frame_asset": first_asset_frame,
    }
    data = {
        "summary": summary_for_viewer,
        "derived": derived,
        "frames": frames,
        "events": events,
        "changeCandidates": {str(frame): rows for frame, rows in change_candidates.items()},
        "eventsByFrame": {str(frame): row for frame, row in events_by_frame.items()},
        "registrationQc": {str(frame): row for frame, row in registration_qc.items()},
    }
    with (viewer_dir / "viewer_data.js").open("w") as handle:
        handle.write("window.VIEWER_DATA = ")
        json.dump(data, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write(";\n")

    print(f"Viewer written: {viewer_dir / 'index.html'}")
    print(f"Converted frame assets: {converted}")
    print(f"Events: {len(events)}")
    print(f"Change candidates: {sum(len(rows) for rows in change_candidates.values())}")
    print(f"Events by frame CSV: {viewer_dir / 'events_by_frame.csv'}")
    print(f"High-confidence CSV: {viewer_dir / 'events_filtered_high_confidence.csv'}")
    print(f"Change candidates CSV: {viewer_dir / 'change_candidates.csv'}")


if __name__ == "__main__":
    main()
