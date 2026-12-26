// basler_calib_auto 웹 화면 (의존성 없음)
"use strict";

// CSS 선택자로 요소 하나를 찾는다.
//   s: CSS 선택자 → 반환: 처음 찾은 요소 (없으면 null)
const $ = (s) => document.querySelector(s);
// 서버에서 받은 글자를 HTML 에 넣기 전에 특수문자를 바꾼다 (화면 깨짐/스크립트 삽입 방지).
//   v: 아무 값 → 반환: 안전한 문자열
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
// 숫자를 소수점 d 자리 문자열로, 숫자가 아니면 '-'.
//   v: 숫자, d: 소수점 자리 수 (기본 3) → 반환: 문자열
const fmt = (v, d = 3) => (typeof v === "number" ? v.toFixed(d) : "-");

// 서버 API 호출 (JSON). 실패하면 서버가 보낸 오류 문구로 예외를 낸다.
//   path: '/api/...' 경로, opts: {method, body} (body 는 JSON 으로 보냄) → 반환: 응답 JSON
async function api(path, opts = {}) {
  const r = await fetch(path, {
    method: opts.method || "GET",
    headers: opts.body ? { "Content-Type": "application/json" } : {},
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  const data = await r.json().catch(() => ({}));
  if (r.status === 401 && !path.startsWith("/api/auth/")) showLogin();
  if (!r.ok) throw Object.assign(new Error(data.detail || r.statusText), { status: r.status });
  return data;
}

// ------------------------------------------------------------------ 로그인 (config/app.yaml auth.enabled 가 true 일 때만)
// 로그인 창을 띄운다 (이미 떠 있으면 그대로).
function showLogin() {
  const box = $("#loginOverlay");
  if (!box.hidden) return;
  box.hidden = false;
  $("#loginName").focus();
}

// 로그인 상태를 확인해서 사용자 표시·로그인 창을 정한다.
async function checkLogin() {
  try {
    const r = await api("/api/auth/me");
    window.currentUser = r.user;
    $("#userChip").hidden = !r.enabled || !r.user;
    if (r.user) $("#userName").textContent = `${r.user.name} (${{ worker: "작업자", reviewer: "검수자", admin: "관리자" }[r.user.role] || r.user.role})`;
    if (r.enabled && !r.user) showLogin();
  } catch (e) {
    toast(e.message);
  }
}

$("#loginForm").onsubmit = async (ev) => {
  ev.preventDefault();
  try {
    await api("/api/auth/login", { method: "POST", body: { name: $("#loginName").value, password: $("#loginPassword").value } });
    location.reload();   // 영상·상태 연결을 로그인한 상태로 처음부터 다시 연다
  } catch (e) {
    $("#loginNote").textContent = e.message;
    $("#loginPassword").value = "";
  }
};
$("#logoutBtn").onclick = async () => {
  await api("/api/auth/logout", { method: "POST" }).catch(() => null);
  location.reload();
};

// 화면 아래에 잠깐 알림을 띄운다 (info=true 면 초록, 아니면 빨강).
//   msg: 보여줄 문구, info: true 면 성공(초록) 알림
function toast(msg, info = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = info ? "info" : "";
  t.style.display = "block";
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.style.display = "none"), 4000);
}

// 버튼 동작용 POST 호출: 성공하면 알림, 실패하면 오류 알림을 띄우고 null.
// 서버가 409(확인 필요)를 보내면 그 문구로 확인 창을 띄우고, 확인하면 force=true 로 다시 보낸다.
//   path: POST 경로, body: 요청 JSON (없으면 null), okMsg: 성공 알림 문구 (없으면 알림 없음)
//   반환: 응답 JSON, 실패하면 null
async function act(path, body, okMsg) {
  try {
    let r;
    try {
      r = await api(path, { method: "POST", body });
    } catch (e) {
      if (e.status !== 409 || !confirm(e.message + "\n\n계속할까요?")) throw e;
      r = await api(path, { method: "POST", body: { ...(body || {}), force: true } });
    }
    if (okMsg) toast(okMsg, true);
    return r;
  } catch (e) {
    if (e.status !== 409) toast(e.message);
    return null;
  }
}

// ------------------------------------------------------------------ 탭
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  const stereoTab = b.dataset.tab.startsWith("stereo");
  $("#camChip").hidden = stereoTab || b.dataset.tab === "multi" || b.dataset.tab === "annotate";
  $("#stereoChip").hidden = !stereoTab;
  document.querySelectorAll(".tab-page").forEach((p) =>
    p.classList.toggle("active", p.id === "tab-" + b.dataset.tab));
  if (location.hash.slice(1).split("/")[0] !== b.dataset.tab) history.replaceState(null, "", "#" + b.dataset.tab);
  // 결과 탭을 떠나면 왜곡 보정 영상을 닫는다 (보이지 않는데 서버가 계속 계산하지 않게)
  if (b.dataset.tab !== "results" && $("#undistBox")) $("#undistBox").innerHTML = "";
  if (b.dataset.tab === "results") loadResults();
  if (b.dataset.tab === "settings") loadProfiles();
  if (b.dataset.tab === "live") {
    if (!$("#stream").getAttribute("src")) startStream();
  } else {
    $("#stream").removeAttribute("src");
  }
}));

// ------------------------------------------------------------------ 영상
// MJPEG 실시간 영상을 연결한다. 끊기면 1.5초 뒤 다시 연결.
function startStream() {
  // 끊기면 다시 붙는다 (서버 재시작 등)
  if (!$("#tab-live").classList.contains("active")) return;
  const img = $("#stream");
  img.onerror = () => setTimeout(startStream, 1500);
  img.src = "/api/stream.mjpg?t=" + Date.now();
}

// ------------------------------------------------------------------ 카메라 선택 / 연결
// 카메라 목록(실제 + 임시)을 받아 선택 상자를 채운다.
async function loadDevices() {
  try {
    const r = await api("/api/camera/devices");
    const sel = $("#deviceSelect");
    const prev = sel.value;
    sel.innerHTML = r.devices.map((d) =>
      `<option value="${esc(d.id)}" ${d.connected ? "selected" : ""}>` +
      `${esc(d.name)} · ${esc(d.serial)}${d.placeholder ? " (임시)" : ""}${d.connected ? " ✓" : ""}</option>`
    ).join("") || `<option value="">카메라 없음</option>`;
    if (!r.connected && prev && r.devices.some((d) => d.id === prev)) sel.value = prev;
    const notes = [];
    if (r.devices.some((d) => d.placeholder))
      notes.push("(임시) 항목은 실제 카메라 연결 전 시험용으로, 합성 영상이 나옵니다.");
    if (r.pylon_error) notes.push("실제 카메라 검색 실패: " + r.pylon_error);
    $("#deviceNote").textContent = notes.join(" ");
  } catch (e) {
    toast(e.message);
  }
}

$("#btnRefresh").onclick = loadDevices;
$("#btnConnect").onclick = async () => {
  const id = $("#deviceSelect").value;
  if (!id) return;
  $("#btnConnect").disabled = true;
  if (await act("/api/camera/connect", { device_id: id }, "연결했습니다")) loadDevices();
  $("#btnConnect").disabled = false;
};
$("#btnDisconnect").onclick = async () => {
  if (await act("/api/camera/disconnect", null, "연결을 끊었습니다")) loadDevices();
};

// ------------------------------------------------------------------ 세션 버튼
// 촬영 시작: 입력한 거리(cm)를 mm 로 바꿔 보내면 그 거리에 맞는 크기로 가이드가 만들어진다. 비우면 설정 파일 값.
// 거리 입력을 바꾸면 촬영 중인 세션의 가이드 크기를 바로 바꾼다 (촬영 전이면 시작할 때 적용).
let distTimer = null;
let sessionState = "idle";
$("#distInput").addEventListener("input", () => {
  clearTimeout(distTimer);
  distTimer = setTimeout(async () => {
    const cm = parseFloat($("#distInput").value);
    if (!Number.isFinite(cm) || sessionState !== "capturing") return;
    await act("/api/session/distance", { distance_mm: cm * 10 }, `가이드를 ${cm}cm 기준으로 바꿨습니다`);
  }, 500);
});
$("#btnStart").onclick = () => {
  const cm = parseFloat($("#distInput").value);
  act("/api/session/start", Number.isFinite(cm) ? { distance_mm: cm * 10 } : null);
};
$("#btnStop").onclick = () => act("/api/session/stop");
$("#btnSkip").onclick = () => act("/api/session/skip");
$("#btnCapture").onclick = () => act("/api/session/capture", null, "촬영했습니다");
$("#btnCalibrate").onclick = () => act("/api/calibrate", null, "계산을 시작했습니다");

// ------------------------------------------------------------------ 상태 표시
const STATE_KO = {
  idle: "대기 중", capturing: "가이드 촬영 중", calibrating: "캘리브레이션 계산 중…",
  done: "완료 (결과 저장됨)", stopped: "중지됨",
};
const CHECKS = [["iou", "위치"], ["tilt", "기울기"], ["roll", "수평"], ["still", "정지"], ["sharp", "선명"]];
const POSE_CELL = { top_far: 1, left_far: 3, front: 4, right_far: 5, bottom_far: 7 };
let lastSavedKey = null;

// WebSocket 으로 받은 상태로 화면 오른쪽(카메라 칩, 버튼 활성화, 진행률, 판정 칩, 안내)을 갱신한다.
//   s: /ws/status 가 보낸 상태 {camera, state, session, frame, last_calibration, banner}
function renderStatus(s) {
  // 거리 입력칸: 비어 있으면 진행 중 세션 값 → 설정 파일 기본값 순서로 채운다 (사용자가 입력한 값은 덮어쓰지 않음)
  const dist = $("#distInput");
  const dmm = (s.session && s.session.distance_mm) || s.default_distance_mm;
  if (dist && !dist.value && dmm && document.activeElement !== dist) dist.value = Math.round(dmm / 10);
  // 이 렌즈·보드로 가이드가 화면에 들어가는 최소 거리 (서버 계산)
  if (dist && s.min_distance_mm) {
    const minCm = Math.ceil(s.min_distance_mm / 10);
    if (dist.min !== String(minCm)) { dist.min = minCm; dist.title = `최소 ${minCm} cm`; }
  }
  sessionState = s.state;
  const cam = s.camera;
  const chip = $("#camChip");
  if (cam.connected) {
    const i = cam.info || {};
    chip.textContent = `● ${i.model || ""} · ${i.serial || ""}${cam.simulated ? " (임시·합성 영상)" : ""} · ${fmt(cam.fps, 1)} fps`;
    chip.className = "chip ok";
  } else {
    chip.textContent = cam.error ? "● 연결 실패" : "● 연결 안 됨";
    chip.title = cam.error || "";
    chip.className = "chip err";
  }

  const st = s.state;
  const sess = s.session;
  const capturing = st === "capturing";
  const busy = capturing || st === "calibrating";
  $("#btnStart").disabled = !cam.connected || busy;
  $("#btnStop").disabled = !capturing;
  $("#btnSkip").disabled = !capturing;
  $("#btnCapture").disabled = !capturing;
  $("#btnCalibrate").disabled = !(sess && sess.can_calibrate && (capturing || st === "stopped"));
  $("#btnConnect").disabled = busy;
  $("#btnDisconnect").disabled = busy || !cam.connected;
  $("#deviceSelect").disabled = busy;
  $("#stateLine").textContent = (STATE_KO[st] || st) + (s.banner ? " · " + s.banner : "");

  if (sess) {
    renderThumbs(sess);
    const pct = Math.min(100, (100 * sess.captured) / sess.target_images);
    $("#progBar").style.width = pct + "%";
    $("#progText").textContent = `${sess.captured} / ${sess.target_images}장 (최소 ${sess.min_images}장)`;
  } else {
    $("#progBar").style.width = "0";
    $("#thumbs").innerHTML = "";
    lastCount = -1;
    lastThumbKey = "";
    $("#progText").textContent = "촬영 시작을 누르면 화면의 주황 점선에 보드를 맞추세요. 조건이 맞으면 자동으로 찍힙니다.";
  }

  const f = s.frame;
  $("#checks").innerHTML = CHECKS.map(([k, ko]) => {
    const ok = f && f[k] && f[k].ok;
    return `<span class="${ok ? "ok" : ""}">${ok ? "●" : "○"} ${ko}</span>`;
  }).join("");
  $("#hint").textContent = f ? (f.all_ok ? "그대로! 곧 촬영합니다" : (f.hints[0] || "")) : "";

  renderMap(sess);
  renderCal(s.last_calibration);
}

// 촬영된 사진 축소본 (최근 10장). 새 사진이 찍히면 카드가 잠깐 초록으로 깜빡인다.
// 장수가 같아도 사진이 바뀌면(재촬영) 다시 그린다.
let lastCount = -1;
let lastThumbKey = "";
// 최근 찍은 사진 10장의 썸네일을 보여 주고, 새 사진이 늘면 카드를 잠깐 깜박인다 (목록이 그대로면 아무것도 하지 않음).
//   sess: 상태의 session (captures = 찍은 사진 이름 목록)
function renderThumbs(sess) {
  const n = sess.captures.length;
  const key = sess.captures.join("|");
  if (key === lastThumbKey) return;
  const last = sess.captures[n - 1];
  if (lastCount >= 0 && last && !lastThumbKey.split("|").includes(last)) {
    const card = $("#btnStart").closest(".card");
    card.classList.remove("flash"); void card.offsetWidth; card.classList.add("flash");
  }
  lastCount = n;
  lastThumbKey = key;
  $("#thumbs").innerHTML = sess.captures.slice(-10).map((nm) =>
    `<img src="/api/session/images/${encodeURIComponent(nm)}?w=160" title="${esc(nm)}" alt="">`).join("");
}

// 진행 지도: 3x3 위치마다 작은 십자(가운데=정면, 상하좌우=기울임)로 목표 상태를 칠한다.
//   sess: 상태의 session (grid, targets, current). 없으면 지도를 비운다
function renderMap(sess) {
  const map = $("#map");
  if (!sess) { map.innerHTML = ""; return; }
  const [gc, gr] = sess.grid;
  map.style.gridTemplateColumns = `repeat(${gc}, 1fr)`;
  const cells = {};
  for (const t of sess.targets) {
    const cls = t.done ? "done" : t.recapture ? "re" : t.skipped ? "skip" :
      t.id === sess.current ? "cur" : "t";
    (cells[t.pos.join(",")] ||= {})[POSE_CELL[t.pose]] = cls;
  }
  let html = "";
  for (let r = 0; r < gr; r++) for (let c = 0; c < gc; c++) {
    const m = cells[`${c},${r}`] || {};
    html += `<div class="pos">${[...Array(9).keys()].map((k) =>
      `<i class="${m[k] ? (m[k] === "t" ? "t" : "t " + m[k]) : ""}"></i>`).join("")}</div>`;
  }
  map.innerHTML = html;
}

// 마지막 캘리브레이션 결과 카드 (합격 여부, RMS, 재촬영 필요 수, 저장된 결과로 가는 링크).
//   c: last_calibration {rms, coverage, n_images, removed, recapture, passed, saved} 또는 {error}
function renderCal(c) {
  const card = $("#calCard");
  if (!c) { card.hidden = true; renderCal.last = null; return; }
  card.hidden = false;
  if (c.error) { $("#calInfo").innerHTML = `<span class="badge fail">✕ 실패</span> ${esc(c.error)}`; return; }
  const badge = c.passed ? `<span class="badge pass">✓ 합격</span>` : `<span class="badge fail">✕ 불합격</span>`;
  let html = `<div class="big">RMS ${fmt(c.rms)} px ${badge}</div>` +
    `커버리지 ${Math.round(c.coverage * 100)}% · 사진 ${c.n_images}장` + (c.removed ? ` · 제거 ${c.removed}장` : "");
  if (c.recapture) html += `<br>재촬영 필요 ${c.recapture}개 (진행 지도의 빨간 칸). 촬영이 이어집니다.`;
  if (c.saved) {
    html += `<br>저장: ${esc(c.saved.serial)} / ${esc(c.saved.version)}` +
      `<button id="openSaved" class="wide primary">결과 자세히 보기 (K, 왜곡 계수, 사진별 오차)</button>`;
    const key = c.saved.serial + "/" + c.saved.version;
    if (key !== lastSavedKey) { lastSavedKey = key; toast("결과를 저장했습니다: " + key, true); }
  }
  if (html === renderCal.last) return;   // 같은 내용이면 다시 그리지 않는다 (버튼이 계속 새로 생기지 않게)
  renderCal.last = html;
  $("#calInfo").innerHTML = html;
  const a = $("#openSaved");
  if (a) a.onclick = (e) => {
    document.querySelector('.tab[data-tab="results"]').click();
    showResult(c.saved.serial, c.saved.version);
  };
}

// 상태 WebSocket 연결. 끊기면 다시 연결.
function connectWs() {
  const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws/status");
  ws.onmessage = (e) => renderStatus(JSON.parse(e.data));
  ws.onclose = () => setTimeout(connectWs, 1500);
}

// ------------------------------------------------------------------ 결과 (조회 전용)
let selected = null;

// 결과 버전 목록 표를 채운다 (조회 전용).
async function loadResults() {
  try {
    const rows = await api("/api/results");
    $("#resultTable tbody").innerHTML = rows.map((r) => `
      <tr data-s="${esc(r.serial)}" data-v="${esc(r.version)}"
          class="${selected && selected[0] === r.serial && selected[1] === r.version ? "sel" : ""}">
        <td>${esc(r.serial)}</td><td>${esc(r.version)}</td><td>${fmt(r.rms)}</td><td>${r.n_images ?? "-"}</td>
        <td>${r.passed ? '<span class="badge pass">✓ 합격</span>' : '<span class="badge fail">✕ 불합격</span>'}
            ${r.integrity ? "" : '<span class="badge warn">⚠ 변경됨</span>'}</td>
        <td>${r.active ? '<span class="badge active">사용 중</span>' : ""}</td>
      </tr>`).join("") || `<tr><td colspan="6" class="note">아직 결과가 없습니다.</td></tr>`;
    document.querySelectorAll("#resultTable tbody tr[data-s]").forEach((tr) =>
      tr.addEventListener("click", () => showResult(tr.dataset.s, tr.dataset.v)));
  } catch (e) {
    toast(e.message);
  }
}
$("#btnResultsRefresh").onclick = loadResults;

// 행렬(2차원 배열)을 표로 그린다.
//   m: 2차원 숫자 배열 → 반환: <table> HTML
function matrixHtml(m) {
  return `<table class="mat">${m.map((row) =>
    `<tr>${row.map((v) => `<td>${Number(v).toFixed(3)}</td>`).join("")}</tr>`).join("")}</table>`;
}

// 사진별 재투영 오차 막대그래프 (한 계열, 기준선 = 이상치 기준). 막대에 마우스를 올리면 값 표시.
//   perView: {이름: 오차 px}, thr: 이상치 기준 px, removed: {이름: 제거 정보}, label: 입력 유형, unit: 개수 단위
//   반환: <svg> HTML
function errorChart(perView, thr, removed, label = "사진", unit = "장") {
  const names = Object.keys(perView);
  if (!names.length) return "";
  const vals = names.map((n) => perView[n]);
  const all = vals.concat(Object.values(removed).map((r) => r.error_px));
  const ymax = Math.max(thr || 0, ...all) * 1.15 || 1;
  const W = 720, H = 220, L = 44, B = 26, T = 10, R = 8;
  const pw = W - L - R, ph = H - T - B;
  const n = names.length + Object.keys(removed).length;
  const bw = pw / n;
  // 오차 값을 그래프의 세로 위치로 바꾼다.
  //   v: 오차 (px) → 반환: SVG y 좌표
  const y = (v) => T + ph - (v / ymax) * ph;
  // 막대 하나를 그린다 (x: 가로 위치, v: 값, cls: 색 구분 클래스, label: 아래 글자)
  const bar = (x, v, cls, label) => {
    const h = Math.max(1, (v / ymax) * ph), w = Math.max(2, bw - 2), r = Math.min(4, w / 2);
    const x0 = x + 1, y0 = T + ph - h;
    // 위쪽 모서리만 둥글게 (기준선 쪽은 평평)
    return `<path class="bar" fill="${cls}" d="M${x0},${T + ph} V${y0 + r} Q${x0},${y0} ${x0 + r},${y0}
      H${x0 + w - r} Q${x0 + w},${y0} ${x0 + w},${y0 + r} V${T + ph} Z"><title>${esc(label)}: ${v.toFixed(3)} px</title></path>`;
  };
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${label}별 재투영 오차">`;
  for (const t of [0, 0.5, 1]) {
    const v = ymax * t;
    s += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="#33373d"/>` +
      `<text x="${L - 6}" y="${y(v) + 4}" fill="#9aa1a9" font-size="11" text-anchor="end">${v.toFixed(2)}</text>`;
  }
  let i = 0;
  for (const nme of names) s += bar(L + bw * i++, perView[nme], "#4c8dd6", nme);
  for (const [nme, r] of Object.entries(removed)) s += bar(L + bw * i++, r.error_px, "#7a4a4a", nme + " (제거됨)");
  if (thr) s += `<line x1="${L}" x2="${W - R}" y1="${y(thr)}" y2="${y(thr)}" stroke="#f0a030" stroke-dasharray="5 4"/>` +
    `<text x="${W - R}" y="${y(thr) - 4}" fill="#f0a030" font-size="11" text-anchor="end">이상치 기준 ${thr.toFixed(2)} px</text>`;
  s += `<text x="${L}" y="${H - 6}" fill="#9aa1a9" font-size="11">${label} ${names.length}${unit}` +
    (Object.keys(removed).length ? ` + 제거 ${Object.keys(removed).length}${unit}(어두운 막대)` : "") + `</text></svg>`;
  return s;
}

// 결과 한 버전의 상세(K, 왜곡 계수, 오차 그래프, 제거 사진, 반복 기록, 사용한 설정)를 그린다.
// 여기서 할 수 있는 동작은 '사용할 버전 지정', '다운로드', '왜곡 보정 미리보기' 뿐이다.
//   serial: 카메라 시리얼, version: 결과 버전 폴더 이름
async function showResult(serial, version) {
  selected = [serial, version];
  history.replaceState(null, "", `#results/${encodeURIComponent(serial)}/${encodeURIComponent(version)}`);
  document.querySelectorAll("#resultTable tbody tr").forEach((tr) =>
    tr.classList.toggle("sel", tr.dataset.s === serial && tr.dataset.v === version));
  const box = $("#resultDetail");
  box.innerHTML = `<p class="note">불러오는 중…</p>`;
  let d;
  try { d = await api(`/api/results/${encodeURIComponent(serial)}/${encodeURIComponent(version)}`); }
  catch (e) { box.innerHTML = `<p>${esc(e.message)}</p>`; return; }
  const rep = d.report || {}, meta = rep.meta || {}, sum = rep.summary || {};
  const base = `/api/results/${encodeURIComponent(serial)}/${encodeURIComponent(version)}`;
  const removed = Object.fromEntries((rep.removed || []).map((r) => [r.name, r]));
  // 이상치 기준선: 마지막 반복의 실제 기준 (중앙값 x factor 와 min_error_px 중 큰 값). 옛 결과는 제거 기준 → 설정값 순서
  const histThr = (rep.history || []).map((h) => h.threshold_px).filter((v) => v != null).pop();
  const lastThr = histThr || (rep.removed || []).map((r) => r.threshold_px).pop();
  const thr = lastThr || (meta.calibration_config && meta.calibration_config.outlier &&
    meta.calibration_config.outlier.min_error_px);
  const dist = d.dist_coeffs;
  const distNames = ["k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"];
  box.innerHTML = `
    <h2>${esc(serial)} / ${esc(version)}
      ${meta.passed ? '<span class="badge pass">✓ 합격</span>' : '<span class="badge fail">✕ 불합격</span>'}
      ${d.active ? '<span class="badge active">사용 중</span>' : ""}
      ${d.integrity ? "" : '<span class="badge warn">⚠ 저장 후 변경됨</span>'}</h2>
    ${d.integrity ? "" : `<p class="note">⚠ ${esc(d.integrity_error)}</p>`}
    <div class="actions">
      <button id="btnActivate" ${d.active || !d.integrity ? "disabled" : ""}>이 버전을 사용</button>
      <a href="${base}/download.zip"><button>전체 다운로드 (zip)</button></a>
      <a href="${base}/files/calibration.yaml"><button>calibration.yaml</button></a>
      <button id="btnUndist">왜곡 보정 미리보기</button>
    </div>
    <div class="kv">
      <div>RMS 재투영 오차</div><div><b>${fmt(d.rms, 4)}</b> px (기준 ≤ ${fmt(meta.acceptance && meta.acceptance.max_rms_px, 2)} px)</div>
      <div>커버리지</div><div>${rep.coverage != null ? Math.round(rep.coverage * 100) + "%" : "-"}</div>
      <div>사용한 사진</div><div>${sum.n_images ?? "-"}장 ${rep.removed && rep.removed.length ? `(제거 ${rep.removed.length}장)` : ""}</div>
      <div>이미지 크기</div><div>${d.image_size.join(" × ")}</div>
      <div>카메라</div><div>${esc((meta.camera && meta.camera.model) || "")} ${esc(serial)}</div>
      <div>프로파일 / 보드</div><div>${esc(meta.profile && meta.profile.name)} / ${esc(meta.board && meta.board.name)}
        (${meta.board ? `${meta.board.inner_cols}×${meta.board.inner_rows}, ${meta.board.square_mm} mm` : ""})</div>
    </div>
    <h3>카메라 행렬 K</h3>${matrixHtml(d.camera_matrix)}
    <h3>왜곡 계수</h3>
    <table class="mat"><tr>${dist.map((_, i) => `<td>${distNames[i] || "d" + i}</td>`).join("")}</tr>
      <tr>${dist.map((v) => `<td>${Number(v).toFixed(5)}</td>`).join("")}</tr></table>
    <h3>사진별 재투영 오차 (px)</h3>
    <div class="chart">${errorChart(rep.per_view_errors || {}, thr, removed)}</div>
    ${rep.removed && rep.removed.length ? `<h3>제거된 사진</h3><table><tr><th>사진</th><th>오차(px)</th><th>기준(px)</th></tr>
      ${rep.removed.map((r) => `<tr><td>${esc(r.name)}</td><td>${fmt(r.error_px)}</td><td>${fmt(r.threshold_px)}</td></tr>`).join("")}</table>` : ""}
    <h3>반복 기록</h3>
    <table><tr><th>반복</th><th>RMS(px)</th><th>장수</th></tr>
      ${(rep.history || []).map((h) => `<tr><td>${h.iteration}</td><td>${fmt(h.rms, 4)}</td><td>${h.n}</td></tr>`).join("")}</table>
    <div id="undistBox"></div>
    <div id="resultShots"></div>
    <h3>사용한 설정 (저장 당시)</h3>
    <pre>${esc(JSON.stringify({ profile: meta.profile, camera_settings: meta.camera_settings, board: meta.board }, null, 2))}</pre>
    <p class="note">파일: ${d.files.map(esc).join(", ")}</p>`;
  $("#btnActivate").onclick = async () => {
    if (await act(base + "/activate", null, "사용할 버전으로 지정했습니다")) { loadResults(); showResult(serial, version); }
  };
  renderCapturedImages($("#resultShots"), base + "/images", base + "/images", false, base + "/recapture", "live");
  $("#btnUndist").onclick = () => {
    // 실시간 왜곡 보정 영상 (MJPEG). 다시 누르면 닫는다.
    if ($("#undistBox").innerHTML) { $("#undistBox").innerHTML = ""; return; }
    $("#undistBox").innerHTML = `<h3>왜곡 보정 미리보기 (실시간 카메라 영상, 버튼을 다시 누르면 닫힘)</h3>
      <img class="undist" src="${base}/undistort.mjpg?t=${Date.now()}" alt="왜곡 보정 영상"
        onerror="this.replaceWith(Object.assign(document.createElement('p'),{className:'note',textContent:'카메라 영상이 없거나 해상도가 달라 미리보기를 만들 수 없습니다.'}))">`;
  };
}

// ------------------------------------------------------------------ 결과에 쓴 촬영 사진 (모노·스테레오 공용)
const SHOT_STATUS = {
  used: ["사용", "pass"], removed: ["이상치로 제외", "fail"], holdout: ["검증용", "active"],
};

// 결과를 계산할 때 쓴 촬영 사진을 썸네일 격자로 보여 준다. 누르면 크게 보고 ←/→ 로 넘긴다.
// 체크한 사진만 다시 찍기: 체크 후 버튼을 누르면 그 위치만 다시 촬영하고, 나머지 사진은 그대로 써서 새 버전으로 저장한다.
//   box: 넣을 요소, listUrl: 목록 API, imgBase: 사진 API 경로 (뒤에 /<이름> 을 붙임),
//   stereo: true 면 왼쪽|오른쪽 쌍 (오차는 [왼쪽, 오른쪽]),
//   recaptureUrl: 다시 찍기 POST 경로 (없으면 선택 기능 없음), liveTab: 다시 찍기 시작 후 옮겨 갈 탭
async function renderCapturedImages(box, listUrl, imgBase, stereo = false, recaptureUrl = null, liveTab = "live") {
  box.innerHTML = `<h3>촬영 사진</h3><p class="note">불러오는 중…</p>`;
  let d;
  try { d = await api(listUrl); }
  catch (e) { box.innerHTML = `<h3>촬영 사진</h3><p class="note">${esc(e.message)}</p>`; return; }
  const items = d.items || [];
  // 상태가 같은 사진 수를 센다.
  //   st: 상태 이름 (used / holdout / removed) → 반환: 개수
  const count = (st) => items.filter((it) => it.status === st).length;
  const parts = [`사용 ${count("used")}`];
  if (count("holdout")) parts.push(`검증용 ${count("holdout")}`);
  if (count("removed")) parts.push(`제외 ${count("removed")}`);
  const unit = stereo ? "쌍" : "장";
  // 사진(쌍)의 오차를 글자로 (it: 목록 항목, 스테레오는 왼쪽/오른쪽 두 값)
  const errText = (it) => {
    const e = it.error_px ?? it.removed_error_px;
    if (Array.isArray(e)) return `L ${fmt(e[0])} · R ${fmt(e[1])} px`;
    return typeof e === "number" ? `${fmt(e)} px` : "";
  };
  // 사진 한 장의 축소 이미지 주소를 만든다.
  //   it: 목록 항목, w: 가로 크기 (px) → 반환: URL 문자열
  const src = (it, w) => `${imgBase}/${encodeURIComponent(it.name)}?w=${w}`;
  const missing = !d.folder_found
    ? `<p class="note">⚠ 촬영 폴더를 찾지 못했습니다${d.folder ? `: <code>${esc(d.folder)}</code>` : " (결과에 폴더 경로가 없습니다)"}. 폴더를 옮기거나 지웠으면 사진을 볼 수 없습니다.</p>` : "";
  box.innerHTML = `<h3>촬영 사진 (${parts.join(" · ")}${unit})</h3>${missing}
    <div class="shots${stereo ? " pair" : ""}">${items.map((it, i) => {
      const [label, cls] = SHOT_STATUS[it.status] || [it.status, "warn"];
      const img = it.available
        ? `<img loading="lazy" src="${src(it, stereo ? 480 : 300)}" alt="${esc(it.name)}">`
        : `<div class="noimg">파일 없음</div>`;
      const pick = recaptureUrl && /_t\d+_/.test(it.name)
        ? `<label class="pick" title="이 위치를 다시 찍기"><input type="checkbox" data-name="${esc(it.name)}"> 다시</label>` : "";
      return `<figure class="shot ${esc(it.status)}" data-i="${i}" ${it.available ? 'tabindex="0"' : ""}>${img}
        <figcaption>${pick}<span class="badge ${cls}">${label}</span> ${esc(errText(it))}<br><span class="note">${esc(it.name)}</span></figcaption></figure>`;
    }).join("")}</div>
    ${recaptureUrl && d.folder_found ? `<div class="actions recapture-bar">
      <button class="pick-worst">오차 큰 순 2${unit} 고르기</button><button class="pick-none">선택 해제</button>
      <button class="go-recapture primary" disabled>고른 ${unit} 다시 찍기</button>
      <span class="note">체크한 위치만 다시 찍고, 나머지는 그대로 써서 새 버전으로 저장합니다 (이 결과는 바뀌지 않음).</span></div>` : ""}`;
  if (recaptureUrl && d.folder_found) {
    const boxes = [...box.querySelectorAll(".pick input")];
    const go = box.querySelector(".go-recapture");
    // 체크한 사진들의 이름을 모은다.
    //   반환: 사진 이름 배열
    const picked = () => boxes.filter((b) => b.checked).map((b) => b.dataset.name);
    // 체크한 수에 맞춰 "다시 찍기" 버튼 글자와 사용 가능 여부를 바꾼다
    const refresh = () => {
      const n = picked().length;
      go.disabled = !n;
      go.textContent = n ? `고른 ${n}${unit} 다시 찍기` : `고른 ${unit} 다시 찍기`;
    };
    box.querySelectorAll(".pick").forEach((el) => { el.onclick = (e) => e.stopPropagation(); });
    boxes.forEach((b) => { b.onchange = refresh; });
    // 오차 큰 순으로 고를 때 쓰는 값 (스테레오는 두 값 중 큰 쪽)
    //   it: 목록 항목 → 반환: 오차 (px), 값이 없으면 -1
    const worst = (it) => {
      const e = it.error_px ?? it.removed_error_px;
      return Array.isArray(e) ? Math.max(...e) : (typeof e === "number" ? e : -1);
    };
    box.querySelector(".pick-worst").onclick = () => {
      const order = items.filter((it) => it.status === "used" && /_t\d+_/.test(it.name))
        .sort((a, b) => worst(b) - worst(a)).slice(0, 2).map((it) => it.name);
      boxes.forEach((b) => { b.checked = order.includes(b.dataset.name); });
      refresh();
    };
    box.querySelector(".pick-none").onclick = () => { boxes.forEach((b) => { b.checked = false; }); refresh(); };
    go.onclick = async () => {
      const names = picked();
      if (!names.length || !confirm(`${names.length}${unit}를 다시 찍습니다. 카메라 앞에서 안내에 따라 보드를 움직이세요.`)) return;
      go.disabled = true;
      const r = await act(recaptureUrl, { names }, `다시 찍기를 시작했습니다 (${names.length}${unit})`);
      go.disabled = false;
      if (r) document.querySelector(`.tab[data-tab="${liveTab}"]`).click();
    };
  }
  // i 번째 사진을 크게 보는 창을 연다
  //   i: 목록에서의 사진 순서 (0 부터) → 반환: 없음 (볼 수 있는 사진이 없으면 아무것도 하지 않음)
  const open = (i) => {
    const shown = items.filter((it) => it.available);
    if (!shown.length) return;
    let k = Math.max(0, shown.indexOf(items[i]));
    const ov = document.createElement("div");
    ov.className = "shot-viewer";
    // 크게 보기 창에 지금 사진과 설명을 그린다
    const draw = () => {
      const it = shown[k];
      const [label, cls] = SHOT_STATUS[it.status] || [it.status, "warn"];
      ov.innerHTML = `<div class="bar"><span class="badge ${cls}">${label}</span> ${esc(it.name)} ${esc(errText(it))}
        <span class="note">(${k + 1}/${shown.length} · ←/→ 이동, Esc 닫기)</span><button class="close">닫기</button></div>
        <img src="${src(it, stereo ? 2400 : 1800)}" alt="${esc(it.name)}">`;
      ov.querySelector(".close").onclick = close;
    };
    // 크게 보기 창의 키 처리 (←/→ 넘기기, Esc 닫기)
    //   e: 키 이벤트 → 반환: 없음
    const key = (e) => {
      if (e.key === "Escape") close();
      else if (e.key === "ArrowRight") { k = (k + 1) % shown.length; draw(); }
      else if (e.key === "ArrowLeft") { k = (k - 1 + shown.length) % shown.length; draw(); }
    };
    // 크게 보기 창을 닫고 키 처리를 뗀다
    function close() { document.removeEventListener("keydown", key); ov.remove(); }
    ov.onclick = (e) => { if (e.target === ov) close(); };
    document.addEventListener("keydown", key);
    draw();
    document.body.appendChild(ov);
  };
  box.querySelectorAll(".shot[tabindex]").forEach((el) => {
    el.onclick = () => open(Number(el.dataset.i));
    el.onkeydown = (e) => { if (e.key === "Enter") open(Number(el.dataset.i)); };
  });
}

// ------------------------------------------------------------------ 설정 보기
let profileData = null;

// 프로파일 목록과 기준값을 받아 '설정 보기' 탭을 채운다.
async function loadProfiles() {
  try {
    profileData = await api("/api/profiles");
    const sel = $("#profileSelect");
    sel.innerHTML = profileData.profiles.map((p) =>
      `<option value="${esc(p.name)}" ${p.name === profileData.active ? "selected" : ""}>${esc(p.name)}${p.name === profileData.active ? " (사용 중)" : ""}</option>`).join("");
    showProfile();
    $("#configView").textContent = JSON.stringify({ board: profileData.board, ...profileData.calibration_config }, null, 2);
  } catch (e) {
    toast(e.message);
  }
}
// 선택한 프로파일의 내용을 보여준다.
function showProfile() {
  const p = profileData.profiles.find((x) => x.name === $("#profileSelect").value);
  $("#profileView").textContent = p ? JSON.stringify(p.error ? { error: p.error } :
    { ...p.profile, "근사 카메라 행렬 (가이드용)": p.approx_K || p.approx_K_error }, null, 2) : "";
}
$("#profileSelect").onchange = showProfile;
$("#btnProfile").onclick = async () => {
  if (await act("/api/profiles/active", { name: $("#profileSelect").value }, "프로파일을 바꿨습니다")) loadProfiles();
};

// ------------------------------------------------------------------ 좌우 반전 (표시만)
// 선택은 이 브라우저에 기억하고, 서버 영상에 적용되도록 알려준다.
//   on: true 면 좌우 반전 → 반환: 없음 (실패하면 알림을 띄움)
async function applyMirror(on) {
  try {
    await api("/api/display/mirror", { method: "POST", body: { mirror: on } });
  } catch (e) {
    toast(e.message);
  }
}
$("#chkMirror").checked = localStorage.getItem("mirror") === "1";
$("#chkMirror").onchange = (e) => {
  localStorage.setItem("mirror", e.target.checked ? "1" : "0");
  applyMirror(e.target.checked);
};
applyMirror($("#chkMirror").checked);

// ------------------------------------------------------------------ 시작
checkLogin();
startStream();
loadDevices();
connectWs();
// 주소의 #탭 (예: #results/<시리얼>/<버전>) 으로 바로 열기
(() => {
  const [tab, serial, version] = location.hash.slice(1).split("/").map(decodeURIComponent);
  const btn = [...document.querySelectorAll(".tab")].find((button) => button.dataset.tab === tab);
  if (btn) btn.click();
  if (tab === "results" && serial && version) showResult(serial, version);
})();
