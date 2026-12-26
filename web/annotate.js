// 라벨링 탭: 데이터셋 사진에 사각형·다각형·키포인트 라벨을 달고, 검수 요청·승인·반려를 한다
// (app.js 의 $, esc, api, toast 사용). 좌표는 모두 원본 사진 픽셀 기준으로 저장한다.
(() => {
  "use strict";

  const apiRoot = "/api/annotate";
  const HANDLE = 6;          // 꼭짓점 손잡이 반지름 (화면 px)
  const PICK = 8;            // 점을 누른 것으로 볼 거리 (화면 px)
  const SHAPE_NAMES = { bbox: "사각형", polygon: "다각형", keypoints: "키포인트" };

  let info = null;           // /api/annotate/info (정의·상태 이름·내 역할)
  let items = [];            // 사진 목록 요약
  let cur = null;            // 지금 사진 (/items/{id} 응답)
  let labels = [];           // 편집 중인 라벨 목록 (저장 전 사본)
  let dirty = false;         // 저장하지 않은 변경이 있는지
  let selected = null;       // 고른 라벨 id
  let tool = "select";       // 지금 도구
  let img = null;            // 지금 사진 (Image)
  let view = { s: 1, ox: 0, oy: 0 };   // 화면 = 사진 * s + o
  let draft = null;          // 그리는 중인 도형 {type, points, start?}
  let drag = null;           // 끌기 중 {mode: pan|move|vertex, ...}
  let mouse = null;          // 마지막 마우스 위치 (사진 좌표)
  let tmpSeq = 0;            // 새 라벨 임시 번호

  const canvas = $("#annCanvas");
  const ctx = canvas.getContext("2d");
  // 라벨링 탭이 지금 보이는지 확인한다.
  //   반환: 보이면 true
  const visible = () => $("#tab-annotate").classList.contains("active");
  // 지금 연 사진의 라벨을 내가 고칠 수 있는지 확인한다.
  //   반환: 고칠 수 있으면 true (연 사진이 없으면 false)
  const editable = () => !!(cur && cur.can_edit);

  // 사진 ID("묶음/이름")를 API 경로로 바꾼다.
  //   id: 사진 ID
  //   반환: "/api/annotate/items/<묶음>/<이름>"
  const itemPath = (id) => apiRoot + "/items/" + id.split("/").map(encodeURIComponent).join("/");

  // 이름으로 카테고리 정의를 찾는다.
  //   name: 카테고리 이름
  //   반환: 정의 객체 또는 undefined
  const catOf = (name) => info && info.schema.categories.find((c) => c.name === name);

  // ================================================================== 좌표
  // 화면 좌표 → 사진 좌표.
  //   ev: 마우스 이벤트
  //   반환: [x, y]
  function toImage(ev) {
    const r = canvas.getBoundingClientRect();
    return [(ev.clientX - r.left - view.ox) / view.s, (ev.clientY - r.top - view.oy) / view.s];
  }

  // 사진 좌표 → 화면 좌표.
  //   p: [x, y]
  //   반환: [sx, sy]
  const toScreen = (p) => [p[0] * view.s + view.ox, p[1] * view.s + view.oy];

  // 점을 사진 안으로 넣는다.
  //   p: [x, y, ...]
  //   반환: 자른 [x, y] (나머지 값은 그대로)
  function clamp(p) {
    const W = cur.annotation.width, H = cur.annotation.height;
    return [Math.min(W, Math.max(0, p[0])), Math.min(H, Math.max(0, p[1])), ...p.slice(2)];
  }

  // 화면 크기를 캔버스 크기에 맞춘다 (고해상도 화면도 선명하게).
  function resizeCanvas() {
    const wrap = $("#annWrap");
    const dpr = window.devicePixelRatio || 1;
    const w = wrap.clientWidth, h = wrap.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.width = w + "px";
      canvas.style.height = h + "px";
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  // 사진 전체가 보이도록 확대 비율과 위치를 맞춘다.
  function fit() {
    if (!img) return;
    resizeCanvas();
    const w = $("#annWrap").clientWidth, h = $("#annWrap").clientHeight;
    view.s = Math.min(w / img.naturalWidth, h / img.naturalHeight) * 0.98;
    view.ox = (w - img.naturalWidth * view.s) / 2;
    view.oy = (h - img.naturalHeight * view.s) / 2;
    draw();
  }

  // ================================================================== 도형 계산
  // 라벨 도형의 꼭짓점 목록 (화면 손잡이·이동용). bbox 는 네 모서리.
  //   sh: 도형 dict
  //   반환: [[x, y], ...] (키포인트는 v=0 점도 포함, null 로)
  function vertices(sh) {
    if (sh.type === "bbox") return [[sh.x, sh.y], [sh.x + sh.w, sh.y], [sh.x + sh.w, sh.y + sh.h], [sh.x, sh.y + sh.h]];
    if (sh.type === "keypoints") return sh.points.map((p) => (p[2] > 0 ? [p[0], p[1]] : null));
    return sh.points.map((p) => [p[0], p[1]]);
  }

  // 점이 다각형 안에 있는지 (짝수-홀수 규칙).
  //   pt: [x, y], poly: [[x, y], ...]
  //   반환: 안이면 true
  function inPolygon(pt, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if ((yi > pt[1]) !== (yj > pt[1]) && pt[0] < ((xj - xi) * (pt[1] - yi)) / (yj - yi) + xi) inside = !inside;
    }
    return inside;
  }

  // 사진 좌표 p 에 있는 라벨 (위에 그려진 것 우선).
  //   p: [x, y]
  //   반환: 라벨 또는 null
  function labelAt(p) {
    const tol = PICK / view.s;
    for (let i = labels.length - 1; i >= 0; i--) {
      const sh = labels[i].shape;
      if (sh.type === "bbox" && p[0] >= sh.x - tol && p[0] <= sh.x + sh.w + tol && p[1] >= sh.y - tol && p[1] <= sh.y + sh.h + tol) return labels[i];
      if (sh.type === "polygon" && inPolygon(p, sh.points)) return labels[i];
      if (sh.type === "keypoints" && vertices(sh).some((v) => v && Math.hypot(v[0] - p[0], v[1] - p[1]) < tol)) return labels[i];
    }
    return null;
  }

  // 고른 라벨에서 p 근처의 꼭짓점 번호.
  //   p: [x, y]
  //   반환: 번호 또는 -1
  function vertexAt(p) {
    const lb = labels.find((l) => l.id === selected);
    if (!lb) return -1;
    const tol = PICK / view.s;
    return vertices(lb.shape).findIndex((v) => v && Math.hypot(v[0] - p[0], v[1] - p[1]) < tol);
  }

  // 도형을 dx, dy 만큼 옮긴다 (사진 밖으로 나가지 않게 이동량을 줄임).
  //   sh: 도형 (바뀜), dx, dy: 이동량 (사진 px)
  function moveShape(sh, dx, dy) {
    const pts = vertices(sh).filter(Boolean);
    const W = cur.annotation.width, H = cur.annotation.height;
    dx = Math.min(W - Math.max(...pts.map((v) => v[0])), Math.max(-Math.min(...pts.map((v) => v[0])), dx));
    dy = Math.min(H - Math.max(...pts.map((v) => v[1])), Math.max(-Math.min(...pts.map((v) => v[1])), dy));
    if (sh.type === "bbox") { sh.x += dx; sh.y += dy; return; }
    sh.points = sh.points.map((q) => (sh.type === "keypoints" && q[2] === 0 ? q : [q[0] + dx, q[1] + dy, ...q.slice(2)]));
  }

  // 꼭짓점 하나를 p 로 옮긴다 (bbox 는 맞은편 모서리를 고정하고 크기 조절).
  //   sh: 도형 (바뀜), i: 꼭짓점 번호, p: 새 위치 [x, y]
  function moveVertex(sh, i, p) {
    p = clamp(p);
    if (sh.type === "bbox") {
      const c = vertices(sh)[(i + 2) % 4];
      sh.x = Math.min(c[0], p[0]); sh.y = Math.min(c[1], p[1]);
      sh.w = Math.abs(c[0] - p[0]); sh.h = Math.abs(c[1] - p[1]);
      return;
    }
    sh.points[i] = [p[0], p[1], ...sh.points[i].slice(2)];
  }

  // 숫자를 소수 둘째 자리로 줄인다 (저장 파일 크기·보기 편의).
  //   sh: 도형
  //   반환: 반올림한 새 도형
  function rounded(sh) {
    // 숫자 하나를 소수 둘째 자리로 반올림한다.
    //   v: 숫자 → 반환: 반올림한 숫자
    const r = (v) => Math.round(v * 100) / 100;
    if (sh.type === "bbox") return { type: "bbox", x: r(sh.x), y: r(sh.y), w: r(sh.w), h: r(sh.h) };
    const out = { ...sh, points: sh.points.map((p) => [r(p[0]), r(p[1]), ...p.slice(2)]) };
    return out;
  }

  // ================================================================== 그리기
  // 캔버스 전체를 다시 그린다 (사진, 라벨, 그리는 중인 도형, 손잡이).
  function draw() {
    resizeCanvas();
    const w = $("#annWrap").clientWidth, h = $("#annWrap").clientHeight;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, w, h);
    $("#annEmpty").hidden = !!img;
    if (!img) return;
    ctx.imageSmoothingEnabled = view.s < 2;
    ctx.drawImage(img, view.ox, view.oy, img.naturalWidth * view.s, img.naturalHeight * view.s);
    labels.forEach((lb) => drawLabel(lb, lb.id === selected));
    if (draft) drawDraft();
  }

  // 라벨 하나를 그린다.
  //   lb: 라벨, sel: 고른 라벨이면 true (손잡이 표시)
  function drawLabel(lb, sel) {
    const color = (catOf(lb.category) || {}).color || "#f0a030";
    const sh = lb.shape;
    ctx.lineWidth = sel ? 2.5 : 1.5;
    ctx.strokeStyle = color;
    ctx.fillStyle = color + (sel ? "40" : "22");
    const vs = vertices(sh);
    if (sh.type === "keypoints") {
      const names = sh.names || [];
      vs.forEach((v, i) => {
        if (!v) return;
        const [x, y] = toScreen(v);
        ctx.beginPath(); ctx.arc(x, y, sel ? 5 : 4, 0, Math.PI * 2);
        ctx.fillStyle = sh.points[i][2] === 1 ? "#888" : color;
        ctx.fill(); ctx.stroke();
        text((i === vs.findIndex(Boolean) ? lb.category + " " : "") + (names[i] || String(i + 1)), x + 6, y - 6, color);
      });
    } else {
      ctx.beginPath();
      vs.forEach((v, i) => { const [x, y] = toScreen(v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.closePath(); ctx.fill(); ctx.stroke();
    }
    const first = sh.type === "keypoints" ? null : vs[0];   // 키포인트는 점 이름을 이미 씀
    if (first) {
      const [x, y] = toScreen(sh.type === "bbox" ? [sh.x, sh.y] : first);
      text(lb.category, x, y - 4, color);
    }
    if (sel && editable()) {
      ctx.fillStyle = "#fff"; ctx.strokeStyle = "#000"; ctx.lineWidth = 1;
      vs.forEach((v) => { if (!v) return; const [x, y] = toScreen(v); ctx.fillRect(x - HANDLE / 2, y - HANDLE / 2, HANDLE, HANDLE); ctx.strokeRect(x - HANDLE / 2, y - HANDLE / 2, HANDLE, HANDLE); });
    }
  }

  // 라벨 이름 글자 (검은 테두리로 어느 배경에서도 보이게).
  //   s: 글자, x, y: 화면 위치, color: 색
  function text(s, x, y, color) {
    ctx.font = "12px sans-serif";
    ctx.lineWidth = 3; ctx.strokeStyle = "#000"; ctx.strokeText(s, x, y);
    ctx.fillStyle = color; ctx.fillText(s, x, y);
  }

  // 그리는 중인 도형을 점선으로 그린다 (마지막 점 → 마우스 위치 포함).
  function drawDraft() {
    const color = (catOf($("#annCategory").value) || {}).color || "#fff";
    ctx.save();
    ctx.setLineDash([6, 4]); ctx.strokeStyle = color; ctx.lineWidth = 1.5;
    if (draft.type === "bbox" && draft.start && mouse) {
      const [x0, y0] = toScreen(draft.start), [x1, y1] = toScreen(clamp(mouse));
      ctx.strokeRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
    } else if (draft.type === "polygon" && draft.points.length) {
      ctx.beginPath();
      draft.points.forEach((p, i) => { const [x, y] = toScreen(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      if (mouse) { const [x, y] = toScreen(clamp(mouse)); ctx.lineTo(x, y); }
      ctx.stroke();
      ctx.setLineDash([]);
      draft.points.forEach((p, i) => { const [x, y] = toScreen(p); ctx.beginPath(); ctx.arc(x, y, i === 0 ? 6 : 3, 0, Math.PI * 2); ctx.stroke(); });
    } else if (draft.type === "keypoints") {
      ctx.setLineDash([]);
      draft.points.forEach((p, i) => {
        if (p[2] === 0) return;
        const [x, y] = toScreen(p);
        ctx.beginPath(); ctx.arc(x, y, 4, 0, Math.PI * 2); ctx.stroke();
        text((draft.names || [])[i] || String(i + 1), x + 6, y - 6, color);
      });
    }
    ctx.restore();
  }

  // 도구 안내 문구를 고친다.
  function hint() {
    let s = "";
    if (!cur) s = "";
    else if (!editable()) s = `지금 상태(${cur.status_name})에서는 라벨을 고칠 수 없습니다.`;
    else if (tool === "bbox") s = "끌어서 사각형을 그립니다.";
    else if (tool === "polygon") s = draft ? `점 ${draft.points.length}개 · 첫 점을 누르거나 Enter 로 닫기, Esc 취소` : "점을 차례로 누릅니다.";
    else if (tool === "keypoints") {
      const names = (catOf($("#annCategory").value) || {}).keypoint_names || [];
      const n = draft ? draft.points.length : 0;
      s = names.length ? `다음 점: ${names[n] || "-"} (${n + 1}/${names.length}) · Shift+클릭 = 가려진 점, S = 안 보임(건너뛰기)`
        : "점을 누르고 Enter 로 끝냅니다.";
    } else s = "라벨을 눌러 고르고, 끌어서 옮기거나 꼭짓점을 끌어 모양을 고칩니다.";
    $("#annHint").textContent = s;
  }

  // ================================================================== 라벨 편집
  // 변경이 생겼음을 표시하고 화면을 갱신한다.
  function changed() {
    dirty = true;
    renderLabels();
    draw();
  }

  // 새 라벨을 목록에 넣고 고른다.
  //   shape: 도형 dict
  function addLabel(shape) {
    const cat = $("#annCategory").value;
    const lb = { id: "tmp" + (++tmpSeq), category: cat, shape: rounded(shape), attributes: {} };
    labels.push(lb);
    selected = lb.id;
    changed();
  }

  // 다각형 그리기를 끝낸다 (점 3개 이상일 때).
  function finishPolygon() {
    if (draft && draft.type === "polygon" && draft.points.length >= 3) addLabel({ type: "polygon", points: draft.points });
    else if (draft && draft.type === "polygon") toast("다각형은 점이 3개 이상이어야 합니다.");
    draft = null;
    hint(); draw();
  }

  // 키포인트 그리기를 끝낸다 (남은 점은 '안 보임'으로).
  function finishKeypoints() {
    if (!draft || draft.type !== "keypoints") return;
    const names = draft.names;
    if (names) while (draft.points.length < names.length) draft.points.push([0, 0, 0]);
    if (draft.points.some((p) => p[2] > 0)) {
      const shape = { type: "keypoints", points: draft.points };
      if (names) shape.names = names;
      addLabel(shape);
    }
    draft = null;
    hint(); draw();
  }

  // 고른 라벨을 지운다.
  function deleteSelected() {
    if (!editable() || !selected) return;
    labels = labels.filter((l) => l.id !== selected);
    selected = null;
    changed();
  }

  // 도구를 바꾼다 (그리던 것은 취소).
  //   t: select / bbox / polygon / keypoints
  function setTool(t) {
    const cat = catOf($("#annCategory").value);
    if (t !== "select" && cat && !cat.shapes.includes(t)) {
      const other = info.schema.categories.find((c) => c.shapes.includes(t));
      if (!other) return toast(`${SHAPE_NAMES[t]} 을(를) 쓰는 카테고리가 없습니다.`);
      $("#annCategory").value = other.name;
    }
    tool = t;
    draft = null;
    document.querySelectorAll("#tab-annotate .tool").forEach((b) => b.classList.toggle("active", b.dataset.tool === t));
    canvas.style.cursor = t === "select" ? "default" : "crosshair";
    hint(); draw();
  }

  // ================================================================== 마우스
  canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());

  canvas.addEventListener("mousedown", (ev) => {
    if (!img) return;
    const p = toImage(ev);
    if (ev.button === 1 || ev.button === 2) {   // 화면 이동
      drag = { mode: "pan", x: ev.clientX, y: ev.clientY, ox: view.ox, oy: view.oy };
      return;
    }
    if (ev.button !== 0) return;
    if (tool === "select") {
      const vi = editable() ? vertexAt(p) : -1;
      if (vi >= 0) { drag = { mode: "vertex", i: vi }; return; }
      const lb = labelAt(p);
      selected = lb ? lb.id : null;
      renderLabels(); draw();
      if (lb && editable()) drag = { mode: "move", last: p };
      return;
    }
    if (!editable()) return;
    if (tool === "bbox") draft = { type: "bbox", start: clamp(p) };
  });

  window.addEventListener("mousemove", (ev) => {
    if (!visible() || !img) return;
    const p = toImage(ev);
    mouse = p;
    if (drag && drag.mode === "pan") {
      view.ox = drag.ox + ev.clientX - drag.x;
      view.oy = drag.oy + ev.clientY - drag.y;
    } else if (drag && drag.mode === "move") {
      const lb = labels.find((l) => l.id === selected);
      if (lb) { moveShape(lb.shape, p[0] - drag.last[0], p[1] - drag.last[1]); drag.last = p; drag.moved = true; }
    } else if (drag && drag.mode === "vertex") {
      const lb = labels.find((l) => l.id === selected);
      if (lb) { moveVertex(lb.shape, drag.i, p); drag.moved = true; }
    }
    if (drag || draft) draw();
  });

  window.addEventListener("mouseup", (ev) => {
    if (!visible()) return;
    if (drag) {
      if (drag.moved) {
        const lb = labels.find((l) => l.id === selected);
        if (lb) lb.shape = rounded(lb.shape);
        changed();
      }
      drag = null;
      return;
    }
    if (draft && draft.type === "bbox" && img) {
      const a = draft.start, b = clamp(toImage(ev));
      draft = null;
      const w = Math.abs(b[0] - a[0]), h = Math.abs(b[1] - a[1]);
      if (w * view.s > 3 && h * view.s > 3) addLabel({ type: "bbox", x: Math.min(a[0], b[0]), y: Math.min(a[1], b[1]), w, h });
      else draw();
    }
  });

  canvas.addEventListener("click", (ev) => {
    if (!img || !editable() || ev.button !== 0) return;
    const p = clamp(toImage(ev));
    if (tool === "polygon") {
      if (!draft) draft = { type: "polygon", points: [] };
      const first = draft.points[0];
      if (first && draft.points.length >= 3 && Math.hypot(first[0] - p[0], first[1] - p[1]) * view.s < PICK) return finishPolygon();
      draft.points.push([p[0], p[1]]);
    } else if (tool === "keypoints") {
      const names = (catOf($("#annCategory").value) || {}).keypoint_names || null;
      if (!draft) draft = { type: "keypoints", points: [], names: names && names.length ? names : null };
      draft.points.push([p[0], p[1], ev.shiftKey ? 1 : 2]);
      if (draft.names && draft.points.length >= draft.names.length) return finishKeypoints();
    } else return;
    hint(); draw();
  });

  canvas.addEventListener("wheel", (ev) => {
    if (!img) return;
    ev.preventDefault();
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left, my = ev.clientY - r.top;
    const k = Math.exp(-ev.deltaY * 0.0015);
    const s = Math.min(40, Math.max(0.02, view.s * k));
    view.ox = mx - ((mx - view.ox) * s) / view.s;
    view.oy = my - ((my - view.oy) * s) / view.s;
    view.s = s;
    draw();
  }, { passive: false });

  // ================================================================== 키보드
  document.addEventListener("keydown", (ev) => {
    if (!visible() || !cur) return;
    if (ev.target.closest("input, textarea, select")) return;
    const k = ev.key.toLowerCase();
    if ((ev.ctrlKey || ev.metaKey) && k === "s") { ev.preventDefault(); save(); return; }
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    if (k === "escape") { draft = null; hint(); draw(); }
    else if (k === "enter") { if (tool === "polygon") finishPolygon(); else if (tool === "keypoints") finishKeypoints(); }
    else if (k === "delete" || k === "backspace") { ev.preventDefault(); deleteSelected(); }
    else if (k === "s" && tool === "keypoints" && editable()) {
      if (!draft) { const names = (catOf($("#annCategory").value) || {}).keypoint_names || null; draft = { type: "keypoints", points: [], names }; }
      draft.points.push([0, 0, 0]);
      if (draft.names && draft.points.length >= draft.names.length) finishKeypoints(); else { hint(); draw(); }
    }
    else if (k === "v") setTool("select");
    else if (k === "b") setTool("bbox");
    else if (k === "p") setTool("polygon");
    else if (k === "k") setTool("keypoints");
    else if (k === "f") fit();
  });

  window.addEventListener("resize", () => { if (visible() && img) draw(); });

  // ================================================================== 패널
  // 라벨 목록과 고른 라벨의 속성 입력을 그린다.
  function renderLabels() {
    $("#annLabelCount").textContent = labels.length ? `${labels.length}개${dirty ? " · 저장 안 됨" : ""}` : (dirty ? "저장 안 됨" : "");
    $("#annSave").disabled = !editable() || !dirty;
    $("#annLabels").innerHTML = labels.map((lb, i) => {
      const color = (catOf(lb.category) || {}).color || "#999";
      return `<li data-id="${esc(lb.id)}" class="${lb.id === selected ? "sel" : ""}">` +
        `<span class="sw" style="background:${esc(color)}"></span>${i + 1}. ${esc(lb.category)} · ${SHAPE_NAMES[lb.shape.type] || lb.shape.type}` +
        `${lb.by ? `<span class="note"> ${esc(lb.by)}</span>` : ""}</li>`;
    }).join("") || `<li class="note">라벨이 없습니다.</li>`;
    renderAttrs();
  }

  // 고른 라벨의 카테고리·속성 입력 칸을 그린다.
  function renderAttrs() {
    const box = $("#annAttrs");
    const lb = labels.find((l) => l.id === selected);
    if (!lb) { box.innerHTML = ""; return; }
    const dis = editable() ? "" : "disabled";
    const cats = info.schema.categories.filter((c) => c.shapes.includes(lb.shape.type));
    let html = `<label class="stereo-field multi-field">카테고리<select data-k="__cat" ${dis}>` +
      cats.map((c) => `<option ${c.name === lb.category ? "selected" : ""}>${esc(c.name)}</option>`).join("") + `</select></label>`;
    for (const a of (catOf(lb.category) || {}).attributes || []) {
      const v = lb.attributes[a.name];
      const name = esc(a.label || a.name) + (a.required ? " *" : "");
      if (a.type === "bool") html += `<label class="ann-check"><input type="checkbox" data-k="${esc(a.name)}" ${v ? "checked" : ""} ${dis}> ${name}</label>`;
      else if (a.type === "select") html += `<label class="stereo-field multi-field">${name}<select data-k="${esc(a.name)}" ${dis}><option value=""></option>` +
        (a.options || []).map((o) => `<option ${String(o) === String(v) ? "selected" : ""}>${esc(o)}</option>`).join("") + `</select></label>`;
      else html += `<label class="stereo-field multi-field">${name}<input class="text-input" data-k="${esc(a.name)}" type="${a.type === "number" ? "number" : "text"}" step="any" value="${v ?? ""}" ${dis}></label>`;
    }
    html += `<button id="annDelete" class="wide" ${dis}>이 라벨 지우기 (Delete)</button>`;
    box.innerHTML = html;
    box.querySelectorAll("[data-k]").forEach((el) => el.addEventListener("change", () => {
      const k = el.dataset.k;
      if (k === "__cat") { lb.category = el.value; lb.attributes = {}; }
      else if (el.type === "checkbox") lb.attributes[k] = el.checked;
      else if (el.value === "") delete lb.attributes[k];
      else lb.attributes[k] = el.type === "number" ? Number(el.value) : el.value;
      changed();
    }));
    $("#annDelete").onclick = deleteSelected;
  }

  $("#annLabels").onclick = (ev) => {
    const li = ev.target.closest("li[data-id]");
    if (!li) return;
    selected = li.dataset.id;
    renderLabels(); draw();
  };

  // 작업 상태 카드(상태, 촬영 정보, 동작 버튼, 이력)를 그린다.
  function renderTask() {
    const a = cur.annotation, cap = a.capture || {};
    $("#annStatus").textContent = cur.status_name;
    $("#annStatus").className = "badge " + ({ done: "pass", rejected: "fail", submitted: "warn", reviewed: "warn" }[a.task.status] || "");
    const rows = [["사진", a.item_id], ["크기", `${a.width} x ${a.height}`], ["카메라", cap.camera_serial && `${cap.camera_model || ""} ${cap.camera_serial}`],
      ["프로파일", cap.profile], ["노출·게인", cap.exposure_us != null && `${cap.exposure_us} µs · ${cap.gain_db} dB`],
      ["촬영", cap.captured_at], ["캘리브레이션", cap.calibration_version], ["메모", cap.note], ["작업자", a.task.assignee]];
    $("#annInfo").innerHTML = rows.filter((r) => r[1]).map((r) => `<dt>${r[0]}</dt><dd>${esc(r[1])}</dd>`).join("");
    $("#annActions").innerHTML = (cur.actions.map((act) =>
      `<button data-act="${esc(act)}" class="${act === "reject" ? "" : "primary"}">${esc(info.actions[act] || act)}</button>`).join("")
      || `<span class="note">내 역할(${esc(info.role_name)})로 지금 할 동작이 없습니다.</span>`) +
      (cur.edit_block ? `<div class="note">${esc(cur.edit_block)}</div>` : "") +
      (cur.can_assign ? `<button data-assign="1" title="작업자를 다른 사람으로 바꾸거나 비웁니다">작업자 바꾸기</button>` : "");
    $("#annHistory").innerHTML = a.task.history.slice().reverse().map((h) =>
      `<li><span class="note">${esc(h.at)}</span> ${esc(h.user)} · ${esc(info.actions[h.action] || h.action)} ` +
      `(${esc(info.states[h.from] || h.from)} → ${esc(info.states[h.to] || h.to)})${h.comment ? `<br>${esc(h.comment)}` : ""}</li>`).join("")
      || `<li class="note">이력이 없습니다.</li>`;
    document.querySelectorAll("#tab-annotate .tool").forEach((b) => (b.disabled = !editable() && b.dataset.tool !== "select"));
  }

  // 다른 사람이 먼저 저장해서 거절됐을 때(409): 알리고, 원하면 최신 내용으로 다시 불러온다.
  //   e: api() 가 던진 오류
  //   반환: 409 였으면 true
  async function handleConflict(e) {
    if (e.status !== 409 || !cur) return false;
    toast(e.message);
    if (confirm(e.message + "\n\n최신 내용으로 다시 불러올까요? (저장하지 않은 내 변경은 사라집니다)")) {
      dirty = false;
      await openItem(cur.annotation.item_id);
      loadItems();
    }
    return true;
  }

  // 작업자 바꾸기 (관리자만): 이름을 묻고 서버에 보낸다. 비우면 작업자 지정을 푼다.
  async function assignItem() {
    const name = prompt("새 작업자 이름 (비우면 작업자 지정을 풉니다)", cur.annotation.task.assignee || "");
    if (name === null) return;
    try {
      cur = await api(itemPath(cur.annotation.item_id) + "/assign", { method: "POST", body: { assignee: name.trim() || null, revision: cur.annotation.revision } });
      toast(`작업자: ${cur.annotation.task.assignee || "(없음)"}`, true);
      afterLoad(false);
      loadItems();
    } catch (e) { if (!(await handleConflict(e))) toast(e.message); }
  }

  $("#annActions").onclick = async (ev) => {
    if (ev.target.closest("button[data-assign]") && cur) return assignItem();
    const b = ev.target.closest("button[data-act]");
    if (!b || !cur) return;
    const action = b.dataset.act, comment = $("#annComment").value.trim();
    if (action === "reject" && !comment) return toast("반려 이유를 메모에 적어 주세요.");
    if (dirty && !(await save())) return;   // 저장 안 된 라벨은 먼저 저장
    try {
      cur = await api(itemPath(cur.annotation.item_id) + "/action", { method: "POST", body: { action, comment, revision: cur.annotation.revision } });
      $("#annComment").value = "";
      toast(`${info.actions[action] || action}: ${cur.status_name}`, true);
      afterLoad(false);
      loadItems();
    } catch (e) { if (!(await handleConflict(e))) toast(e.message); }
  };

  // ================================================================== 저장·불러오기
  // 라벨 목록을 서버에 저장한다.
  //   반환: 성공하면 true
  async function save() {
    if (!cur || !editable() || !dirty) return true;
    const body = { labels: labels.map((lb) => ({ id: lb.id.startsWith("tmp") ? null : lb.id, category: lb.category, shape: lb.shape, attributes: lb.attributes })),
      revision: cur.annotation.revision };   // 연 뒤에 다른 사람이 저장했으면 서버가 409 로 거절한다
    try {
      cur = await api(itemPath(cur.annotation.item_id) + "/labels", { method: "PUT", body });
      $("#annSaveNote").textContent = "";
      toast("저장했습니다", true);
      afterLoad(false);
      loadItems();
      return true;
    } catch (e) {
      $("#annSaveNote").textContent = e.message;
      if (!(await handleConflict(e))) toast(e.message);
      return false;
    }
  }
  $("#annSave").onclick = save;

  // 서버에서 받은 사진 정보(cur)로 편집 상태를 다시 만든다.
  //   newImage: 사진도 새로 불러올지
  function afterLoad(newImage) {
    labels = JSON.parse(JSON.stringify(cur.annotation.labels));
    dirty = false;
    if (!labels.some((l) => l.id === selected)) selected = null;
    draft = null;
    renderTask(); renderLabels(); hint();
    document.querySelectorAll("#annItems li").forEach((li) => li.classList.toggle("sel", li.dataset.id === cur.annotation.item_id));
    if (!newImage) return draw();
    const im = new Image();
    im.onload = () => { img = im; fit(); };
    im.onerror = () => toast("사진을 불러오지 못했습니다.");
    im.src = itemPath(cur.annotation.item_id) + "/image.jpg?t=" + Date.now();
  }

  // 사진 하나를 연다 (저장 안 된 변경이 있으면 먼저 묻는다).
  //   id: 사진 ID
  async function openItem(id) {
    if (dirty && !confirm("저장하지 않은 라벨이 있습니다. 버리고 다른 사진으로 갈까요?")) return;
    try {
      cur = await api(itemPath(id));
      selected = null;
      img = null;
      afterLoad(true);
      history.replaceState(null, "", "#annotate/" + id.split("/").map(encodeURIComponent).join("/"));
    } catch (e) { toast(e.message); }
  }

  // 사진 목록과 진행 현황을 불러온다.
  async function loadItems() {
    try {
      const r = await api(apiRoot + "/items?status=" + encodeURIComponent($("#annFilter").value));
      items = r.items;
      const p = r.progress;
      $("#annCount").textContent = `${items.length}장`;
      $("#annProgress").innerHTML = `<div class="progress"><div style="width:${p.total ? (100 * p.by_status.done) / p.total : 0}%"></div></div>` +
        Object.entries(p.by_status).map(([k, n]) => `<span class="badge ${k === "done" ? "pass" : k === "rejected" ? "fail" : ""}">${esc(p.status_names[k])} ${n}</span>`).join(" ") +
        `<div class="note">전체 ${p.total}장 · 라벨 ${p.labels}개</div>`;
      $("#annItems").innerHTML = items.map((it) =>
        `<li data-id="${esc(it.id)}" class="${cur && cur.annotation.item_id === it.id ? "sel" : ""}">` +
        `<div>${esc(it.id)}</div><div class="note">${esc(it.status_name)} · 라벨 ${it.n_labels}` +
        `${it.camera ? " · " + esc(it.camera) : ""}${it.error ? ` · <span class="err">${esc(it.error)}</span>` : ""}</div></li>`
      ).join("") || `<li class="note">사진이 없습니다. '멀티 뷰' 탭에서 '데이터셋에 저장' 을 누르세요.</li>`;
    } catch (e) { toast(e.message); }
  }

  $("#annItems").onclick = (ev) => {
    const li = ev.target.closest("li[data-id]");
    if (li) openItem(li.dataset.id);
  };
  $("#annFilter").onchange = loadItems;
  $("#annRefresh").onclick = loadItems;
  $("#annFit").onclick = fit;
  $("#annCategory").onchange = () => {
    const cat = catOf($("#annCategory").value);
    if (tool !== "select" && cat && !cat.shapes.includes(tool)) setTool(cat.shapes[0]);
    draft = null; hint(); draw();
  };
  document.querySelectorAll("#tab-annotate .tool").forEach((b) => (b.onclick = () => setTool(b.dataset.tool)));
  $("#annExport").onclick = (ev) => {
    if (!confirm("완료(2차 승인)된 사진만 COCO JSON 으로 내보냅니다. 서버의 데이터셋 exports/ 폴더에도 저장됩니다.")) ev.preventDefault();
  };

  // 라벨 정의·상태 이름·내 역할을 불러와 선택 상자를 채운다.
  async function loadInfo() {
    try {
      info = await api(apiRoot + "/info");
      $("#annFilter").innerHTML = `<option value="">전체 상태</option>` +
        Object.entries(info.states).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("");
      $("#annCategory").innerHTML = info.schema.categories.map((c) =>
        `<option>${esc(c.name)}</option>`).join("");
      $("#annDatasetDir").textContent = `저장 폴더: ${info.dataset_dir} · 라벨 정의: ${info.schema.name} · 내 역할: ${info.role_name}`;
      if (info.schema_error) toast("라벨 정의 오류: " + info.schema_error);
    } catch (e) { toast(e.message); }
  }

  window.addEventListener("beforeunload", (ev) => {
    if (dirty) { ev.preventDefault(); ev.returnValue = ""; }
  });

  document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", async () => {
    if (tab.dataset.tab !== "annotate") return;
    if (!info) await loadInfo();
    await loadItems();
    const id = location.hash.slice(1).split("/").slice(1).map(decodeURIComponent).join("/");
    if (id && (!cur || cur.annotation.item_id !== id)) openItem(id);
    else if (img) fit();
  }));
  hint();
  if (visible()) $('.tab[data-tab="annotate"]').click();   // 주소가 #annotate 로 열렸을 때
})();
