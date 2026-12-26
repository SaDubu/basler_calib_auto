// 멀티 뷰 탭: 카메라 최대 8대를 골라 1/2/4/6/8 칸 격자로 동시에 본다 (app.js 의 $, esc, api, act, toast 사용).
(() => {
  "use strict";

  const apiRoot = "/api/multi";
  let state = null;        // 마지막 서버 상태 (/api/multi/status)
  let socket = null;       // 상태 WebSocket
  let picked = [];         // 고른 장치 ID (칸 순서)
  let maxCameras = 8;      // 최대 대수 (서버가 알려줌)
  let slotKey = "";
  let runKey = "";         // 실행 방식 입력 칸을 마지막으로 채운 칸·설정        // 칸 설정 패널을 마지막으로 채운 칸·연결 (입력 중인 값을 덮어쓰지 않기 위해)

  // 멀티 뷰 탭이 보이는지.
  //   반환: 보이면 true
  const visible = () => $("#tab-multi").classList.contains("active");

  // 장치 목록을 받아 체크 상자를 만든다. 이미 열린 장치는 그 순서대로 체크해 둔다.
  async function loadDevices() {
    try {
      const r = await api(apiRoot + "/devices");
      maxCameras = r.max_cameras || 8;
      if (r.selected && r.selected.length) picked = r.selected.slice();
      picked = picked.filter((id) => r.devices.some((d) => d.id === id));
      const list = $("#multiDevices");
      list.innerHTML = r.devices.map((d) =>
        `<li><label><input type="checkbox" value="${esc(d.id)}">` +
        `${esc(d.name)} · ${esc(d.serial)}${d.placeholder ? " (가상)" : ""}<span class="order"></span></label></li>`
      ).join("") || `<li class="note">카메라가 없습니다.</li>`;
      list.querySelectorAll("input").forEach((box) => { box.onchange = () => togglePick(box); });
      const notes = [];
      if (r.pylon_error) notes.push("실제 카메라 검색 실패: " + r.pylon_error);
      $("#multiNote").textContent = notes.join(" ");
      renderPicks();
    } catch (e) {
      toast(e.message);
    }
  }

  // 체크 상자를 누르면 고른 순서 목록에 넣거나 뺀다 (최대 maxCameras 대).
  //   box: 누른 체크 상자
  function togglePick(box) {
    if (box.checked) {
      if (picked.length >= maxCameras) {
        box.checked = false;
        toast(`최대 ${maxCameras}대까지 고를 수 있습니다.`);
        return;
      }
      picked.push(box.value);
    } else {
      picked = picked.filter((id) => id !== box.value);
    }
    renderPicks();
  }

  // 체크 상태와 칸 번호 표시, 고른 수 / 들어갈 칸 수를 갱신한다.
  function renderPicks() {
    $("#multiDevices").querySelectorAll("input").forEach((box) => {
      const i = picked.indexOf(box.value);
      box.checked = i >= 0;
      box.closest("label").querySelector(".order").textContent = i >= 0 ? `${i + 1}번 칸` : "";
    });
    const n = picked.length;
    const cells = [1, 2, 4, 6, 8].find((c) => n <= c) || 8;
    $("#multiCount").textContent = n ? `${n}대 → ${cells}칸` : `(최대 ${maxCameras}대)`;
    $("#multiConnect").disabled = !n;
  }

  // 격자 MJPEG 를 연결한다 (탭이 보일 때만). 끊기면 1.5초 뒤 다시.
  function startStream() {
    const img = $("#multiStream");
    if (!visible() || img.getAttribute("src")) return;
    img.onerror = () => {
      img.removeAttribute("src");
      setTimeout(startStream, 1500);
    };
    img.src = apiRoot + "/stream.mjpg?t=" + Date.now();
  }

  // 상태 WebSocket 을 연결한다 (끊기면 다시).
  function connectWs() {
    if (socket) return;
    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    socket = new WebSocket(protocol + "//" + location.host + "/ws/multi/status");
    socket.onmessage = (event) => { if (visible()) render(JSON.parse(event.data)); };
    socket.onclose = () => {
      socket = null;
      setTimeout(connectWs, 1500);
    };
  }

  // 버튼 명령을 보내고 받은 상태로 화면을 갱신한다.
  //   path: '/connect' 등, body: 요청 JSON, okMsg: 성공 알림
  async function command(path, body, okMsg) {
    const r = await act(apiRoot + path, body, okMsg);
    if (r) render(r);
    return r;
  }

  // 서버 상태로 버튼·배치·칸 목록·칸 설정 패널을 갱신한다.
  //   s: /api/multi/status 응답
  function render(s) {
    state = s;
    $("#multiDisconnect").disabled = !s.connected;
    $("#multiCapture").disabled = !s.connected || !s.slots.some((sl) => sl.ok);
    const layoutSel = $("#multiLayout");
    if (document.activeElement !== layoutSel) layoutSel.value = String(s.layout || 0);
    $("#multiGrid").disabled = s.focus === null || s.focus === undefined;
    $("#multiPerf").textContent = s.connected
      ? `${s.cells}칸 (${s.cols}x${s.rows}) · 화면 ${s.display_fps} fps · 카메라 상한 ${s.max_fps ?? "없음"} fps`
        + (s.inter_packet_delay != null ? ` · 패킷 간 지연 ${s.inter_packet_delay}` : "")
      : (s.error || "");
    $("#multiSlots").innerHTML = s.slots.map((sl) =>
      `<tr data-i="${sl.index}" class="${sl.index === s.selected ? "sel" : ""}"><td>${sl.index + 1}</td>` +
      `<td>${esc(sl.name)}<br><span class="note">${esc(sl.serial)} · ${esc(sl.profile || "")}</span></td>` +
      `<td>${sl.ok ? sl.fps : "-"}</td>` +
      `<td class="run-${sl.state}">${esc(runText(sl))}</td>` +
      `<td class="${sl.ok ? "ok" : "err"}">${sl.ok ? "정상" : esc(sl.error || "끊김")}` +
      `${sl.incomplete ? `<br><span class="note">불완전 ${sl.incomplete}</span>` : ""}` +
      `${sl.autosave_saved || sl.autosave_skipped ? `<br><span class="note">자동 저장 ${sl.autosave_saved}장${sl.autosave_skipped ? ` · 건너뜀 ${sl.autosave_skipped}` : ""}</span>` : ""}` +
      `${sl.autosave_error ? `<br><span class="err">${esc(sl.autosave_error)}</span>` : ""}</td></tr>`
    ).join("") || `<tr><td colspan="5" class="note">연결된 카메라가 없습니다.</td></tr>`;
    $("#multiStartAll").disabled = $("#multiStopAll").disabled = !s.connected;
    renderOverlay();
    renderSlotPanel();
  }

  // 칸의 실행 상태를 짧은 글로. 글은 서버(실행 방식 클래스)가 만들고, 여기서는 다음 자동 트리거까지 남은 시간만 붙인다.
  //   sl: 칸 상태 → 반환: 문자열 (예: '연속 10 fps', '주기 2초 · 3장 · 다음 1.2초', '정지 · 수동 (한 장씩)')
  function runText(sl) {
    const next = sl.state === "running" && sl.next_trigger_in_s !== null ? ` · 다음 ${sl.next_trigger_in_s}초` : "";
    return (sl.run_text || sl.state) + next;
  }

  // 격자 영상 위 각 칸에 제어 버튼(실행/정지, 한 장, 저장, 설정)을 겹쳐 놓는다.
  // 버튼은 한 번 만들고 글자·보이기만 바꾼다 (누르는 도중 다시 만들어져 클릭이 사라지지 않게).
  function renderOverlay() {
    const box = $("#multiOverlay");
    const tiles = state && state.connected ? state.tiles || [] : [];
    const keep = new Set();
    for (const t of tiles) {
      const sl = state.slots[t.index];
      if (!sl) continue;
      keep.add(String(t.index));
      let el = box.querySelector(`.multi-tile[data-i="${t.index}"]`);
      if (!el) {
        el = document.createElement("div");
        el.className = "multi-tile";
        el.dataset.i = t.index;
        el.innerHTML = `<div class="bar"><span class="st"></span>` +
          `<button data-act="toggle" type="button"></button>` +
          `<button data-act="trigger" type="button" title="한 장 찍기">📸</button>` +
          `<button data-act="save" type="button" title="이 칸 지금 영상을 데이터셋에 저장">💾</button>` +
          `<button data-act="settings" type="button" title="이 칸 설정">⚙</button></div>`;
        box.appendChild(el);
      }
      Object.assign(el.style, { left: `${t.x * 100}%`, top: `${t.y * 100}%`, width: `${t.w * 100}%`, height: `${t.h * 100}%` });
      const st = el.querySelector(".st");
      st.textContent = runText(sl);
      st.className = "st " + sl.state;
      const toggle = el.querySelector('[data-act="toggle"]');
      const on = sl.state === "running" || sl.state === "waiting";
      toggle.textContent = on ? "⏸" : "▶";
      toggle.title = on ? "이 칸 정지" : "이 칸 실행";
      toggle.disabled = !sl.ok;
      const trig = el.querySelector('[data-act="trigger"]');
      trig.hidden = !sl.can_trigger;
      trig.disabled = sl.state !== "running";
      el.querySelector('[data-act="save"]').disabled = !sl.ok;
    }
    box.querySelectorAll(".multi-tile").forEach((el) => { if (!keep.has(el.dataset.i)) el.remove(); });
  }

  $("#multiOverlay").onclick = async (ev) => {
    const b = ev.target.closest("button[data-act]");
    if (!b || !state) return;
    ev.stopPropagation();
    const i = Number(b.closest(".multi-tile").dataset.i);
    const sl = state.slots[i];
    const what = b.dataset.act;
    if (what === "toggle") {
      const on = sl.state === "running" || sl.state === "waiting";
      command(`/cameras/${i}/${on ? "stop" : "start"}`, null);
    } else if (what === "trigger") {
      command(`/cameras/${i}/trigger`, null);
    } else if (what === "save") {
      const r = await saveSlot(i);
      if (r) toast(`${i + 1}번 칸을 데이터셋에 저장했습니다`, true);
    } else {
      command("/view", { layout: state.layout, focus: state.focus ?? -1, selected: i });
    }
  };

  // 칸 하나의 지금 영상을 데이터셋에 저장한다.
  //   i: 칸 번호 → 반환: 응답 또는 null
  function saveSlot(i) {
    return act(apiRoot + "/capture", { note: $("#multiCaptureNote").value.trim(), indexes: [i] });
  }

  // 고른 칸의 정보와 프로파일·노출·게인 입력을 채운다 (같은 칸이면 입력 중인 값은 그대로 둔다).
  function renderSlotPanel() {
    const s = state;
    const sl = s && s.selected !== null && s.selected !== undefined ? s.slots[s.selected] : null;
    $("#multiSlotCard").hidden = !sl;
    if (!sl) { slotKey = ""; return; }
    $("#multiSlotTitle").textContent = `${sl.index + 1}번`;
    $("#multiSlotInfo").innerHTML =
      `<dt>이름</dt><dd>${esc(sl.name)}</dd><dt>시리얼</dt><dd>${esc(sl.serial)}</dd>` +
      `<dt>모델</dt><dd>${esc(sl.model || "-")}</dd><dt>해상도</dt><dd>${sl.width ? `${sl.width}x${sl.height}` : "-"}</dd>` +
      `<dt>프레임 속도</dt><dd>${sl.frame_rate ?? "-"} fps 설정 · ${sl.fps} fps 받음</dd>`;
    $("#multiSnapshot").href = `${apiRoot}/cameras/${sl.index}/frame.jpg`;
    renderRunPanel(sl);
    const key = `${sl.index}|${sl.device_id}|${sl.profile}|${sl.ok}`;
    if (key === slotKey) return;
    slotKey = key;
    $("#multiProfile").innerHTML = `<option value="">자동 (모델로 선택)</option>` +
      s.profiles.map((p) => `<option value="${esc(p)}" ${p === sl.profile ? "selected" : ""}>${esc(p)}</option>`).join("");
    $("#multiExposure").value = sl.exposure_us ?? "";
    $("#multiGain").value = sl.gain_db ?? "";
    ["#multiExposure", "#multiGain", "#multiApply"].forEach((q) => { $(q).disabled = !sl.ok; });
  }

  // 고른 칸의 실행 상태 표시와 버튼을 갱신한다 (입력 칸은 칸이나 설정이 바뀔 때만 다시 채운다).
  //   sl: 칸 상태
  function renderRunPanel(sl) {
    const r = sl.run || {};
    $("#multiRunState").textContent = runText(sl);
    $("#multiRunState").className = "badge " + ({ running: "pass", waiting: "warn", error: "fail" }[sl.state] || "");
    const on = sl.state === "running" || sl.state === "waiting";
    $("#multiStart").disabled = !sl.ok || on;
    $("#multiStop").disabled = !on;
    $("#multiTrigger").disabled = sl.state !== "running" || !sl.can_trigger;
    const key = `${sl.index}|${sl.device_id}|${JSON.stringify(r)}`;
    if (key === runKey) return;
    runKey = key;
    $("#multiMode").innerHTML = Object.entries(state.run_modes).map(([k, m]) =>
      `<option value="${esc(k)}" ${k === r.mode ? "selected" : ""}>${esc(m.label)}</option>`).join("");
    $("#multiLine").innerHTML = state.trigger_lines.map((l) => `<option ${l === r.line ? "selected" : ""}>${l}</option>`).join("");
    $("#multiFps").value = r.fps ?? "";
    $("#multiFps").placeholder = `자동 (≤ ${sl.max_fps ?? "-"})`;
    $("#multiInterval").value = r.interval_s;
    $("#multiDelay").value = r.delay_s;
    $("#multiAutosave").checked = !!r.autosave;
    showModeInputs();
  }

  // 고른 실행 방식에 필요한 입력만 보인다 (어떤 입력이 필요한지는 서버의 run_modes[방식].fields / allows_autosave).
  function showModeInputs() {
    const m = (state && state.run_modes[$("#multiMode").value]) || { fields: [], allows_autosave: false };
    document.querySelectorAll("#multiSlotCard [data-field]").forEach((el) => { el.hidden = !m.fields.includes(el.dataset.field); });
    $("#multiAutosaveRow").hidden = !m.allows_autosave;
  }
  $("#multiMode").onchange = showModeInputs;

  // 격자 영상에서 누른 위치 → 칸 번호 (빈 칸이면 null).
  //   ev: 마우스 이벤트 → 반환: 카메라 칸 번호 또는 null
  function slotAt(ev) {
    if (!state || !state.connected) return null;
    if (state.focus !== null && state.focus !== undefined) return state.focus;
    const rect = ev.target.getBoundingClientRect();
    const col = Math.min(state.cols - 1, Math.floor((ev.clientX - rect.left) / rect.width * state.cols));
    const row = Math.min(state.rows - 1, Math.floor((ev.clientY - rect.top) / rect.height * state.rows));
    const i = row * state.cols + col;
    return i < state.slots.length ? i : null;
  }

  $("#multiStream").onclick = (ev) => {
    const i = slotAt(ev);
    if (i !== null) command("/view", { layout: state.layout, focus: state.focus, selected: i });
  };
  $("#multiStream").ondblclick = (ev) => {
    const i = slotAt(ev);
    if (i === null) return;
    const focused = state.focus !== null && state.focus !== undefined;
    command("/view", { layout: state.layout, focus: focused ? -1 : i, selected: i });
  };
  $("#multiRefresh").onclick = loadDevices;
  $("#multiConnect").onclick = async () => {
    $("#multiConnect").disabled = true;
    if (await command("/connect", { device_ids: picked }, `${picked.length}대를 연결했습니다.`)) loadDevices();
    $("#multiConnect").disabled = !picked.length;
  };
  $("#multiDisconnect").onclick = () => command("/disconnect", null, "멀티 뷰 연결을 끊었습니다.");
  $("#multiLayout").onchange = () => command("/view", {
    layout: Number($("#multiLayout").value), focus: -1, selected: state?.selected ?? -1 });
  $("#multiGrid").onclick = () => command("/view", { layout: state?.layout, focus: -1, selected: state?.selected ?? -1 });
  $("#multiReopen").onclick = () => {
    if (state?.selected === null || state?.selected === undefined) return;
    slotKey = "";
    command(`/cameras/${state.selected}/reopen`, { profile: $("#multiProfile").value }, "칸을 다시 열었습니다.");
  };
  $("#multiApply").onclick = () => {
    if (state?.selected === null || state?.selected === undefined) return;
    // 입력 칸 값을 숫자로 (비었거나 숫자가 아니면 null)
    //   q: 입력 칸의 CSS 선택자 → 반환: 숫자 또는 null
    const num = (q) => { const v = parseFloat($(q).value); return Number.isFinite(v) ? v : null; };
    slotKey = "";
    command(`/cameras/${state.selected}`, { exposure_us: num("#multiExposure"), gain_db: num("#multiGain") },
            "노출·게인을 적용했습니다.");
  };
  // 고른 칸 번호 (없으면 null).
  const sel = () => (state && state.selected !== null && state.selected !== undefined ? state.selected : null);
  $("#multiStart").onclick = () => { if (sel() !== null) command(`/cameras/${sel()}/start`, null); };
  $("#multiStop").onclick = () => { if (sel() !== null) command(`/cameras/${sel()}/stop`, null); };
  $("#multiTrigger").onclick = () => { if (sel() !== null) command(`/cameras/${sel()}/trigger`, null); };
  $("#multiStartAll").onclick = () => command("/start", {}, "모든 칸을 실행합니다 (칸마다 시작 지연 뒤에).");
  $("#multiStopAll").onclick = () => command("/stop", {}, "모든 칸을 멈췄습니다.");
  $("#multiRunApply").onclick = () => {
    if (sel() === null) return;
    // 입력 칸 값을 숫자로 (비었거나 숫자가 아니면 null)
    //   q: 입력 칸의 CSS 선택자 → 반환: 숫자 또는 null
    const num = (q) => { const v = parseFloat($(q).value); return Number.isFinite(v) ? v : null; };
    const mode = $("#multiMode").value;
    const allowsAutosave = !!(state.run_modes[mode] || {}).allows_autosave;
    runKey = "";
    command(`/cameras/${sel()}/run`, {
      mode, fps: num("#multiFps") ?? 0, interval_s: num("#multiInterval"), delay_s: num("#multiDelay") ?? 0,
      line: $("#multiLine").value, autosave: allowsAutosave && $("#multiAutosave").checked,
    }, `${sel() + 1}번 칸 실행 방식을 바꿨습니다.`);
  };
  $("#multiSlots").onclick = (ev) => {
    const tr = ev.target.closest("tr[data-i]");
    if (tr && state) command("/view", { layout: state.layout, focus: state.focus ?? -1, selected: Number(tr.dataset.i) });
  };

  // 정상인 칸들의 지금 프레임을 데이터셋(라벨링)에 한 묶음으로 저장한다.
  $("#multiCapture").onclick = async () => {
    const btn = $("#multiCapture");
    btn.disabled = true;
    const r = await act(apiRoot + "/capture", { note: $("#multiCaptureNote").value.trim() });
    btn.disabled = false;
    if (!r) return;
    const skipped = r.skipped.map((x) => `${x.index + 1}번(${x.reason})`).join(", ");
    const spread = r.saved.length > 1 ? ` · 칸 사이 시각 차 ${r.spread_ms} ms (동기 촬영 아님)` : "";
    $("#multiCaptureResult").textContent = `${r.saved.length}장 저장 (묶음 ${r.group_id})${spread}` + (skipped ? ` · 건너뜀: ${skipped}` : "");
    toast(`${r.saved.length}장을 데이터셋에 저장했습니다`, true);
  };

  // 탭을 바꾸면 보이지 않는 격자 영상 요청을 닫는다 (서버 인코딩·네트워크 절약).
  document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
    if (tab.dataset.tab === "multi") {
      loadDevices();
      startStream();
      api(apiRoot + "/status").then(render).catch((e) => toast(e.message));
    } else {
      $("#multiStream").removeAttribute("src");
    }
  }));

  connectWs();
  if (visible()) $('.tab[data-tab="multi"]').click();
})();
