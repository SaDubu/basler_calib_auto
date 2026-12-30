// 설정 탭: 촬영 설정(노출·게인)과 체커보드는 바꿀 수 있고, 나머지는 읽기 쉽게 보여 주기만 한다.
// app.js 의 $, esc, api, act, toast 를 함께 쓴다.
"use strict";

(() => {
  // 바꿀 수 있는 촬영 설정. range 는 카메라 범위를 모를 때 쓰는 슬라이더 범위, max 는 슬라이더 최대 (숫자 칸에는 더 큰 값도 넣을 수 있음)
  const FIELDS = [
    { key: "exposure_us", label: "노출 시간", unit: "µs", step: 1, digits: 0, range: [10, 100000], max: 100000, log: true },
    { key: "gain_db", label: "게인", unit: "dB", step: 0.1, digits: 1, range: [0, 24], max: 48 },
  ];
  const HANDHELD_US = 5000;   // 보드를 손으로 들 때 권장하는 노출 상한 (µs)
  const SLIDER_STEPS = 1000;  // 슬라이더 눈금 수
  let data = null;            // 서버의 설정 전체 (GET /api/settings)
  let draft = {};             // 화면에서 고치고 있는 촬영 설정
  let sendTimer = null, sending = false, resend = false;
  let busy = false;           // 촬영·계산 중이면 true (설정을 바꿀 수 없음)
  let connected = null;       // 상태 알림으로 받은 모노 카메라 연결 여부

  // 설정 탭이 열려 있는지.
  //   반환: true / false
  const visible = () => $("#tab-settings").classList.contains("active");
  // 선택 상자에서 고른 프로파일.
  //   반환: {name, profile, approx_K} 또는 undefined
  const selected = () => data?.profiles.find((p) => p.name === $("#profileSelect").value);
  // 고른 프로파일이 지금 연결된 카메라가 쓰는 것인지 (바꾸면 영상에 바로 보임).
  //   반환: true / false
  const isLive = () => data.camera.connected && selected()?.name === data.active;
  // 프로파일 파일에 저장된 촬영 설정 값.
  //   반환: {exposure_us, gain_db}
  const saved = () => Object.fromEntries(FIELDS.map((f) => [f.key, selected().profile.acquisition[f.key]]));
  // 두 값이 화면에서 같은 값인지.
  //   a, b: 숫자 → 반환: true / false
  const same = (a, b) => Math.abs(a - b) < 1e-6;

  // 항목의 슬라이더 범위 (연결된 카메라가 알려 준 범위가 있으면 그 안으로 줄임).
  //   f: FIELDS 항목 → 반환: [최소, 최대]
  function sliderRange(f) {
    const limit = isLive() && data.camera.limits[f.key];
    if (!limit) return f.range;
    return [f.log ? limit[0] : Math.max(limit[0], f.range[0]), Math.min(limit[1], f.max)];
  }
  // 값을 슬라이더 위치로 바꾼다 (노출은 로그 눈금).
  //   f: FIELDS 항목, v: 값 → 반환: 0 ~ SLIDER_STEPS
  function toSlider(f, v) {
    const [lo, hi] = sliderRange(f);
    const t = f.log ? Math.log(v / lo) / Math.log(hi / lo) : (v - lo) / (hi - lo);
    return Math.round(SLIDER_STEPS * Math.min(1, Math.max(0, t)));
  }
  // 슬라이더 위치를 값으로 바꾼다. 노출은 유효 숫자 2자리로 맞춰 읽기 쉬운 값이 되게 한다.
  //   f: FIELDS 항목, pos: 슬라이더 위치 → 반환: 값
  function fromSlider(f, pos) {
    const [lo, hi] = sliderRange(f);
    const t = pos / SLIDER_STEPS;
    if (!f.log) return Number((lo + t * (hi - lo)).toFixed(f.digits));
    const v = Number((lo * (hi / lo) ** t).toPrecision(2));
    return Math.min(hi, Math.max(lo, v));
  }

  // ---------------------------------------------------------------- 불러오기
  // 설정 전체를 받아 탭을 다시 그린다.
  async function load() {
    try {
      show(await api("/api/settings"));
    } catch (e) {
      toast(e.message);
    }
  }
  // 받은 설정으로 탭 전체를 그린다.
  //   next: GET /api/settings 응답, keep: 계속 골라 둘 프로파일 이름 (없으면 사용 중인 것)
  function show(next, keep) {
    data = next;
    $("#profileSelect").innerHTML = data.profiles.map((p) =>
      `<option value="${esc(p.name)}">${esc(p.name)}${p.name === data.active ? " (사용 중)" : ""}</option>`).join("");
    $("#profileSelect").value = keep || data.active;
    showProfile();
    showBoard();
    showCriteria();
  }

  // ---------------------------------------------------------------- 촬영 설정
  // 고른 프로파일의 촬영 설정과 사양을 보여 준다.
  function showProfile() {
    const p = selected();
    $("#btnProfile").disabled = busy || !p || p.name === data.active;
    $("#acqCard").hidden = !p?.profile;
    if (!p?.profile) {
      $("#cameraSpec").innerHTML = `<p class="note">${esc(p?.error || "프로파일이 없습니다.")}</p>`;
      return;
    }
    draft = isLive() ? { ...data.camera.values } : saved();
    $("#acqFields").innerHTML = FIELDS.map((f) => `
      <div class="set-field" data-key="${f.key}">
        <label for="acq_${f.key}">${f.label}</label>
        <input type="range" min="0" max="${SLIDER_STEPS}" aria-label="${f.label} 슬라이더">
        <span class="set-number"><input id="acq_${f.key}" type="number" step="${f.step}"> ${f.unit}</span>
        <p class="note" data-hint></p>
      </div>`).join("");
    document.querySelectorAll("#acqFields .set-field").forEach((row) => {
      const f = FIELDS.find((x) => x.key === row.dataset.key);
      const [slider, number] = row.querySelectorAll("input");
      slider.oninput = () => edit(f, fromSlider(f, Number(slider.value)), slider);
      number.oninput = () => edit(f, number.value === "" ? NaN : Number(number.value), number);
    });
    $("#acqError").textContent = "";
    drawAcquisition();
    drawSpeed();
    drawPreview();
    showSpec(p);
  }
  // 값 하나를 고친다. 연결된 카메라의 프로파일이면 잠시 뒤 카메라에 적용한다.
  //   f: FIELDS 항목, value: 새 값, from: 사용자가 만지고 있는 입력 칸 (다시 쓰지 않음)
  function edit(f, value, from) {
    draft[f.key] = value;
    drawAcquisition(from);
    if (isLive()) queueTry();
  }
  // 고친 값이 모두 숫자인지.
  //   반환: true / false
  const draftValid = () => FIELDS.every((f) => Number.isFinite(draft[f.key]));

  // 입력 칸·도움말·버튼을 고친 값에 맞춘다.
  //   from: 다시 쓰지 않을 입력 칸 (사용자가 만지는 중)
  function drawAcquisition(from) {
    const file = saved();
    const dirty = FIELDS.some((f) => !same(draft[f.key], file[f.key]));
    for (const f of FIELDS) {
      const row = document.querySelector(`#acqFields [data-key="${f.key}"]`);
      const [slider, number] = row.querySelectorAll("input");
      const v = draft[f.key];
      if (Number.isFinite(v)) {
        if (from !== slider) slider.value = toSlider(f, v);
        if (from !== number) number.value = Number(v.toFixed(3));
      }
      slider.disabled = number.disabled = busy;
      row.querySelector("[data-hint]").textContent = hint(f.key);
    }
    $("#acqState").textContent = dirty ? "저장 안 됨" : "저장됨";
    $("#acqState").className = `badge ${dirty ? "warn" : "pass"}`;
    $("#acqSave").disabled = busy || !dirty || !draftValid();
    $("#acqRevert").disabled = busy || !dirty;
    $("#acqNote").textContent = busy ? "촬영·계산 중에는 바꿀 수 없습니다. 모노 탭에서 촬영을 먼저 중지하세요."
      : isLive() ? "움직이면 카메라에 바로 적용됩니다. 저장하지 않으면 다시 연결할 때 저장된 값으로 돌아갑니다."
        : "지금 연결된 카메라의 프로파일이 아니어서 영상에는 바로 보이지 않습니다. 저장하면 다음 연결부터 적용됩니다.";
  }
  // 항목 아래에 보여 줄 도움말 (값에 따라 주의할 점을 바꿔 보여 줌).
  //   key: 항목 이름 → 반환: 문구
  function hint(key) {
    const { exposure_us: us, gain_db: db } = draft;
    if (key === "exposure_us") {
      const ms = Number.isFinite(us) ? `${Number((us / 1000).toFixed(3))} ms. ` : "";
      return ms + (us > HANDHELD_US ? "⚠ 보드를 손으로 들면 흔들려 찍힐 수 있습니다 (5,000 µs 이하 권장)."
        : "길수록 밝아지지만 움직임에 약해집니다.");
    }
    return db > 0 ? "⚠ 밝아지는 만큼 노이즈도 늘어납니다. 노출과 조명을 먼저 조절하세요." : "0 dB 가 가장 깨끗합니다.";
  }

  // 자동으로 정해진 프레임 속도를 보여 준다 (바꾸는 칸은 없음).
  function drawSpeed() {
    $("#acqSpeed").textContent = isLive() ? `프레임 속도: 자동 (지금 ${data.camera.frame_rate} fps)`
      : "프레임 속도: 자동 (연결하면 정해집니다)";
  }

  // 마지막 값만 카메라에 보내도록 잠깐 모았다가 보낸다 (슬라이더를 끄는 동안 요청이 쌓이지 않게).
  function queueTry() {
    clearTimeout(sendTimer);
    sendTimer = setTimeout(sendTry, 150);
  }
  // 고친 값을 카메라에 적용한다 (저장하지 않음). 보내는 중이면 끝난 뒤 마지막 값을 한 번 더 보낸다.
  async function sendTry() {
    if (sending) { resend = true; return; }
    if (!draftValid()) { $("#acqError").textContent = "숫자를 입력하세요."; return; }
    sending = true;
    try {
      data.camera = await api("/api/settings/acquisition/try", { method: "POST", body: draft });
      $("#acqError").textContent = "";
      drawSpeed();
    } catch (e) {
      $("#acqError").textContent = e.message;
    } finally {
      sending = false;
      if (resend) { resend = false; sendTry(); }
    }
  }
  $("#acqSave").onclick = async () => {
    clearTimeout(sendTimer);
    const name = selected().name;
    const r = await act(`/api/settings/acquisition/${encodeURIComponent(name)}`, draft, "촬영 설정을 저장했습니다");
    if (r) show(r, name);
  };
  $("#acqRevert").onclick = () => {
    draft = saved();
    $("#acqError").textContent = "";
    drawAcquisition();
    if (isLive()) queueTry();
  };

  // 실시간 영상을 연결하거나 끊는다 (탭이 닫혀 있거나 카메라가 없으면 끊음).
  function drawPreview() {
    const img = $("#setStream");
    const on = visible() && !!data && isLive();
    img.hidden = !on;
    $("#setNoStream").hidden = on;
    if (!on) { img.removeAttribute("src"); return; }
    $("#setSimulated").hidden = !data.camera.simulated;
    if (!img.getAttribute("src")) img.src = "/api/stream.mjpg?t=" + Date.now();
  }

  // ---------------------------------------------------------------- 체커보드
  // 저장된 체커보드 값을 입력 칸에 넣는다.
  function showBoard() {
    $("#boardCols").value = data.board.inner_cols;
    $("#boardRows").value = data.board.inner_rows;
    $("#boardSquare").value = data.board.square_mm;
    drawBoard();
  }
  // 입력 칸의 체커보드 값.
  //   반환: {inner_cols, inner_rows, square_mm}
  const boardDraft = () => ({
    inner_cols: Number($("#boardCols").value), inner_rows: Number($("#boardRows").value), square_mm: Number($("#boardSquare").value),
  });
  // 체커보드 값의 잘못된 점.
  //   b: boardDraft() → 반환: 문구 (문제가 없으면 "")
  function boardProblem(b) {
    const corner = (n) => Number.isInteger(n) && n >= 3 && n <= 50;
    if (!corner(b.inner_cols) || !corner(b.inner_rows)) return "안쪽 코너 수는 3 ~ 50 사이의 정수로 입력하세요.";
    if (b.inner_cols === b.inner_rows) return "가로와 세로 코너 수가 같으면 보드 방향을 알 수 없습니다.";
    if (!(b.square_mm > 0 && b.square_mm <= 1000)) return "한 칸 크기는 0 보다 크고 1000 mm 이하로 입력하세요.";
    return "";
  }
  // 체커보드 그림(칸과 세는 코너 점), 설명, 저장 버튼을 입력 값에 맞춘다.
  function drawBoard() {
    const b = boardDraft();
    const problem = boardProblem(b);
    const dirty = Object.keys(b).some((k) => !same(b[k], data.board[k]));
    document.querySelectorAll("#boardCard input").forEach((el) => { el.disabled = busy; });
    $("#boardSave").disabled = busy || !dirty || !!problem;
    $("#boardRevert").disabled = busy || !dirty;
    $("#boardState").textContent = dirty ? "저장 안 됨" : "저장됨";
    $("#boardState").className = `badge ${dirty ? "warn" : "pass"}`;
    $("#boardError").textContent = problem;
    if (problem) { $("#boardDrawing").innerHTML = ""; $("#boardSummary").textContent = ""; return; }
    const [cols, rows] = [b.inner_cols + 1, b.inner_rows + 1];
    let cells = "", dots = "";
    for (let r = 0; r < rows; r++) for (let c = r % 2; c < cols; c += 2) cells += `M${c} ${r}h1v1h-1z`;
    for (let r = 1; r < rows; r++) for (let c = 1; c < cols; c++) dots += `<circle cx="${c}" cy="${r}" r=".14"/>`;
    $("#boardDrawing").innerHTML = `<svg viewBox="-.3 -.3 ${cols + 0.6} ${rows + 0.6}" role="img" aria-label="체커보드 ${cols} × ${rows}칸">
      <rect x="-.3" y="-.3" width="${cols + 0.6}" height="${rows + 0.6}" fill="#fff"/><path d="${cells}" fill="#111"/><g fill="var(--accent)">${dots}</g></svg>`;
    // 소수점 아래 불필요한 자리를 없앤 길이 글자
    const mm = (n) => Number((n * b.square_mm).toFixed(2));
    $("#boardSummary").textContent = `검은 칸과 흰 칸을 합쳐 ${cols} × ${rows}칸, 무늬 크기 ${mm(cols)} × ${mm(rows)} mm` +
      (b.inner_cols % 2 === b.inner_rows % 2 ? " · 한쪽은 홀수, 한쪽은 짝수인 보드를 권장합니다" : "");
  }
  document.querySelectorAll("#boardCard input").forEach((el) => { el.oninput = drawBoard; });
  $("#boardRevert").onclick = showBoard;
  $("#boardSave").onclick = async () => {
    const r = await act("/api/settings/board", boardDraft(), "체커보드 설정을 저장했습니다. 다음 촬영부터 적용됩니다");
    if (r) { data.board = r.board; showBoard(); }
  };

  // ---------------------------------------------------------------- 조회 전용
  // [이름, 값] 목록을 표로 만든다 (값이 없으면 '-').
  //   rows: [[이름, 값], ...] → 반환: HTML
  const table = (rows) => `<div class="kv">${rows.map(([k, v]) => `<div>${esc(k)}</div><div>${esc(v ?? "-")}</div>`).join("")}</div>`;
  // 카메라·렌즈·전송 사양 표를 그린다.
  //   p: 프로파일 항목
  function showSpec(p) {
    const { camera: c, sensor: s, lens, acquisition: a, gige: g } = p.profile;
    $("#cameraSpec").innerHTML = table([
      ["카메라 모델", c.model],
      ["해상도", `${s.width} × ${s.height} px`],
      ["픽셀 크기", `${s.pixel_size_um} µm`],
      ["셔터", { rolling: "롤링", global: "글로벌" }[s.shutter] || s.shutter],
      ["렌즈 초점거리", lens.focal_length_mm == null ? null : `${lens.focal_length_mm} mm`],
      ["영상 형식", `${a.pixel_format} (${a.pixel_format.startsWith("Mono") ? "흑백" : "컬러"})`],
      ["연결 방식", c.interface],
      ["패킷 크기", `${g.packet_size} bytes`],
    ]);
    $("#cameraSpecFile").textContent = `config/cameras/${p.name}.yaml`;
    $("#profileView").textContent = JSON.stringify({ ...p.profile, "근사 카메라 행렬 (가이드용)": p.approx_K || p.approx_K_error }, null, 2);
  }
  // 촬영·합격 기준 표를 그린다.
  function showCriteria() {
    const cfg = data.calibration_config;
    const { capture = {}, guide = {}, coverage = {}, acceptance = {}, stereo = {}, acceptance_stereo: as = {} } = cfg;
    const unit = (v, u) => (v == null ? null : `${v}${u}`);
    $("#criteriaView").innerHTML = table([
      ["모노 촬영 장수", `목표 ${capture.target_images}장, 최소 ${capture.min_images}장`],
      ["스테레오 촬영 쌍", `목표 ${stereo.target_pairs}쌍, 최소 ${stereo.min_pairs}쌍`],
      ["기본 작업 거리", guide.working_distance_mm == null ? "화면 비율로 정함" : `${guide.working_distance_mm / 10} cm`],
      ["보드 기울임 각도", unit(guide.tilt_deg, "°")],
      ["모노 합격 기준", `평균 오차(RMS) ${acceptance.max_rms_px} px 이하, 화면 ${Math.round(coverage.min_coverage * 100)}% 이상`],
      ["스테레오 합격 기준", `평균 오차(RMS) ${as.max_rms_px} px 이하, 길이 오차 ${as.max_length_err_pct}% 이하`],
    ]);
    $("#configView").textContent = JSON.stringify(cfg, null, 2);
  }

  // ---------------------------------------------------------------- 이벤트
  $("#profileSelect").onchange = showProfile;
  $("#btnProfile").onclick = async () => {
    if (await act("/api/profiles/active", { name: $("#profileSelect").value }, "프로파일을 바꿨습니다")) load();
  };
  $("#btnOpenSettings").onclick = () => $('.tab[data-tab="settings"]').click();
  // 모노 카메라 상태가 올 때마다 부른다 (app.js renderStatus). 연결이나 촬영 여부가 바뀐 때만 다시 그린다.
  //   s: /ws/status 상태
  window.onMonoStatus = (s) => {
    const nextBusy = ["capturing", "calibrating"].includes(s.state);
    const key = `${s.camera.connected}|${s.camera.info?.serial || ""}|${s.camera.profile}`;
    if (nextBusy === busy && key === connected) return;
    const changed = key !== connected;
    busy = nextBusy;
    connected = key;
    if (!visible() || !data) return;
    if (changed) load();
    else { $("#btnProfile").disabled = busy || selected()?.name === data.active; if (selected()?.profile) drawAcquisition(); drawBoard(); }
  };
  document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
    if (visible()) load();
    else if (data) drawPreview();
  }));
  if (visible()) load();   // 주소가 #settings 로 열렸을 때
})();
