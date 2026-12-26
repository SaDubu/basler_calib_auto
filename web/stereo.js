(() => {
  "use strict";

  const apiRoot = "/api/stereo";
  const roles = [["left", "왼쪽", "Left"], ["right", "오른쪽", "Right"]];
  const metricLabels = {
    rms: ["재투영 RMS", "px"], epipolar: ["에피폴라 오차", "px"],
    row_alignment: ["정렬 후 행 오차 (95백분위)", "px"], length: ["길이 오차", "%"],
    plane: ["평면 RMS", "mm"],
  };
  const poseNames = { front: "정면", left_far: "왼쪽을 멀리 기울임", right_far: "오른쪽을 멀리 기울임",
                      top_far: "위쪽을 멀리 기울임", bottom_far: "아래쪽을 멀리 기울임" };
  const colNames = ["왼쪽", "가운데", "오른쪽"];
  const rowNames = ["위", "가운데", "아래"];
  let state = null;
  let socket = null;
  let busy = false;
  let rigKey = "";
  let thumbKey = "";
  let selected = "";
  let loadSequence = 0;
  let displaySerials = { left: "", right: "" };
  let resultRows = [];
  let liveResult = null;

  // 같은 문구는 다시 그리지 않아 읽기 프로그램의 반복 알림을 줄인다.
  //   selector: CSS 선택자, text: 보여 줄 글자 → 반환: 없음
  function setText(selector, text) {
    const element = $(selector);
    if (element.textContent !== text) element.textContent = text;
  }

  // 목록을 읽어 선택한 리그 또는 기본 리그를 유지한다.
  async function loadRigs() {
    try {
      const data = await api(apiRoot + "/rigs");
      const select = $("#stereoRig");
      const wanted = select.value || state?.rig.name || data.default;
      select.replaceChildren(...data.rigs.map((rig) => {
        const option = new Option(rig.error ? rig.name + " (설정 오류)" : rig.name, rig.name);
        option.disabled = Boolean(rig.error);
        option.title = rig.error || "";
        return option;
      }));
      const choices = [...select.options].filter((option) => !option.disabled);
      select.value = choices.some((option) => option.value === wanted) ? wanted : choices[0]?.value ?? "";
      updateButtons();
    } catch (error) {
      toast(error.message);
    }
  }

  // 현재 카메라의 시리얼과 일치하고 무결한 모노 결과만 표시한다.
  //   serials: {left, right} 카메라 시리얼 (빈 문자열 = 연결 안 됨) → 반환: 없음 (선택 목록을 채움)
  async function loadMonoResults(serials) {
    displaySerials = serials;
    const choices = roles.map(([, , id]) => $("#stereo" + id + "Result"));
    const old = choices.map((select) => ({ value: select.value, serial: select.dataset.serial }));
    choices.forEach((select, index) => {
      const serial = serials[roles[index][0]];
      select.dataset.serial = serial;
      select.replaceChildren(new Option(serial ? "쌍 사진으로 계산" : "리그 연결 후 선택", ""));
    });
    if (!serials.left && !serials.right) return;
    try {
      const results = await api("/api/results");
      if (displaySerials !== serials) return;
      roles.forEach(([role, , id], index) => {
        const select = $("#stereo" + id + "Result");
        const matching = results.filter((result) => result.integrity && result.serial === serials[role]);
        matching.forEach((result) => select.add(new Option(result.version, result.version)));
        if (old[index].serial === serials[role] && matching.some((result) => result.version === old[index].value)) {
          select.value = old[index].value;
        }
      });
    } catch (error) {
      toast(error.message);
    }
  }

  // 촬영과 연결 상태에 맞춰 사용할 수 있는 버튼만 활성화한다.
  function updateButtons() {
    const phase = state?.state;
    const shooting = phase === "capturing";
    const calculating = phase === "calibrating";
    const connected = state?.rig.connected;
    $("#stereoRig").disabled = busy || shooting || calculating;
    $("#stereoConnect").disabled = busy || shooting || calculating || !$("#stereoRig").value;
    $("#stereoDisconnect").disabled = busy || shooting || calculating || !(connected || state?.rig.error);
    $("#stereoStart").disabled = busy || shooting || calculating || !connected;
    $("#stereoStop").disabled = busy || !shooting;
    $("#stereoSkip").disabled = busy || !shooting || !connected || state?.session?.current == null;
    $("#stereoCapture").disabled = busy || !shooting || !connected || !state?.frame?.dt_ok;
    $("#stereoCalibrate").disabled = busy || !(shooting || phase === "stopped") || !state?.session?.can_calibrate;
    roles.forEach(([, , id]) => { $("#stereo" + id + "Result").disabled = !connected || busy || shooting || calculating; });
    $("#rawCapture").disabled = busy || !connected || !$("#rawScene").value.trim();
    ["#stereoNear", "#stereoFar"].forEach((id) => { $(id).disabled = !connected || busy || shooting || calculating; });
  }

  // 작업 거리 입력칸(cm)에서 mm 값을 읽는다. 비었으면 null (서버가 리그 설정 범위를 씀).
  //   selector: 입력칸의 CSS 선택자 → 반환: 거리 (mm) 또는 null
  function readDistance(selector) {
    const text = $(selector).value.trim();
    return text === "" ? null : Number(text) * 10;
  }

  // 연결된 리그의 기본 작업 거리 범위를 입력칸 안내로 보여 준다.
  //   range: [가까움, 멂] (mm), 리그가 없으면 null → 반환: 없음
  function renderDistanceHint(range) {
    const text = range ? Math.round(range[0] / 10) + " ~ " + Math.round(range[1] / 10) : "";
    $("#stereoNear").placeholder = range ? String(Math.round(range[0] / 10)) : "가까움";
    $("#stereoFar").placeholder = range ? String(Math.round(range[1] / 10)) : "멂";
    setText("#stereoDistanceNote", range
      ? `비우면 리그 설정 범위(${text} cm)를 3단계로 나눠 씁니다. 가까운 값과 먼 값을 둘 다 입력하세요.` : "");
  }

  // 시리얼, 동기 방식과 좌우 영상 짝짓기 수치를 표시한다.
  //   rig: 서버 상태의 rig 부분 → 반환: 없음
  function renderRig(rig) {
    const chip = $("#stereoChip");
    chip.className = "chip " + (rig.connected ? "ok" : "err");
    chip.title = rig.error || "";
    setText("#stereoChip", rig.connected
      ? "● " + rig.name + " · " + fmt(rig.fps, 1) + " fps"
      : "● " + (rig.error ? "리그 연결 오류" : "리그 연결 안 됨"));
    const serials = Object.fromEntries(roles.map(([role]) => [role, rig.connected ? rig.info?.[role]?.serial || "" : ""]));
    const newKey = JSON.stringify([rig.name, serials]);
    if (newKey !== rigKey) {
      rigKey = newKey;
      loadMonoResults(serials);
      if (rig.connected && [...$("#stereoRig").options].some((option) => option.value === rig.name)) {
        $("#stereoRig").value = rig.name;
      }
    }
    const mode = rig.info?.sync_mode;
    // 좌우 장수를 한 줄 글자로 만든다.
    //   v: {left, right} 또는 없음 → 반환: "왼쪽 / 오른쪽" (없으면 "—")
    const counts = (v) => v ? `${v.left} / ${v.right}` : "—";
    // 시각 차를 소수 둘째 자리 글자로 만든다.
    //   v: 시각 차 (ms) 또는 없음 → 반환: 문자열 (없으면 "—")
    const delta = (v) => v == null ? "—" : fmt(v, 2);
    const modeName = { hardware: "하드웨어", action: "GigE 액션", software: "자유 실행", software_trigger: "좌우 SW 트리거", fake: "시뮬레이션" }[mode];
    const items = [
      ["왼쪽 시리얼", serials.left || "—"], ["오른쪽 시리얼", serials.right || "—"],
      ["동기 방식", modeName || "—"], ["성공 쌍 / 제외 장", rig.pairing ? `${rig.pairing.pairs} / ${rig.pairing.rejected}` : "—"],
      ["수신 장수 (좌/우)", counts(rig.frame_counts)],
      ["취득 실패 (좌/우)", counts(rig.stream?.incomplete)],
      ["최근 성공 / 허용", rig.pairing ? `${delta(rig.dt_ms)} / ${fmt(rig.pairing.max_dt_ms, 1)} ms` : "—"],
    ];
    if (rig.last_rejected_dt_ms != null) {
      items.push(["최근 제외 시각 차", delta(rig.last_rejected_dt_ms) + " ms"]);
    }
    const info = $("#stereoRigInfo");
    const markup = items.map(([label, value]) => `<dt>${label}</dt><dd>${esc(value)}</dd>`).join("");
    if (info.innerHTML !== markup) info.innerHTML = markup;
    const warning = $("#stereoWarning");
    warning.hidden = !rig.warning;
    setText("#stereoWarning", rig.warning || "");
    renderDistanceHint(rig.connected ? rig.working_range_mm : null);
    const notes = [];
    if (rig.error) notes.push(rig.error);
    if (rig.connected && state?.state === "idle" && mode !== "fake") notes.push("왼쪽 렌즈를 잠시 가려 화면의 좌우가 맞는지 확인하세요.");
    if (rig.connected && ["software", "software_trigger"].includes(mode)) notes.push("체커보드가 정지한 상태에서만 촬영하세요.");
    setText("#stereoConnectionNote", notes.join(" "));
  }

  // 현재 목표의 거리와 최근 촬영한 쌍을 갱신한다.
  //   session: 촬영 세션의 진행 상태 (없으면 null), phase: 세션 상태 이름 → 반환: 없음
  function renderProgress(session, phase) {
    const current = phase === "capturing" ? session?.targets.find((target) => target.id === session.current) : null;
    const progress = $("#stereoProgress");
    progress.max = session?.target_pairs || 1;
    progress.value = session?.captured || 0;
    setText("#stereoProgressText", (STATE_KO[phase] || phase) +
      (session ? ` · ${session.captured} / ${session.target_pairs}쌍` : ""));
    $("#stereoDistances").innerHTML = (session?.distances || []).map((distance) =>
      `<span class="chip ${distance === current?.distance_mm ? "current" : ""}">${fmt(distance, 0)} mm</span>`).join("");
    const captures = session?.captures || [];
    const next = captures.join("/");
    if (next !== thumbKey) {
      thumbKey = next;
      $("#stereoCaptures").hidden = captures.length === 0;
      $("#stereoThumbs").innerHTML = captures.slice(-10).reverse().map((name) =>
        `<img loading="lazy" src="${apiRoot}/session/images/${encodeURIComponent(name)}?t=${Date.now()}" alt="${esc(name)}">`).join("");
    }
  }

  // 계산이 끝났지만 재촬영이 필요해 저장하지 못했을 때, 이유와 다시 찍을 위치 목록을 보여 준다.
  //   next: 서버 상태 전체, cal: 마지막 계산 결과 (없으면 null) → 반환: 없음 (재촬영할 곳이 없으면 숨김)
  function renderRecapture(next, cal) {
    const box = $("#stereoRecapture");
    const pending = (next.session?.targets || []).filter((target) => target.recapture && !target.done);
    const show = Boolean(cal?.recapture) && pending.length > 0 && next.state !== "done";
    box.hidden = !show;
    if (!show) {
      box.replaceChildren();
      return;
    }
    const items = pending.map((target) => {
      const place = `${colNames[target.pos[0]] ?? "?"}-${rowNames[target.pos[1]] ?? "?"}`;
      return `<li>${esc(place)} · ${esc(poseNames[target.pose] || target.pose)} · ${fmt(target.distance_mm, 0)} mm</li>`;
    }).join("");
    const markup = `<b>재촬영이 필요합니다 (결과를 아직 저장하지 않았습니다)</b>${esc(cal.message || "")}<ul>${items}</ul>`;
    if (box.innerHTML !== markup) box.innerHTML = markup;
  }

  // 왼쪽과 오른쪽의 판정, 이번 세션의 결과 요약을 갱신한다.
  //   next: 서버가 보낸 스테레오 상태 전체 → 반환: 없음 (화면과 버튼을 갱신)
  function renderStereoStatus(next) {
    state = next;
    renderRig(next.rig);
    renderProgress(next.session, next.state);
    for (const [role, , id] of roles) {
      const check = next.frame?.[role];
      $("#stereo" + id + "Checks").innerHTML = CHECKS.map(([key, label]) =>
        `<span class="${check?.[key]?.ok ? "ok" : ""}">${label}${check?.[key]?.ok ? " ✓" : ""}</span>`).join("");
    }
    setText("#stereoSyncCheck", next.frame
      ? `짝 시각 차 ${fmt(next.frame.dt_ms, 2)} ms · ${next.frame.dt_ok ? "허용 범위" : "범위 초과"}` : "");
    const hint = next.frame?.hints?.[0] || next.frame?.left?.hints?.[0] || next.frame?.right?.hints?.[0] ||
                 next.banner || (next.state === "calibrating" ? "스테레오 파라미터를 계산하고 있습니다." : "");
    setText("#stereoHint", hint);
    $("#stereoIntrinsicsUsed").hidden = !next.session;
    setText("#stereoIntrinsicsUsed", roles.map(([role, label]) =>
      label + " " + (next.intrinsics[role] ? "재사용 · " + next.intrinsics[role] : "함께 계산")).join(" / "));

    const cal = next.last_calibration;
    $("#stereoSummary").hidden = !cal;
    setText("#stereoSummary", cal ? (cal.error || (cal.recapture
      ? `재촬영 ${cal.recapture}곳 필요 · 결과 미저장`
      : `베이스라인 ${fmt(cal.baseline_mm, 2)} mm · ${cal.passed ? "합격" : "불합격"}`)) : "");
    $("#stereoOpenResult").hidden = !cal?.saved;
    renderRecapture(next, cal);
    updateButtons();
  }

  // 저장한 원본 쌍 목록을 그린다. 사용자가 쓴 문구는 textContent 로만 넣는다.
  //   data: {root: 저장 폴더, items: 원본 쌍 목록} → 반환: 없음
  function renderRawList(data) {
    setText("#rawRoot", data.root ? "저장 폴더: " + data.root : "");
    const list = $("#rawList");
    list.replaceChildren(...data.items.map((item) => {
      const li = document.createElement("li");
      const when = (item.captured_at || "").slice(5, 19).replace("T", " ");
      const dist = item.working_distance_mm ? ` · ${Math.round(item.working_distance_mm / 10)} cm` : "";
      li.append(`${item.kind === "empty_table" ? "[빈 작업대] " : ""}${item.scene_id} · ${(item.pattern_state || "").toUpperCase()}${dist} · ${when}`);
      for (const [side, label] of [["left", "왼쪽"], ["right", "오른쪽"]]) {
        const link = document.createElement("a");
        link.href = `${apiRoot}/pairs/${item.kind}/${encodeURIComponent(item.scene_id)}/${item.files[side]}?w=1100`;
        link.target = "_blank";
        link.rel = "noopener";
        link.textContent = label;
        li.append(link);
      }
      if (item.notes) li.append(" · " + item.notes);
      return li;
    }));
  }

  // 저장된 원본 쌍 목록을 서버에서 읽는다.
  async function loadRawPairs() {
    try {
      renderRawList(await api(apiRoot + "/pairs"));
    } catch (error) {
      toast(error.message);
    }
  }

  // 지금 보이는 동기 쌍을 원본으로 저장하고 목록을 갱신한다.
  async function captureRawPair() {
    if (busy) return;
    busy = true;
    updateButtons();
    try {
      const distance = $("#rawDistance").value.trim();
      const result = await act(apiRoot + "/pairs/capture", {
        scene_id: $("#rawScene").value.trim(), pattern_state: $("#rawPattern").value, kind: $("#rawKind").value,
        notes: $("#rawNotes").value, working_distance_mm: distance === "" ? null : Number(distance) * 10,
        target_ids: $("#rawTargets").value.split(",").map((t) => t.trim()).filter(Boolean),
      });
      if (result) {
        const saved = result.saved;
        toast(`원본 쌍 저장: ${saved.scene_id} ${saved.pair_index}번째 (${saved.files.left}, ${saved.files.right})`, true);
        if (saved.warnings?.length) toast(saved.warnings[0]);
        renderRawList(result.pairs);
      }
    } finally {
      busy = false;
      updateButtons();
    }
  }

  // 하나의 WebSocket으로 상태를 받고 연결이 끊어지면 재시도한다.
  function connectStereoWs() {
    if (socket) return;
    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    socket = new WebSocket(protocol + "//" + location.host + "/ws/stereo/status");
    socket.onmessage = (event) => renderStereoStatus(JSON.parse(event.data));
    socket.onclose = () => {
      socket = null;
      setTimeout(connectStereoWs, 1500);
    };
  }

  // 영상 탭을 보고 있을 때만 좌우 MJPEG를 요청한다.
  function startStereoStream() {
    const img = $("#stereoStream");
    if (!$("#tab-stereo").classList.contains("active") || img.getAttribute("src")) return;
    img.onerror = () => {
      img.removeAttribute("src");
      setTimeout(startStereoStream, 1500);
    };
    img.src = apiRoot + "/stream.mjpg?t=" + Date.now();
  }

  // 여러 촬영 명령이 동시에 제출되지 않도록 버튼을 잠근다.
  //   path: /api/stereo 뒤의 경로, body: 보낼 값 (없으면 생략), message: 성공했을 때 알림 (없으면 생략)
  //   반환: 없음 (성공하면 받은 상태로 화면을 갱신)
  async function command(path, body, message) {
    if (busy) return;
    busy = true;
    updateButtons();
    try {
      const status = await act(apiRoot + path, body, message);
      if (status) renderStereoStatus(status);
    } finally {
      busy = false;
      updateButtons();
    }
  }

  // 버전 키에서 서버가 기록한 날짜와 시간을 표시한다.
  //   version: 버전 이름 (날짜_시간) → 반환: "YYYY-MM-DD hh:mm:ss" (형식이 다르면 "—")
  function versionDate(version) {
    const date = /^(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/.exec(version);
    return date ? `${date[1]}-${date[2]}-${date[3]} ${date[4]}:${date[5]}:${date[6]}` : "—";
  }

  // 보기 전용 결과 목록을 불러온다. 변조된 결과는 흐리게 표시한다.
  async function loadStereoResults() {
    try {
      resultRows = await api(apiRoot + "/results");
      $("#stereoResultTable tbody").innerHTML = resultRows.map((row, i) => {
        const key = row.rig + "/" + row.version;
        const classes = (row.integrity ? "" : "integrity-failed ") + (selected === key ? "sel" : "");
        return `<tr class="${classes}">
          <td><button class="result-select" data-stereo-result="${i}">${esc(row.rig)}<br>${esc(row.version)}</button></td>
          <td>${versionDate(row.version)}</td><td>${row.integrity ? fmt(row.baseline_mm, 1) + " mm" : "—"}</td>
          <td>${row.integrity ? (row.passed ? "합격" : "불합격") : "—"}</td>
          <td>${row.integrity ? "정상" : "변경됨"}</td></tr>`;
      }).join("") || '<tr><td colspan="5">저장된 스테레오 결과가 없습니다.</td></tr>';
    } catch (error) {
      toast(error.message);
    }
  }

  // 선택한 버전의 행렬과 지표를 표시하고 실시간 정렬 미리보기를 연결한다.
  //   rig: 리그 이름, version: 결과 버전 → 반환: 없음 (상세 화면을 그림)
  async function showStereoResult(rig, version) {
    selected = rig + "/" + version;
    const request = ++loadSequence;
    const box = $("#stereoResultDetail");
    const base = apiRoot + "/results/" + encodeURIComponent(rig) + "/" + encodeURIComponent(version);
    history.replaceState(null, "", "#stereo-results/" + encodeURIComponent(rig) + "/" + encodeURIComponent(version));
    $("#stereoResultTable tbody").querySelectorAll("tr").forEach((row, i) => {
      const entry = resultRows[i];
      row.classList.toggle("sel", entry?.rig === rig && entry?.version === version);
    });
    box.innerHTML = '<p class="note">결과를 불러오는 중입니다.</p>';
    liveResult = null;
    let data;
    try {
      data = await api(base);
    } catch (error) {
      if (request === loadSequence) box.textContent = error.message;
      return;
    }
    if (request !== loadSequence) return;
    const report = data.report || {};
    const summary = report.summary || {};
    const files = ["stereo.yaml", "report.json", "left.yaml", "right.yaml"].filter((file) => data.files.includes(file));
    const links = files.map((file) =>
      `<a class="stereo-download" href="${base}/files/${file}">${file}</a>`).join("");
    const title = `<h2>${esc(rig)} / ${esc(version)}
      ${data.integrity ? `<span class="badge ${report.passed ? "pass" : "fail"}">${report.passed ? "합격" : "불합격"}</span>`
        : '<span class="badge warn">무결성 확인 실패</span>'}</h2>`;
    const actions = `<div class="actions">${links}<a class="stereo-download" href="${base}/download.zip">전체 다운로드 (ZIP)</a>
      ${data.integrity ? '<button id="stereoRectify">실시간 정렬 미리보기</button>' : ""}</div>`;
    if (!data.integrity) {
      box.innerHTML = title + actions + `<p class="note">${esc(data.integrity_error)}</p>`;
      return;
    }
    const matrices = ["K1", "D1", "K2", "D2", "R", "T"].map((key) =>
      `<div><h3>${key}</h3>${matrixHtml(data[key])}</div>`).join("");
    const checks = Object.entries(report.validation?.checks || {}).map(([key, check]) => {
      const [label, unit] = metricLabels[key] || [key, ""];
      return `<tr><td>${esc(label)}</td><td>${fmt(check.value, 4)} ${unit}</td><td>≤ ${fmt(check.limit, 3)} ${unit}</td>
        <td><span class="badge ${check.ok ? "pass" : "fail"}">${check.ok ? "통과" : "실패"}</span></td></tr>`;
    }).join("");
    const outliers = report.outlier || {};
    const maxPerPair = Object.fromEntries(Object.entries(outliers.per_pair_errors || {}).map(([name, errors]) =>
      [name, Math.max(...errors)]));
    const removed = Object.fromEntries((outliers.removed || []).map((entry) => [entry.name, entry]));
    const threshold = outliers.removed?.at(-1)?.threshold_px;
    const sources = roles.map(([role, label]) => {
      const src = report.meta?.mono_results?.[role];
      const hash = src?.sha256?.["calibration.yaml"];
      return `<div>${label}</div><div>${src ? esc(src.version) + (hash ? ` · <code>${esc(hash)}</code>` : "") : "쌍 사진으로 계산"}</div>`;
    }).join("");
    box.innerHTML = title + actions + `
      <div id="stereoRectifyBox"></div>
      <div class="kv"><div>베이스라인</div><div>${fmt(data.baseline_mm, 3)} mm</div>
        <div>두 카메라 사이 각도</div><div>${fmt(summary.angle_deg, 3)}°</div>
        <div>사용한 사진 쌍</div><div>${summary.n_pairs ?? "—"}</div>
        <div>검증에 남긴 쌍</div><div>${report.validation?.n_pairs ?? "—"}</div></div>
      <h3>검증 지표</h3><table><thead><tr><th>지표</th><th>값</th><th>기준</th><th>판정</th></tr></thead>
        <tbody>${checks}</tbody></table>
      ${report.warnings?.length ? `<ul class="note">${report.warnings.map((warning) => `<li>${esc(warning)}</li>`).join("")}</ul>` : ""}
      <h3>쌍별 재투영 오차 (좌우 중 큰 값)</h3>
      <div class="chart">${errorChart(maxPerPair, threshold, removed, "사진 쌍", "쌍")}</div>
      <div class="stereo-matrices">${matrices}</div>
      <h3>내부 파라미터 출처</h3><div class="kv stereo-info">${sources}</div>
      <div id="stereoResultShots"></div>`;
    liveResult = { rig, base };
    $("#stereoRectify").onclick = toggleRectification;
    renderCapturedImages($("#stereoResultShots"), base + "/images", base + "/images", true, base + "/recapture", "stereo");
  }

  // 정렬 영상을 열거나 닫는다. 연결된 리그가 달라지면 서버가 스트림을 끝낸다.
  function toggleRectification() {
    const box = $("#stereoRectifyBox");
    if (box.childElementCount) {
      box.replaceChildren();
      $("#stereoRectify").textContent = "실시간 정렬 미리보기";
      return;
    }
    if (!state?.rig.connected || state.rig.name !== liveResult.rig) {
      toast("이 결과를 만든 리그를 먼저 연결하세요.");
      return;
    }
    const img = new Image();
    img.className = "undist";
    img.alt = "수평선을 겹친 좌우 정렬 영상";
    img.onerror = () => {
      const note = document.createElement("p");
      note.className = "note";
      note.textContent = "리그 연결과 영상 해상도를 확인한 뒤 다시 열어 주세요.";
      img.replaceWith(note);
    };
    img.src = liveResult.base + "/rectify.mjpg?t=" + Date.now();
    box.append(img);
    $("#stereoRectify").textContent = "정렬 미리보기 닫기";
  }

  // 모드 탭을 전환하면 보이지 않는 영상 요청을 닫는다.
  document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
    if (tab.dataset.tab === "stereo") {
      loadRigs();
      loadRawPairs();
      startStereoStream();
      api(apiRoot + "/session/status").then(renderStereoStatus).catch((error) => toast(error.message));
    } else {
      $("#stereoStream").removeAttribute("src");
    }
    if (tab.dataset.tab === "stereo-results") loadStereoResults();
    else if ($("#stereoRectifyBox")?.childElementCount) toggleRectification();
  }));

  $("#stereoRig").onchange = updateButtons;
  $("#stereoRefresh").onclick = loadRigs;
  $("#stereoConnect").onclick = () => command("/connect", { rig: $("#stereoRig").value }, "리그를 연결했습니다.");
  $("#stereoDisconnect").onclick = () => command("/disconnect", null, "리그 연결을 끊었습니다.");
  $("#stereoStart").onclick = () => command("/session/start", {
    left_result: $("#stereoLeftResult").value || null, right_result: $("#stereoRightResult").value || null,
    near_mm: readDistance("#stereoNear"), far_mm: readDistance("#stereoFar"),
  }, "스테레오 가이드 촬영을 시작했습니다.");
  $("#stereoStop").onclick = () => command("/session/stop");
  $("#stereoSkip").onclick = () => command("/session/skip");
  $("#stereoCapture").onclick = () => command("/session/capture", null, "사진 쌍을 저장했습니다.");
  $("#stereoCalibrate").onclick = () => command("/calibrate");
  $("#rawCapture").onclick = captureRawPair;
  $("#rawScene").oninput = updateButtons;
  $("#stereoResultsRefresh").onclick = loadStereoResults;
  $("#stereoResultTable tbody").onclick = (event) => {
    const button = event.target.closest("[data-stereo-result]");
    const row = button && resultRows[Number(button.dataset.stereoResult)];
    if (row) showStereoResult(row.rig, row.version);
  };
  $("#stereoOpenResult").onclick = () => {
    const saved = state?.last_calibration?.saved;
    if (!saved) return;
    $('.tab[data-tab="stereo-results"]').click();
    showStereoResult(saved.rig, saved.version);
  };

  connectStereoWs();
  if ($("#tab-stereo").classList.contains("active")) $('.tab[data-tab="stereo"]').click();
  if ($("#tab-stereo-results").classList.contains("active")) {
    const [, rig, version] = location.hash.slice(1).split("/").map(decodeURIComponent);
    loadStereoResults();
    if (rig && version) showStereoResult(rig, version);
  }
})();
