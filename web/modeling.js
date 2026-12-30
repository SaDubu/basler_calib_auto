// 3D 모델 탭의 '모델링 실행' 카드: MAVS 상태 표시, 장면·설정 고르기, 실행, 진행 단계.
// app.js 의 $, esc, fmt, api, toast 를 쓴다. 결과 목록과 3D 보기는 models3d.js 가 맡는다.

const STATE_TEXT = { off: "꺼짐", starting: "켜는 중", warming: "예열 중", ready: "준비됨", busy: "모델링 중", error: "오류" };
const JOB_TEXT = { queued: "대기", running: "진행 중", done: "완료", failed: "실패" };
const FAST_MS = 700;    // 작업이나 예열이 진행 중일 때 상태 확인 간격
const SLOW_MS = 5000;   // 할 일이 없을 때 간격

export class ModelingPanel {
  // 버튼에 동작을 연결한다.
  //   인자: onDone: 이 화면에서 요청한 모델링이 끝났을 때 모델 ID 를 받을 함수
  constructor(onDone) {
    this.onDone = onDone;
    this.mine = new Set();   // 이 화면에서 요청한 작업 번호
    this.timer = null;       // 다음 상태 확인 예약
    $("#mavsRun").addEventListener("click", () => this.run());
    $("#mavsScan").addEventListener("click", () => this.loadScenes());
  }

  // 탭이 열렸을 때 장면을 읽고 상태 확인을 시작한다.
  async show() {
    await this.loadScenes();
    await this.poll();
  }

  // 원본 장면 목록을 묶음별로 채운다. 고르던 장면은 그대로 둔다.
  async loadScenes() {
    let items;
    try { items = (await api("/api/modeling/scenes")).items; } catch (e) { toast(e.message); return; }
    const select = $("#mavsScene"), before = select.value;
    const groups = Map.groupBy(items, (item) => item.group);
    select.innerHTML = [...groups].map(([group, rows]) => `<optgroup label="${esc(group)}">${rows.map((r) =>
      `<option value="${esc(r.id)}">${esc(r.name)}</option>`).join("")}</optgroup>`).join("")
      || '<option value="">원본 장면이 없습니다</option>';
    if (items.some((item) => item.id === before)) select.value = before;
  }

  // 상태를 읽어 그리고 다음 확인을 예약한다. 탭을 떠나면 멈춘다 (요청한 작업이 남아 있으면 계속).
  async poll() {
    clearTimeout(this.timer);
    let busy = false;
    try {
      const status = await api("/api/modeling");
      this.draw(status);
      busy = ["starting", "warming", "busy"].includes(status.state) || this.mine.size > 0;
      await this.finish(status.jobs);
    } catch (e) { $("#mavsMessage").textContent = e.message; }
    if ($("#tab-models").classList.contains("active") || this.mine.size)
      this.timer = setTimeout(() => this.poll(), busy ? FAST_MS : SLOW_MS);
  }

  // 이 화면에서 요청한 작업이 끝났으면 결과를 열거나 이유를 알린다.
  //   인자: jobs: 최근 작업 목록
  async finish(jobs) {
    for (const job of jobs.filter((j) => this.mine.has(j.id) && ["done", "failed"].includes(j.state))) {
      this.mine.delete(job.id);
      if (job.state === "done") await this.onDone(job.model_id);
      else toast(job.error);
    }
  }

  // 상태 표시, 설정 목록, 최근 작업을 그린다.
  //   인자: status: /api/modeling 응답
  draw(status) {
    const chip = $("#mavsState");
    chip.textContent = STATE_TEXT[status.state] || status.state;
    chip.className = "chip" + (status.state === "ready" ? " ok" : status.state === "error" ? " err" : "");
    const off = status.state === "off";
    $("#mavsRun").disabled = off;
    $("#mavsMessage").textContent = status.message || (off ? "config/app.yaml 의 modeling.enabled 를 확인하세요."
      : status.state === "warming" ? "예열 중에 실행하면 끝난 뒤 바로 시작합니다."
      : status.warmup_ms ? `${(status.backend || "").toUpperCase()} · 예열 ${fmt(status.warmup_ms / 1000, 1)}초` : "");
    const select = $("#mavsPreset");
    if (select.options.length !== status.presets.length && status.presets.length) {
      select.innerHTML = status.presets.map((p) =>
        `<option value="${esc(p.name)}" title="${esc(p.note)}">${esc(p.label)}</option>`).join("");
    }
    $("#mavsJobs").innerHTML = status.jobs.slice(0, 3).map((job) => this.jobHtml(job, status.stages)).join("");
  }

  // 작업 한 줄의 HTML 을 만든다.
  //   인자: job: 작업, stages: 단계 이름 → 화면 글자
  //   반환: <li> HTML
  jobHtml(job, stages) {
    const name = esc(job.scene.split("/").slice(1).join("/"));
    const names = Object.keys(stages);
    const step = job.stage ? ` · ${esc(stages[job.stage] || job.stage)} (${names.indexOf(job.stage) + 1}/${names.length})` : "";
    const detail = job.state === "done" ? ` · 물체 ${job.result.n_objects}개 · ${fmt(job.result.total_ms / 1000, 1)}초` : step;
    const error = job.error ? `<br><span class="err">${esc(job.error)}</span>` : "";
    return `<li><b>${name}</b><br><span class="note">${JOB_TEXT[job.state]}${detail}</span>${error}</li>`;
  }

  // 고른 장면의 모델링을 요청한다.
  async run() {
    const scene = $("#mavsScene").value;
    if (!scene) { toast("먼저 스테레오 탭에서 원본 쌍을 저장하세요."); return; }
    $("#mavsRun").disabled = true;
    try {
      const job = await api("/api/modeling/jobs", { method: "POST", body: { scene, preset: $("#mavsPreset").value || "auto" } });
      this.mine.add(job.id);
    } catch (e) { toast(e.message); }
    await this.poll();
  }
}
