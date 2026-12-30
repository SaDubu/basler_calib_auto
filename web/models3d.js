// 3D 모델 탭: MAVS 결과 목록, 3D 보기, 물체별 추정 치수, 파일 받기.
// 모델링 실행은 modeling.js, 원본 사진은 originals.js 가 맡는다.
// app.js 의 $, esc, fmt, api, toast 를 쓴다. 3D 라이브러리는 모델을 처음 열 때만 불러온다.
import { modelUrl, fileUrl } from "/static/model_urls.js";
import { ModelingPanel } from "/static/modeling.js";
import { OriginalsPanel } from "/static/originals.js";

const SCENE_NAMES = { table: "작업대", bin: "상자", surface: "복원 표면" };
const FILE_NAMES = { glb: "GLB (웹·일반 3D)", stl: "STL (메시, mm)", step: "STEP (CAD, mm)" };

class ModelsTab {
  // 버튼과 탭에 동작을 연결한다.
  constructor() {
    this.viewer = null;     // ModelViewer (처음 열 때 만든다)
    this.model = null;      // 지금 모델 (/api/models/{id} 응답)
    this.selected = null;   // 고른 물체 이름
    this.modeling = new ModelingPanel((id) => this.openNew(id));
    this.originals = new OriginalsPanel();
    $("#m3dRefresh").addEventListener("click", () => this.loadList());
    $("#m3dFit").addEventListener("click", () => this.viewer?.fit());
    document.querySelectorAll("#tab-models [data-look]").forEach((button) =>
      button.addEventListener("click", () => this.setLook(button.dataset.look)));
    $('.tab[data-tab="models"]').addEventListener("click", () => this.show());
    if ($("#tab-models").classList.contains("active")) this.show();   // 주소가 #models 로 열렸을 때
  }

  // 탭이 열렸을 때 목록을 읽고 주소(#models/<id>)나 최근 모델을 연다.
  async show() {
    this.modeling.show();
    const id = location.hash.slice(1).split("/").slice(1).map(decodeURIComponent).join("/");
    const items = await this.loadList();
    if (id && this.model?.id !== id) await this.open(id);
    else if (!id && !this.model && items.length) await this.open(items[0].id);
  }

  // 방금 만든 모델을 목록에 더하고 연다.
  //   인자: id: 모델 ID
  async openNew(id) {
    await this.loadList();
    await this.open(id);
  }

  // 모델 목록을 다시 읽어 그린다.
  //   반환: 열 수 있는 모델 목록 (비동기)
  async loadList() {
    let data;
    try { data = await api("/api/models"); } catch (e) { toast(e.message); return []; }
    $("#m3dCount").textContent = data.items.length || "";
    $("#m3dRoot").textContent = `찾는 폴더: ${data.root}`;
    $("#m3dItems").innerHTML = data.items.map((item) => this.rowHtml(item)).join("");
    $("#m3dItems").querySelectorAll("li[data-id]").forEach((li) =>
      li.addEventListener("click", () => this.open(li.dataset.id)));
    if (!data.items.length) {
      $("#m3dEmpty").textContent = data.root_exists
        ? "만든 모델이 없습니다. 왼쪽 위에서 원본 장면을 고르고 모델링을 실행하세요."
        : "모델 폴더가 없습니다. config/app.yaml 의 models.root 를 확인하세요.";
    }
    this.markCurrent();
    return data.items.filter((item) => !item.error);
  }

  // 목록 한 줄의 HTML 을 만든다.
  //   인자: item: 목록 항목
  //   반환: <li> HTML
  rowHtml(item) {
    if (item.error) return `<li><b>${esc(item.id)}</b><br><span class="err">${esc(item.error)}</span></li>`;
    const time = item.created_at ? new Date(item.created_at).toLocaleString("ko-KR", { dateStyle: "short", timeStyle: "short" }) : "";
    const kind = SCENE_NAMES[item.scene_type] || item.scene_type;
    return `<li data-id="${esc(item.id)}"><b>${esc(item.id)}</b><br><span class="note">${esc(kind)} · 물체 ${item.n_objects}개 · ${esc(time)}</span></li>`;
  }

  // 목록에서 지금 모델을 표시한다.
  markCurrent() {
    $("#m3dItems").querySelectorAll("li[data-id]").forEach((li) =>
      li.classList.toggle("sel", li.dataset.id === this.model?.id));
  }

  // 모델 하나를 연다.
  //   인자: id: 모델 ID
  async open(id) {
    try {
      const model = await api(modelUrl(id));
      this.model = model;
      this.selected = null;
      history.replaceState(null, "", "#models/" + id.split("/").map(encodeURIComponent).join("/"));
      this.markCurrent();
      this.drawInfo();
      this.originals.load(id);
      await this.drawModel(model);
    } catch (e) { this.showMessage(e.message); }
  }

  // 3D 화면에 GLB 를 띄운다. GLB 가 없는 모델이면 이유를 보여 준다.
  //   인자: model: 모델 정보
  async drawModel(model) {
    if (!model.files.glb) {
      this.viewer?.clear();
      this.showMessage("이 결과에는 GLB 가 없습니다. MAVS 에서 --format glb 를 넣어 다시 내보내세요.");
      return;
    }
    this.showMessage("3D 모델을 불러오는 중입니다…");
    if (!this.viewer) {
      const { ModelViewer } = await import("/static/model_viewer.js");
      this.viewer ??= new ModelViewer($("#m3dWrap"), (name) => this.select(name));
    }
    if (!await this.viewer.load(fileUrl(model.id, model.files.glb))) return;
    this.showMessage("");
    const original = $('#tab-models [data-look="original"]');
    original.disabled = !this.viewer.hasOriginal;
    this.setLook(original.disabled && this.viewer.look === "original" ? "object" : this.viewer.look);
  }

  // 3D 화면 가운데에 안내를 띄운다.
  //   인자: text: 문구 (빈 글자면 숨긴다)
  showMessage(text) {
    $("#m3dEmpty").textContent = text;
    $("#m3dEmpty").hidden = !text;
  }

  // 보기 방식을 바꾸고 버튼과 설명을 맞춘다.
  //   인자: look: "original" | "object" | "estimated"
  setLook(look) {
    if (!this.viewer) return;
    this.viewer.setLook(look);
    document.querySelectorAll("#tab-models [data-look]").forEach((b) => b.classList.toggle("active", b.dataset.look === look));
    $("#m3dHint").textContent = look === "estimated" ? "청록 = 측정한 표면, 주황 = 추정한 표면" : "";
  }

  // 파일 버튼, 좌표 설명, 물체 목록을 그린다.
  drawInfo() {
    const { files, objects, source, scene_type: type } = this.model;
    $("#m3dFiles").innerHTML = Object.entries(files).map(([format, name]) => this.linkHtml(format, name)).join("")
      || '<span class="note">받을 파일이 없습니다.</span>';
    $("#m3dMeta").textContent = `입력: ${source || "-"} · ${SCENE_NAMES[type] || type}. STL 과 STEP 은 mm 단위이고 작업대가 Z = 0 입니다.`;
    $("#m3dObjectCount").textContent = objects.length;
    $("#m3dObjects").innerHTML = objects.map((o) =>
      `<li data-name="${esc(o.name)}">${esc(o.label)} <small>${esc(o.name)}</small></li>`).join("");
    $("#m3dObjects").querySelectorAll("li").forEach((li) => li.addEventListener("click", () => this.select(li.dataset.name)));
    this.drawDetail();
  }

  // 파일 받기 버튼의 HTML 을 만든다.
  //   인자: format: 형식 이름, name: 파일 이름
  //   반환: <a> HTML
  linkHtml(format, name) {
    return `<a class="stereo-download" href="${esc(fileUrl(this.model.id, name))}">${esc(FILE_NAMES[format] || format.toUpperCase())}</a>`;
  }

  // 물체를 고르거나 해제한다.
  //   인자: name: 물체 이름 (null 이면 해제)
  select(name) {
    this.selected = name;
    this.viewer?.select(name);
    this.drawDetail();
  }

  // 고른 물체의 추정 치수와 STEP 받기를 그린다.
  drawDetail() {
    $("#m3dObjects").querySelectorAll("li").forEach((li) => {
      li.classList.toggle("sel", li.dataset.name === this.selected);
      if (li.dataset.name === this.selected) li.scrollIntoView({ block: "nearest" });
    });
    const item = this.model?.objects.find((o) => o.name === this.selected);
    if (!item) { $("#m3dDetail").innerHTML = '<p class="note">물체를 누르면 추정 치수가 나옵니다.</p>'; return; }
    const sizes = item.dimensions.map((d) => `<dt>${esc(d.label)}</dt><dd>${fmt(d.mm, 2)} mm</dd>`).join("");
    const notes = Object.values(item.notes).map((text) => `<p class="note">${esc(text)}</p>`).join("");
    $("#m3dDetail").innerHTML = `<dl class="stereo-info">${sizes}
      <dt>추정 비율</dt><dd>${fmt(item.estimated_ratio * 100, 0)}%</dd></dl>
      <div class="actions">${Object.entries(item.files).map(([format, name]) => this.linkHtml(format, name)).join("")}</div>${notes}`;
  }
}

new ModelsTab();
