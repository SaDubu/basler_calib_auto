// 3D 모델 탭의 원본 사진: 지금 모델을 만든 좌우 사진을 3D 화면 아래에 보여 주고, 누르면 크게 본다.
// app.js 의 $, esc, api 를 쓴다.
import { modelUrl } from "/static/model_urls.js";

const SIDE_NAMES = { left: "왼쪽", right: "오른쪽" };
const THUMB_PX = 1200;   // 나란히 볼 때 받을 가로 크기
const LARGE_PX = 2400;   // 크게 볼 때 받을 가로 크기

export class OriginalsPanel {
  // 보이기·숨기기 버튼을 연결한다.
  constructor() {
    this.id = null;       // 지금 모델 ID
    this.images = [];     // [{side, name}]
    $("#m3dOriginalsToggle").addEventListener("click", () => this.show($("#m3dOriginals").hidden));
  }

  // 원본 사진 칸을 보이거나 숨긴다.
  //   인자: visible: 보일지 여부
  show(visible) {
    $("#m3dOriginals").hidden = !visible;
    $("#m3dOriginalsToggle").classList.toggle("active", visible);
  }

  // 모델을 만든 사진을 찾아 그린다. 사진이 없으면 이유를 보여 준다.
  //   인자: id: 모델 ID
  async load(id) {
    this.id = id;
    this.images = [];
    $("#m3dOriginalImages").innerHTML = "";
    $("#m3dOriginalNote").textContent = "원본 사진을 찾는 중입니다…";
    let info;
    try { info = await api(modelUrl(id) + "/originals"); } catch (e) { info = { images: [], reason: e.message }; }
    if (this.id !== id) return;   // 그사이 다른 모델을 열었다
    this.images = info.images;
    $("#m3dOriginalNote").textContent = info.reason || `원본 장면: ${info.scene.split("/").slice(1).join("/")} · 왜곡 보정 전 사진`
      + (info.recorded ? "" : " · 결과에 기록이 없어 장면 이름으로 찾았습니다");
    $("#m3dOriginalImages").innerHTML = this.images.map((image, i) => `<figure class="shot" tabindex="0" data-i="${i}">
      <img src="${this.url(image, THUMB_PX)}" alt="${SIDE_NAMES[image.side]} 원본 사진">
      <figcaption>${SIDE_NAMES[image.side]} · ${esc(image.name)}</figcaption></figure>`).join("");
    $("#m3dOriginalImages").querySelectorAll(".shot").forEach((el) => {
      el.addEventListener("click", () => this.enlarge(Number(el.dataset.i)));
      el.addEventListener("keydown", (ev) => { if (ev.key === "Enter") this.enlarge(Number(el.dataset.i)); });
    });
  }

  // 사진 주소를 만든다.
  //   인자: image: {side, name}, width: 가로 크기 (0 이면 원본 파일)
  //   반환: 주소
  url(image, width) { return `${modelUrl(this.id)}/originals/${image.side}${width ? `?w=${width}` : ""}`; }

  // 사진 한 장을 화면 가득 본다. ←/→ 로 좌우를 바꾸고 Esc 로 닫는다.
  //   인자: index: 사진 순서
  enlarge(index) {
    const box = document.createElement("div");
    box.className = "shot-viewer";
    // 지금 사진을 그린다
    const draw = () => {
      const image = this.images[index];
      box.innerHTML = `<div class="bar"><b>${SIDE_NAMES[image.side]}</b> ${esc(image.name)}
        <span class="note">←/→ 좌우 바꾸기, Esc 닫기</span>
        <a class="stereo-download" href="${this.url(image, 0)}">원본 파일 받기</a><button class="close">닫기</button></div>
        <img src="${this.url(image, LARGE_PX)}" alt="${SIDE_NAMES[image.side]} 원본 사진">`;
      box.querySelector(".close").addEventListener("click", close);
    };
    // 키를 처리한다
    //   인자: ev: 키 이벤트
    const onKey = (ev) => {
      if (ev.key === "Escape") close();
      else if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") { index = (index + 1) % this.images.length; draw(); }
    };
    // 창을 닫고 키 처리를 뗀다
    const close = () => { document.removeEventListener("keydown", onKey); box.remove(); };
    box.addEventListener("click", (ev) => { if (ev.target === box) close(); });
    document.addEventListener("keydown", onKey);
    draw();
    document.body.append(box);
  }
}
