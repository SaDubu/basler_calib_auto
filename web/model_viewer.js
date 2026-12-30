// GLB 모델 하나를 그리는 3D 화면. 목록·치수 같은 화면 요소는 모르고, 물체를 누르면 이름만 알려 준다 (models3d.js 가 사용).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const GRID_MM = 50;                                   // 바닥 격자 한 칸
const EDGE_DEGREES = 30;                              // 고른 물체에서 이보다 크게 꺾인 모서리를 선으로 그린다
const EDGE_MAX_TRIANGLES = 200000;                    // 이보다 큰 메시는 모서리 계산이 느려 색만 밝힌다
const CLICK_PX = 5;                                   // 이보다 적게 움직이면 끌기가 아니라 누르기
export const MEASURED_RGB = [47, 183, 183];           // 측정한 표면 (측정·추정 구분)
export const ESTIMATED_RGB = [240, 160, 48];          // 추정한 표면

// 0~255 sRGB 색을 three.js 색으로 바꾼다.
//   인자: rgb: [r, g, b] (0~255)
//   반환: THREE.Color
const toColor = (rgb) => new THREE.Color().setRGB(...rgb.map((v) => v / 255), THREE.SRGBColorSpace);

// 물체 하나의 겉모습. 원래 재질을 보관하고 보기 방식에 따라 바꿔 끼운다.
class ModelObject {
  // 물체와 원래 재질·정점 색을 기억한다.
  //   인자: mesh: THREE.Mesh (GLTFLoader 가 만든 것, userData 에 color, estimated_ratio)
  constructor(mesh) {
    this.mesh = mesh;
    this.original = mesh.material;
    this.vertexColor = mesh.geometry.getAttribute("color") || null;
    this.plain = new THREE.MeshStandardMaterial({ roughness: 0.8, side: THREE.DoubleSide, flatShading: true });
  }

  // 원본 영상의 색(텍스처 또는 정점 색)을 갖고 있는지 확인한다.
  //   반환: 있으면 true
  get hasOriginal() { return !!(this.original.map || this.vertexColor); }

  // 보기 방식을 바꾼다.
  //   인자: look: "original" | "object" | "estimated"
  setLook(look) {
    const { geometry, userData } = this.mesh;
    const flags = geometry.getAttribute("_estimated");
    const mixed = look === "estimated" && flags;
    if (mixed) geometry.setAttribute("color", this.estimatedColors(flags));
    else if (this.vertexColor) geometry.setAttribute("color", this.vertexColor);
    this.mesh.material = look === "original" ? this.original : this.plain;
    this.plain.vertexColors = !!mixed;
    if (mixed) this.plain.color.set(0xffffff);
    else if (look === "estimated") this.plain.color.copy(toColor(userData.estimated_ratio > 0 ? ESTIMATED_RGB : MEASURED_RGB));
    else this.plain.color.copy(toColor(userData.color || [170, 175, 180]));
    this.plain.needsUpdate = true;
  }

  // 정점마다 측정·추정 색을 정한다 (한 번만 계산).
  //   인자: flags: _estimated 속성 (1 = 추정)
  //   반환: 색 BufferAttribute
  estimatedColors(flags) {
    if (!this.flagColor) {
      const measured = toColor(MEASURED_RGB).toArray(), estimated = toColor(ESTIMATED_RGB).toArray();
      const data = new Float32Array(flags.count * 3);
      for (let i = 0; i < flags.count; i++) data.set(flags.getX(i) > 0.5 ? estimated : measured, i * 3);
      this.flagColor = new THREE.BufferAttribute(data, 3);
    }
    return this.flagColor;
  }

  // 고른 물체를 밝게 하고 모서리 선을 그린다.
  //   인자: on: 강조할지 여부
  highlight(on) {
    for (const material of [this.original, this.plain]) material.emissive.set(on ? 0x2a4a70 : 0x000000);
    if (on && !this.edges && this.mesh.geometry.index.count / 3 <= EDGE_MAX_TRIANGLES) {
      this.edges = new THREE.LineSegments(new THREE.EdgesGeometry(this.mesh.geometry, EDGE_DEGREES),
        new THREE.LineBasicMaterial({ color: 0xffffff }));
      this.mesh.add(this.edges);
    }
    if (this.edges) this.edges.visible = on;
  }

  // 그래픽 메모리를 돌려준다.
  dispose() {
    this.mesh.geometry.dispose();
    this.original.map?.dispose();
    this.original.dispose();
    this.plain.dispose();
    this.edges?.geometry.dispose();
    this.edges?.material.dispose();
  }
}

export class ModelViewer {
  // 화면과 조작을 준비한다. 브라우저가 WebGL 을 지원하지 않으면 예외가 난다.
  //   인자: container: 캔버스를 넣을 요소, onPick: 물체를 누르면 (이름 또는 null) 으로 부를 함수
  constructor(container, onPick) {
    this.container = container;
    this.onPick = onPick;
    this.objects = new Map();   // 이름 → ModelObject
    this.look = "original";
    this.sequence = 0;          // 마지막 load 번호 (늦게 끝난 옛 요청을 버린다)
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(window.devicePixelRatio);
    container.append(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x1a1d21);
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.001, 100);
    const lamp = new THREE.DirectionalLight(0xffffff, 1.8);
    lamp.position.set(0.4, 0.8, 1);
    this.camera.add(lamp);      // 어느 쪽에서 봐도 앞면이 밝게 카메라에 붙인다
    this.scene.add(this.camera, new THREE.HemisphereLight(0xffffff, 0x50555c, 1.6));
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.addEventListener("change", () => this.render());
    this.listenClicks();
    new ResizeObserver(() => this.resize()).observe(container);
    this.resize();
  }

  // 끌지 않고 누른 경우에만 물체 고르기를 알린다.
  listenClicks() {
    const canvas = this.renderer.domElement;
    let start = null;
    canvas.addEventListener("pointerdown", (ev) => { start = ev.button === 0 ? [ev.clientX, ev.clientY] : null; });
    canvas.addEventListener("pointerup", (ev) => {
      if (start && Math.hypot(ev.clientX - start[0], ev.clientY - start[1]) < CLICK_PX) this.onPick(this.nameAt(ev));
      start = null;
    });
  }

  // 마우스 아래에 있는 물체를 찾는다.
  //   인자: ev: 마우스 이벤트
  //   반환: 물체 이름, 없으면 null
  nameAt(ev) {
    const box = this.renderer.domElement.getBoundingClientRect();
    const point = new THREE.Vector2(((ev.clientX - box.left) / box.width) * 2 - 1, 1 - ((ev.clientY - box.top) / box.height) * 2);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(point, this.camera);
    const hit = ray.intersectObjects([...this.objects.values()].map((o) => o.mesh), false)[0];
    return hit ? hit.object.userData.objectName : null;
  }

  // GLB 를 읽어 지금 모델과 바꾼다.
  //   인자: url: GLB 주소
  //   반환: 화면을 바꿨으면 true, 그사이 다른 모델을 열었으면 false (비동기)
  async load(url) {
    const sequence = ++this.sequence;
    const gltf = await new GLTFLoader().loadAsync(url);
    const loaded = [];
    gltf.scene.traverse((node) => { if (node.isMesh) loaded.push(node); });
    if (sequence !== this.sequence) {
      loaded.forEach((mesh) => new ModelObject(mesh).dispose());
      return false;
    }
    this.clear();
    this.root = gltf.scene;
    for (const mesh of loaded) {
      // GLTFLoader 는 노드 이름을 다듬을 수 있어 파일에 적힌 이름을 따로 기억한다
      const node = gltf.parser.associations.get(mesh)?.nodes;
      mesh.userData.objectName = gltf.parser.json.nodes[node]?.name ?? mesh.name;
      this.objects.set(mesh.userData.objectName, new ModelObject(mesh));
    }
    this.scene.add(this.root);
    this.addGrid();
    this.setLook(this.look);
    this.fit();
    return true;
  }

  // 지금 모델과 격자를 지운다.
  clear() {
    for (const object of this.objects.values()) object.dispose();
    this.objects.clear();
    if (this.root) this.scene.remove(this.root);
    if (this.grid) { this.scene.remove(this.grid); this.grid.dispose(); }
    this.root = this.grid = null;
    this.render();
  }

  // 작업대 면(Y = 0)에 모델보다 조금 큰 격자를 깐다.
  addGrid() {
    const box = new THREE.Box3().setFromObject(this.root);
    const size = box.getSize(new THREE.Vector3()), center = box.getCenter(new THREE.Vector3());
    const cell = GRID_MM / 1000;
    const count = 2 * Math.ceil((Math.max(size.x, size.z) / 2 + cell) / cell);
    this.grid = new THREE.GridHelper(count * cell, count, 0x4a5058, 0x33373d);
    this.grid.position.set(Math.round(center.x / cell) * cell, 0, Math.round(center.z / cell) * cell);
    this.scene.add(this.grid);
  }

  // 원본 영상의 색을 가진 물체가 하나라도 있는지 확인한다.
  //   반환: 있으면 true
  get hasOriginal() { return [...this.objects.values()].some((o) => o.hasOriginal); }

  // 모든 물체의 보기 방식을 바꾼다.
  //   인자: look: "original" | "object" | "estimated"
  setLook(look) {
    this.look = look;
    for (const object of this.objects.values()) object.setLook(look);
    this.render();
  }

  // 물체 하나를 강조한다.
  //   인자: name: 물체 이름 (null 이면 모두 해제)
  select(name) {
    for (const [key, object] of this.objects) object.highlight(key === name);
    this.render();
  }

  // 모델 전체가 보이도록 비스듬히 위에서 보는 위치로 옮긴다.
  fit() {
    if (!this.root) return;
    const sphere = new THREE.Box3().setFromObject(this.root).getBoundingSphere(new THREE.Sphere());
    const half = THREE.MathUtils.degToRad(this.camera.fov / 2);
    const distance = sphere.radius / Math.sin(Math.min(half, Math.atan(Math.tan(half) * this.camera.aspect)));
    this.camera.near = distance / 100;
    this.camera.far = distance * 20;
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(sphere.center);
    this.camera.position.copy(sphere.center).addScaledVector(new THREE.Vector3(0.25, 0.75, 0.75).normalize(), distance);
    this.controls.update();
    this.render();
  }

  // 요소 크기에 캔버스를 맞춘다 (숨겨진 탭이면 건너뛴다).
  resize() {
    const { clientWidth: width, clientHeight: height } = this.container;
    if (!width || !height) return;
    this.renderer.setSize(width, height);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.render();
  }

  // 한 장 그린다. 계속 돌리지 않고 바뀔 때만 불러 CPU·GPU 를 아낀다.
  render() { this.renderer.render(this.scene, this.camera); }
}
