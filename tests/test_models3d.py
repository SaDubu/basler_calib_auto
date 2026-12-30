"""3D 모델 탭 검증: 결과 폴더 찾기, 목록에 적힌 파일만 내주기, 웹 API, 화면 파일 연결."""
import json
import os
import re

import pytest
from fastapi.testclient import TestClient

from app.auth import Auth, UserStore
from app.model_repository import ModelRepository
from app.server import WEB_DIR, create_app
from app.service import CalibService


def _model(folder, created=0, **changes):
    """MAVS export 가 만든 것과 같은 모양의 폴더를 만든다.

    인자:
        folder: 만들 폴더.
        created: scene.json 의 수정 시각 (초, 목록 순서 확인용).
        changes: scene.json 에서 바꿀 값.

    반환:
        folder.
    """
    folder.mkdir(parents=True)
    (folder / "scene.glb").write_bytes(b"glTF-data")
    (folder / "box.step").write_bytes(b"ISO-10303-21;")
    (folder / "metrics.json").write_text("{}", encoding="utf-8")
    data = {"schema": 1, "source": "demo", "scene_type": "table", "created_at": "2026-12-27T00:00:00+00:00",
            "files": {"glb": "scene.glb"},
            "objects": [{"name": "box", "kind": "cuboid", "label": "육면체", "estimated_ratio": 1.0,
                         "dimensions": [{"label": "길이", "mm": 100.0}], "files": {"step": "box.step"}, "notes": {}}], **changes}
    (folder / "scene.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.utime(folder / "scene.json", (1_700_000_000 + created, 1_700_000_000 + created))
    return folder


@pytest.fixture
def root(tmp_path):
    """모델 폴더 여러 개가 든 최상위 폴더.

    인자:
        tmp_path: pytest 임시 폴더.

    반환:
        최상위 폴더 경로. 바깥에 있는 비밀 파일과 모델도 함께 만든다.
    """
    top = tmp_path / "outputs"
    _model(top / "old", created=1)
    _model(top / "실험 1" / "run", created=2)
    _model(top / "a" / "b" / "c" / "too_deep")
    _model(top / ".hidden")
    _model(top / "broken", schema=99)
    (top / "not_exported").mkdir()
    _model(tmp_path / "outside")
    return top


@pytest.fixture
def client(root, tmp_path):
    """모델 저장소를 끼운 웹 시험 클라이언트 (카메라는 시작하지 않는다).

    인자:
        root: 모델 최상위 폴더.
        tmp_path: pytest 임시 폴더.

    반환:
        TestClient.
    """
    service = CalibService(fake=True, data_root=tmp_path / "data", auto_connect=False)
    return TestClient(create_app(service=service, manage_service=False, model_repository=ModelRepository(root)))


def test_list_finds_exported_folders(root):
    """scene.json 이 있는 폴더만 최근 순서로 나오고, 읽을 수 없는 것은 이유를 함께 준다.

    인자:
        root: 모델 최상위 폴더.
    """
    rows = {r["id"]: r for r in ModelRepository(root).list()}
    assert set(rows) == {"old", "실험 1/run", "broken"}
    good = [r["id"] for r in ModelRepository(root).list() if "error" not in r]
    assert good == ["실험 1/run", "old"] and rows["old"]["n_objects"] == 1
    assert "다시 내보내" in rows["broken"]["error"]


def test_missing_root_is_empty(tmp_path):
    """MAVS 폴더가 없는 PC 에서도 오류 없이 빈 목록을 준다.

    인자:
        tmp_path: pytest 임시 폴더.
    """
    assert ModelRepository(tmp_path / "없음").list() == []


def test_only_listed_files_inside_root(root):
    """scene.json 에 적힌 모델 파일만 내주고, 최상위 폴더 밖은 거절한다.

    인자:
        root: 모델 최상위 폴더.
    """
    repo = ModelRepository(root)
    assert repo.file("실험 1/run", "box.step").download_name == "실험 1_run_box.step"
    for model_id, name in (("old", "metrics.json"), ("old", "../old/scene.glb"), ("../outside", "scene.glb"),
                           ("", "scene.glb"), ("not_exported", "scene.glb"), (str(root.parent / "outside"), "scene.glb")):
        with pytest.raises(FileNotFoundError):
            repo.file(model_id, name)
    # scene.json 이 다른 폴더나 다른 종류의 파일을 가리켜도 내주지 않는다
    _model(root / "evil", files={"glb": "../old/scene.glb", "x": "metrics.json"})
    for name in ("../old/scene.glb", "metrics.json"):
        with pytest.raises(FileNotFoundError):
            repo.file("evil", name)


def test_api_list_info_and_download(client, root):
    """웹 API: 목록, 한글·하위 폴더 모델 조회, 파일 받기, 없는 것은 404, 깨진 것은 400, 수정·삭제는 없음.

    인자:
        client: 웹 시험 클라이언트.
        root: 모델 최상위 폴더.
    """
    body = client.get("/api/models").json()
    assert body["root_exists"] and len(body["items"]) == 3
    info = client.get("/api/models/실험%201/run").json()
    assert info["id"] == "실험 1/run" and info["objects"][0]["label"] == "육면체"
    glb = client.get("/api/models/실험%201/run/files/scene.glb")
    assert glb.content == b"glTF-data" and glb.headers["content-type"] == "model/gltf-binary"
    assert client.get("/api/models/old/files/metrics.json").status_code == 404
    assert client.get("/api/models/..%2Foutside").status_code == 404
    assert client.get("/api/models/..%2Foutside/files/scene.glb").status_code == 404
    assert client.get("/api/models/nope").status_code == 404
    assert client.get("/api/models/broken").status_code == 400
    for method in ("put", "post", "delete"):
        assert getattr(client, method)("/api/models/old").status_code == 405


def test_api_needs_login_when_enabled(root, tmp_path):
    """로그인을 켜면 모델 API 도 로그인해야 볼 수 있다.

    인자:
        root: 모델 최상위 폴더.
        tmp_path: pytest 임시 폴더.
    """
    service = CalibService(fake=True, data_root=tmp_path / "data", auto_connect=False)
    auth = Auth(UserStore(tmp_path / "users.json"), tmp_path / "secret", enabled=True)
    app = create_app(service=service, manage_service=False, auth=auth, model_repository=ModelRepository(root))
    assert TestClient(app).get("/api/models").status_code == 401
    assert TestClient(app).get("/api/models/old/files/scene.glb").status_code == 401


def test_page_connects_vendored_files(client):
    """화면에 탭이 있고, importmap 과 화면 코드가 부르는 파일이 모두 저장소 안에 있다.

    인자:
        client: 웹 시험 클라이언트.
    """
    page = client.get("/").text
    assert 'data-tab="models"' in page and 'id="tab-models"' in page
    imports = json.loads(re.search(r'<script type="importmap">(.*?)</script>', page, re.S).group(1))["imports"]
    assert client.get(imports["three"]).status_code == 200
    viewer = (WEB_DIR / "model_viewer.js").read_text(encoding="utf-8")
    for name in re.findall(r'from "three/addons/(.+?)"', viewer):
        assert client.get(imports["three/addons/"] + name).status_code == 200
    addons = WEB_DIR / "vendor/three/addons"
    for script in addons.rglob("*.js"):
        for target in re.findall(r"from '(\.[^']+)'", script.read_text(encoding="utf-8")):
            assert (script.parent / target).resolve().is_file(), f"{script.name} → {target}"
    assert (WEB_DIR / "vendor/three/LICENSE").is_file()
