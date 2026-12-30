"""3D 모델의 원본 사진 검증: 장면 기록, 이름으로 찾기, 장면 폴더 밖 거절, 웹 API."""
import json

import cv2
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from app.model_originals import ModelOriginals
from app.model_repository import ModelRepository
from app.modeling_service import ORIGIN_FILE, ModelingService, SceneCatalog, SceneFolder
from app.server import create_app
from app.service import CalibService


def _scene(folder, value, capture=None, names=("left_on.png", "right_on.png")):
    """좌우 사진과 capture.yaml 이 있는 장면을 만든다.

    인자:
        folder: 만들 폴더.
        value: 왼쪽 사진의 밝기 (오른쪽은 +10).
        capture: capture.yaml 내용.
        names: 좌우 파일 이름.
    """
    folder.mkdir(parents=True)
    for i, name in enumerate(names):
        png = cv2.imencode(".png", np.full((480, 640, 3), value + i * 10, np.uint8))[1]
        (folder / name).write_bytes(png.tobytes())    # cv2.imwrite 는 Windows 에서 한글 경로에 쓰지 못한다
    (folder / "capture.yaml").write_text(yaml.safe_dump(capture or {}), encoding="utf-8")


def _model(folder, source, scene=None):
    """원본을 찾는 데 필요한 것만 든 결과 폴더를 만든다.

    인자:
        folder: 만들 폴더.
        source: scene.json 의 source.
        scene: origin.json 에 적을 장면 ID (None 이면 기록 없음).
    """
    folder.mkdir(parents=True)
    (folder / "scene.json").write_text(json.dumps({"schema": 1, "source": source, "files": {}, "objects": []}), encoding="utf-8")
    if scene:
        (folder / ORIGIN_FILE).write_text(json.dumps({"scene": scene}, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def originals(tmp_path):
    """촬영한 원본 2개와 MAVS 폴더 장면 3개, 결과 여러 개.

    인자:
        tmp_path: pytest 임시 폴더.

    반환:
        ModelOriginals.
    """
    _scene(tmp_path / "sessions/부품 1", 50, {"pairs": [{"files": {"left": "left_on.png", "right": "right_on.png"}}]})
    _scene(tmp_path / "sessions/same", 90)
    _scene(tmp_path / "mavs/same", 130)
    _scene(tmp_path / "mavs/묶음/named", 170, {"files": {"left_on": "a.png", "right_on": "b.png"}}, ("a.png", "b.png"))
    _scene(tmp_path / "mavs/evil", 10, {"files": {"left_on": "../../secret.png"}})
    cv2.imwrite(str(tmp_path / "secret.png"), np.zeros((8, 8), np.uint8))
    out = tmp_path / "outputs"
    _model(out / "web/part", "부품 1", "capture/부품 1")
    _model(out / "web/same", "same", "mavs/same")
    _model(out / "cli_named", "named")
    _model(out / "cli_same", "same")
    _model(out / "evil", "evil")
    _model(out / "web/gone", "gone", "capture/gone")
    scenes = SceneCatalog([SceneFolder("capture", "촬영", tmp_path / "sessions"), SceneFolder("mavs", "MAVS", tmp_path / "mavs")])
    return ModelOriginals(ModelRepository(out), scenes)


def test_recorded_scene_wins_and_name_is_fallback(originals, tmp_path):
    """기록된 장면을 먼저 쓰고, 기록이 없으면 이름이 같은 장면이 하나일 때만 찾는다.

    인자:
        originals: 시험할 객체.
        tmp_path: pytest 임시 폴더.
    """
    assert originals.path("web/part", "left") == (tmp_path / "sessions/부품 1/left_on.png").resolve()
    assert originals.path("web/same", "right") == (tmp_path / "mavs/same/right_on.png").resolve()
    named = originals.info("cli_named")
    assert not named["recorded"] and [i["name"] for i in named["images"]] == ["a.png", "b.png"]
    ambiguous = originals.info("cli_same")
    assert ambiguous["scene"] is None and ambiguous["images"] == [] and ambiguous["reason"]


def test_missing_and_outside_files_are_refused(originals):
    """지워진 장면은 이유를 알려 주고, 장면 폴더 밖을 가리키는 파일은 내주지 않는다.

    인자:
        originals: 시험할 객체.
    """
    assert "지워졌거나" in originals.info("web/gone")["reason"]
    assert originals.info("evil")["images"] == []
    for model_id, side in (("evil", "left"), ("web/gone", "left"), ("web/part", "capture.yaml"), ("nope", "left")):
        with pytest.raises(FileNotFoundError):
            originals.path(model_id, side)


def test_api_sends_small_jpeg_and_original_file(originals, tmp_path):
    """웹 API: 축소 JPEG 와 원본 파일을 주고, 없는 것은 404. MAVS 가 꺼져 있어도 볼 수 있다.

    인자:
        originals: 시험할 객체.
        tmp_path: pytest 임시 폴더.
    """
    app = create_app(service=CalibService(fake=True, data_root=tmp_path / "data", auto_connect=False), manage_service=False,
                     model_repository=originals.models,
                     modeling_service=ModelingService(None, originals.scenes, originals.models.root))
    client = TestClient(app)
    assert client.get("/api/models/web/part/originals").json()["scene"] == "capture/부품 1"
    small = client.get("/api/models/web/part/originals/right?w=100")
    image = cv2.imdecode(np.frombuffer(small.content, np.uint8), cv2.IMREAD_COLOR)
    assert small.headers["content-type"] == "image/jpeg" and image.shape[1] == 100 and abs(int(image.mean()) - 60) <= 2
    full = client.get("/api/models/web/part/originals/left")
    assert full.content == (tmp_path / "sessions/부품 1/left_on.png").read_bytes()
    for url in ("web/part/originals/top", "web/gone/originals/left", "nope/originals", "evil/originals/left?w=64"):
        assert client.get("/api/models/" + url).status_code == 404
