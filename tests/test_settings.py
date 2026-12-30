"""설정 탭 API 테스트: 촬영 설정과 체커보드를 바꾸고 저장하기 (가상 카메라, 실제 카메라 불필요)."""
import shutil
import time

import pytest
import yaml
from fastapi.testclient import TestClient

from app.errors import ServiceError
from app.server import create_app
from app.service import CalibService
from app.settings_service import check_same_board
from core import CONFIG_DIR, BoardSpec, ProfileError, load_board, load_profile, save_acquisition
from core.camera import Camera
from core.config_edit import update_yaml_values

NAME = "aca2500-14gm"


@pytest.fixture()
def cfg_dir(tmp_path):
    """해상도를 절반으로 줄인 프로파일과 가상 카메라 한 대가 든 설정 폴더 복사본.

    인자:
        tmp_path: 복사본을 둘 임시 폴더 (pytest).

    반환:
        설정 폴더 경로.
    """
    d = tmp_path / "config"
    shutil.copytree(CONFIG_DIR, d)
    update_yaml_values(d / "cameras" / f"{NAME}.yaml", {"width": 1296, "height": 972, "pixel_size_um": 4.4}, "sensor")
    app_yaml = d / "app.yaml"
    app_yaml.write_text(app_yaml.read_text(encoding="utf-8").replace(
        "placeholder_cameras: []", "placeholder_cameras:\n"
        f'  - {{name: "임시", model: acA2500-14gm, serial: "TEMP-0001", profile: {NAME}}}'), encoding="utf-8")
    return d


@pytest.fixture()
def client(tmp_path, cfg_dir):
    """가상 카메라가 연결된 서버.

    인자:
        tmp_path: 데이터를 저장할 임시 폴더 (pytest).
        cfg_dir: 설정 폴더 복사본.

    반환:
        서비스 객체를 svc 속성에 담은 TestClient 를 내놓고, 테스트가 끝나면 서버를 닫는다 (yield).
    """
    svc = CalibService(fake=True, data_root=tmp_path / "data", config_dir=cfg_dir, stream_width=640)
    with TestClient(create_app(svc)) as c:
        c.svc = svc
        yield c


def profile_text(cfg_dir):
    """시험용 프로파일 파일의 내용.

    인자:
        cfg_dir: 설정 폴더.

    반환:
        YAML 글자.
    """
    return (cfg_dir / "cameras" / f"{NAME}.yaml").read_bytes().decode("utf-8")


def test_try_applies_without_saving(client, cfg_dir):
    """시험 적용은 카메라에만 들어가고 파일은 그대로다. 다시 연결하면 저장된 값으로 돌아간다.

    인자:
        client: 가상 카메라가 연결된 웹 시험 클라이언트.
        cfg_dir: 설정 폴더.
    """
    before = profile_text(cfg_dir)
    r = client.post("/api/settings/acquisition/try", json={"exposure_us": 8000, "gain_db": 3})
    assert r.status_code == 200 and r.json()["values"] == {"exposure_us": 8000, "gain_db": 3}
    assert client.svc.cam.profile.acquisition.exposure_us == 8000
    assert profile_text(cfg_dir) == before
    assert client.post("/api/camera/reconnect").status_code == 200
    assert client.get("/api/settings").json()["camera"]["values"]["exposure_us"] == 5000


def test_save_changes_only_values(client, cfg_dir):
    """저장하면 그 줄의 값만 바뀌고 주석과 다른 줄은 그대로다. 다시 연결해도 값이 남는다.

    인자:
        client: 가상 카메라가 연결된 웹 시험 클라이언트.
        cfg_dir: 설정 폴더.
    """
    before = profile_text(cfg_dir).splitlines()
    r = client.post(f"/api/settings/acquisition/{NAME}", json={"exposure_us": 12000, "gain_db": 1.5})
    assert r.status_code == 200, r.text
    after = profile_text(cfg_dir).splitlines()
    changed = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
    assert len(changed) == 2 and all(a.split("#")[1:] == b.split("#")[1:] for a, b in changed)
    client.post("/api/camera/reconnect")
    assert client.svc.cam.profile.acquisition.exposure_us == 12000
    assert load_profile(NAME, cfg_dir).acquisition.gain_db == 1.5


def test_save_other_profile_leaves_camera_alone(client, cfg_dir):
    """쓰고 있지 않은 프로파일을 저장하면 지금 카메라는 그대로다.

    인자:
        client: 가상 카메라가 연결된 웹 시험 클라이언트.
        cfg_dir: 설정 폴더.
    """
    r = client.post("/api/settings/acquisition/a2a2048-37gmbas", json={"exposure_us": 900})
    assert r.status_code == 200 and r.json()["camera"]["values"]["exposure_us"] == 5000
    assert load_profile("a2a2048-37gmbas", cfg_dir).acquisition.exposure_us == 900


def test_rejects_bad_acquisition(client, cfg_dir):
    """범위 밖의 값, 없는 프로파일, 카메라 범위 밖의 값, 빈 요청은 거절하고 아무것도 바꾸지 않는다.

    인자:
        client: 가상 카메라가 연결된 웹 시험 클라이언트.
        cfg_dir: 설정 폴더.
    """
    before = profile_text(cfg_dir)
    url = f"/api/settings/acquisition/{NAME}"
    for body in ({"exposure_us": 1}, {"gain_db": 99}, {"frame_rate": 5}, {}):
        assert client.post(url, json=body).status_code == 400
    assert client.post("/api/settings/acquisition/nope", json={"gain_db": 1}).status_code == 400
    client.svc.cam.setting_limits = lambda: {"exposure_us": (35.0, 999985.0)}
    r = client.post(url, json={"exposure_us": 20})
    assert r.status_code == 400 and "35" in r.json()["detail"]
    with pytest.raises(ProfileError):
        save_acquisition(NAME, {"width": 100}, cfg_dir)
    assert profile_text(cfg_dir) == before
    assert client.svc.profile.acquisition.exposure_us == 5000


def test_board_applies_everywhere_without_restart(client, cfg_dir):
    """보드를 저장하면 주석을 남긴 채 파일이 바뀌고 모노·스테레오·멀티 뷰와 가상 카메라에 바로 적용된다.

    인자:
        client: 가상 카메라가 연결된 웹 시험 클라이언트.
        cfg_dir: 설정 폴더.
    """
    r = client.post("/api/settings/board", json={"inner_cols": 8, "inner_rows": 5, "square_mm": 29.8})
    assert r.status_code == 200 and r.json()["board"]["square_mm"] == 29.8
    saved = load_board(config_dir=cfg_dir)
    assert (saved.inner_cols, saved.inner_rows, saved.square_mm) == (8, 5, 29.8)
    assert "[중요]" in (cfg_dir / "boards" / "checker_default.yaml").read_text(encoding="utf-8")
    assert client.svc.board == saved and client.svc.cam.board == saved
    assert client.app.state.modules is not None and client.app.state.multiview._board == saved
    assert client.post("/api/session/start").json()["session"] is not None
    assert client.svc.session.board == saved


def test_board_rejected_when_invalid_or_capturing(client, cfg_dir):
    """잘못된 보드와 촬영 중 변경은 거절하고, 계산하지 않은 사진이 있으면 확인을 받는다.

    인자:
        client: 가상 카메라가 연결된 웹 시험 클라이언트.
        cfg_dir: 설정 폴더.
    """
    good = {"inner_cols": 8, "inner_rows": 5, "square_mm": 30}
    for bad in ({"inner_cols": 5}, {"inner_rows": 2}, {"square_mm": 0}, {"inner_cols": 51}):
        assert client.post("/api/settings/board", json={**good, **bad}).status_code == 400
    client.post("/api/session/start")
    assert client.post("/api/settings/board", json=good).status_code == 400
    assert client.post("/api/settings/acquisition/try", json={"gain_db": 1}).status_code == 400
    deadline = time.monotonic() + 10
    while client.post("/api/session/capture").status_code != 200:   # 첫 프레임이 들어올 때까지는 거절된다
        assert time.monotonic() < deadline, "가상 카메라 프레임이 오지 않습니다"
        time.sleep(0.05)
    client.post("/api/session/stop")
    assert client.post("/api/settings/board", json=good).status_code == 409
    assert load_board(config_dir=cfg_dir).inner_cols == 9
    assert client.post("/api/settings/board", json={**good, "force": True}).status_code == 200
    assert client.svc.session is None


def test_recapture_needs_same_board():
    """다른 보드로 찍은 결과의 사진은 이어서 쓰지 않는다 (보드 기록이 없는 옛 결과는 통과)."""
    now = BoardSpec("b", 9, 6, 25.0)
    check_same_board({"inner_cols": 9, "inner_rows": 6, "square_mm": 25}, now)
    check_same_board(None, now)
    with pytest.raises(ServiceError, match="24.8 mm"):
        check_same_board({"inner_cols": 9, "inner_rows": 6, "square_mm": 24.8}, now)


def test_yaml_edit_stays_in_section(tmp_path):
    """같은 이름이 다른 섹션에 있어도 지정한 섹션만 바꾸고, 줄바꿈(CRLF)과 주석을 지킨다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    path = tmp_path / "a.yaml"
    path.write_bytes("one:\r\n  v: 1  # 하나\r\n# 설명\r\ntwo:\r\n  v: 2.0    # 둘\r\n".encode())
    update_yaml_values(path, {"v": 35.5}, "two")
    assert path.read_bytes().decode() == "one:\r\n  v: 1  # 하나\r\n# 설명\r\ntwo:\r\n  v: 35.5   # 둘\r\n"
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {"one": {"v": 1}, "two": {"v": 35.5}}
    with pytest.raises(ProfileError):
        update_yaml_values(path, {"none": 1}, "two")


def test_real_camera_limits_from_nodes(monkeypatch):
    """실제 카메라는 노드의 범위를 알려 주고, GainRaw 만 있으면 환산 범위(0~24 dB)를 쓴다.

    인자:
        monkeypatch: pytest 의 임시 교체 도구.
    """
    class Node:
        """범위만 있는 가짜 노드."""

        def GetMin(self):
            """최솟값.

            반환:
                35.
            """
            return 35

        def GetMax(self):
            """최댓값.

            반환:
                999985.
            """
            return 999985

    cam = Camera(load_profile(NAME))
    monkeypatch.setattr(cam, "_node", lambda name: Node() if name in ("ExposureTimeAbs", "GainRaw") else None)
    assert cam.setting_limits() == {"exposure_us": (35.0, 999985.0), "gain_db": (0.0, 24.0)}
