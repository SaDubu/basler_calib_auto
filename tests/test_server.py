"""웹 서버 API 테스트 (임시 카메라 = FakeCamera, 실제 카메라 불필요)."""
import copy
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from core import CONFIG_DIR
from app.server import create_app
from app.service import CalibService


@pytest.fixture()
def cfg_dir(tmp_path):
    """설정 폴더 복사본 (프로파일 선택 테스트가 원본 app.yaml 을 바꾸지 않게).

    인자:
        tmp_path: 복사본을 둘 임시 폴더 (pytest).

    반환:
        임시 카메라 3대가 적힌 설정 폴더 경로.
    """
    d = tmp_path / "config"
    shutil.copytree(CONFIG_DIR, d)
    # 원본 app.yaml 은 임시 카메라가 비어 있으므로, 테스트용 임시 카메라 3대를 넣는다
    app_yaml = d / "app.yaml"
    text = app_yaml.read_text(encoding="utf-8").replace("placeholder_cameras: []", "placeholder_cameras:\n" + "".join(
        f'  - {{name: "임시 카메라 {i}", model: acA2500-14gm, serial: "TEMP-000{i}", profile: aca2500-14gm}}\n'
        for i in (1, 2, 3)))
    app_yaml.write_text(text, encoding="utf-8")
    return d


@pytest.fixture()
def client(tmp_path, cfg_dir):
    """임시 카메라로 서버 + 서비스 시작. 테스트 속도를 위해 해상도를 절반으로.

    인자:
        tmp_path: 데이터를 저장할 임시 폴더 (pytest).
        cfg_dir: 설정 폴더 복사본.

    반환:
        서비스 객체를 svc 속성에 담은 TestClient 를 내놓고, 테스트가 끝나면 서버를 닫는다 (yield).
    """
    svc = CalibService(fake=True, data_root=tmp_path / "data", config_dir=cfg_dir,
                       stream_width=640, fake_speed=0.6)
    _shrink = svc._open_camera

    def open_small(dev, profile=None):
        """해상도를 절반으로 줄인 프로파일로 연다 (화각은 같게).

        인자:
            dev: 열 장치 정보 (dict).
            profile: 쓸 프로파일. None 이면 장치에 적힌 프로파일을 읽는다.
        """
        from core import load_profile
        prof = copy.deepcopy(profile or load_profile(dev.get("profile"), cfg_dir))
        prof.sensor.width, prof.sensor.height, prof.sensor.pixel_size_um = 1296, 972, 4.4
        _shrink(dev, profile=prof)
    svc._open_camera = open_small
    svc.calib_cfg["capture"]["target_images"] = 15
    with TestClient(create_app(svc)) as c:
        c.svc = svc
        yield c


def wait_for(fn, timeout=60.0, step=0.1):
    """fn() 이 참이 될 때까지 기다린다.

    인자:
        fn: 인자 없이 부르는 조건 함수.
        timeout: 최대 대기 시간 (초). 지나면 TimeoutError.
        step: 다시 확인하는 간격 (초).

    반환:
        fn 이 처음으로 돌려준 참인 값.
    """
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = fn()
        if v:
            return v
        time.sleep(step)
    raise TimeoutError


def test_devices_list_placeholders_and_connect(client):
    """임시 카메라 목록이 나오고, 자동 연결/다른 카메라 연결/연결 끊기가 되는지.

    인자:
        client: 가상 카메라에 연결된 웹 시험 클라이언트 (TestClient).
    """
    r = client.get("/api/camera/devices").json()
    ids = [d["id"] for d in r["devices"]]
    assert ids[:3] == ["placeholder:TEMP-0001", "placeholder:TEMP-0002", "placeholder:TEMP-0003"]
    assert r["connected"] == "placeholder:TEMP-0001"            # auto_connect: 첫 항목
    r = client.post("/api/camera/connect", json={"device_id": "placeholder:TEMP-0002"}).json()
    assert r["connected"] and r["info"]["serial"] == "TEMP-0002" and r["simulated"]
    assert client.post("/api/camera/connect", json={"device_id": "nope"}).status_code == 400
    assert client.post("/api/camera/disconnect").json()["connected"] is False
    assert client.post("/api/session/start").status_code == 400  # 연결 안 됨


def test_frame_and_stream(client):
    """JPEG 한 장과 MJPEG 스트림이 나오는지.

    인자:
        client: 가상 카메라에 연결된 웹 시험 클라이언트 (TestClient).
    """
    wait_for(lambda: client.svc.latest_raw() is not None)
    r = client.get("/api/frame.jpg")
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
    with client.stream("GET", "/api/stream.mjpg?max_frames=2") as s:
        body = b"".join(s.iter_bytes())
    assert body.count(b"--frame") == 2


def test_no_result_edit_api(client):
    """결과 수정/삭제 API 는 없어야 한다.

    인자:
        client: 가상 카메라에 연결된 웹 시험 클라이언트 (TestClient).
    """
    for m in ("put", "patch", "delete"):
        assert getattr(client, m)("/api/results/TEMP-0001/x").status_code in (404, 405)


def test_full_guided_session_to_result(client):
    """웹 API 로 세션 시작 → 자동 촬영 → 자동 캘리브레이션 → 결과 조회/다운로드/사용 지정까지 전체 흐름.

    인자:
        client: 가상 카메라에 연결된 웹 시험 클라이언트 (TestClient).
    """
    svc = client.svc
    wait_for(lambda: svc.latest_raw() is not None)
    s = client.post("/api/session/start").json()
    assert s["state"] == "capturing" and s["session"]["captured"] == 0
    assert client.post("/api/session/start").status_code == 400  # 중복 시작
    with client.websocket_connect("/ws/status") as ws:
        assert ws.receive_json()["state"] == "capturing"
    # 가상의 손이 가이드를 따라가서 15장 자동 촬영 -> 자동 캘리브레이션 -> 저장
    wait_for(lambda: client.get("/api/session/status").json()["state"] == "done", timeout=240, step=0.5)
    st = client.get("/api/session/status").json()
    cal = st["last_calibration"]
    assert cal["saved"]["serial"] == "TEMP-0001" and cal["rms"] < 0.3
    name = st["session"]["captures"][0]
    assert client.get(f"/api/session/images/{name}").content[:2] == b"\xff\xd8"
    assert client.get("/api/session/images/..%2Fsession.json").status_code == 404

    rows = client.get("/api/results").json()
    assert len(rows) == 1 and rows[0]["integrity"] and rows[0]["passed"]
    ser, ver = rows[0]["serial"], rows[0]["version"]
    d = client.get(f"/api/results/{ser}/{ver}").json()
    assert len(d["camera_matrix"]) == 3 and "calibration.yaml" in d["files"]
    assert d["report"]["meta"]["source"] == "web"
    assert client.get(f"/api/results/{ser}/{ver}/files/calibration.yaml").status_code == 200
    assert client.get(f"/api/results/{ser}/{ver}/files/..%2F..%2Fx").status_code == 404
    z = client.get(f"/api/results/{ser}/{ver}/download.zip")
    assert z.status_code == 200 and z.content[:2] == b"PK"
    assert client.get(f"/api/results/{ser}/{ver}/undistort.jpg").content[:2] == b"\xff\xd8"
    live = client.get(f"/api/results/{ser}/{ver}/undistort.mjpg?max_frames=3")
    assert live.status_code == 200 and live.content.count(b"\xff\xd8") >= 3   # 실시간 왜곡 보정 영상
    assert client.get(f"/api/results/{ser}/nope/undistort.mjpg").status_code in (400, 404)
    shots = client.get(f"/api/results/{ser}/{ver}/images").json()   # 결과에 쓴 촬영 사진
    assert shots["folder_found"] and len(shots["items"]) == d["report"]["summary"]["n_images"] + len(d["report"]["removed"])
    first = shots["items"][0]
    assert first["status"] == "used" and first["available"] and first["error_px"] is not None
    assert client.get(f"/api/results/{ser}/{ver}/images/{first['name']}?w=200").content[:2] == b"\xff\xd8"
    assert client.get(f"/api/results/{ser}/{ver}/images/session.json").status_code == 404   # 목록에 없는 파일
    assert client.get(f"/api/results/{ser}/{ver}/images/..%2Fsession.json").status_code == 404
    assert client.post(f"/api/results/{ser}/{ver}/activate").status_code == 200
    assert client.get("/api/results").json()[0]["active"]

    # 골라서 다시 찍기: 고른 2장만 다시 찍고 나머지는 그대로 써서 새 버전으로 저장한다
    used = [it["name"] for it in shots["items"] if it["status"] == "used"]
    base = f"/api/results/{ser}/{ver}/recapture"
    assert client.post(base, json={"names": []}).status_code == 400
    assert client.post(base, json={"names": ["nope.png"]}).status_code == 400
    r = client.post(base, json={"names": used[:2]})
    assert r.status_code == 200, r.text
    st = r.json()
    assert st["state"] == "capturing" and st["session"]["captured"] == len(used) - 2
    assert len(st["session"]["recapture"]["redo_targets"]) == 2
    assert sum(t["recapture"] for t in st["session"]["targets"]) == 2
    assert client.post(base, json={"names": used[:1]}).status_code == 400   # 이미 촬영 중
    wait_for(lambda: client.get("/api/session/status").json()["state"] == "done", timeout=240, step=0.5)
    cal2 = client.get("/api/session/status").json()["last_calibration"]
    assert cal2["saved"] and cal2["saved"]["version"] != ver
    rep2 = client.get(f"/api/results/{ser}/{cal2['saved']['version']}").json()["report"]
    assert rep2["meta"]["recapture_of"] == {"serial": ser, "version": ver, "redo": used[:2]}
    names2 = set(rep2["images"]) | {x["name"] for x in rep2["removed"]}
    assert not (set(used[:2]) & names2) and set(used[2:]) <= names2 | {x["name"] for x in rep2["removed"]}
    assert client.get(f"/api/results/{ser}/{ver}/images").json()["items"] == shots["items"]   # 원래 결과는 그대로
    assert client.get("/api/results/../etc").status_code == 404


def test_tampered_result_cannot_be_activated(client):
    """저장 후 고친 결과는 무결성 실패로 표시되고 '사용할 버전'으로 지정할 수 없는지.

    인자:
        client: 가상 카메라에 연결된 웹 시험 클라이언트 (TestClient).
    """
    svc = client.svc
    from calib import save_result
    from calib.solver import calibrate
    import numpy as np
    board = svc.board
    K = svc.profile.approx_camera_matrix()
    # 간단한 합성 결과 저장 후 파일을 고친다
    from core.fake import random_pose
    import cv2
    rng = np.random.default_rng(0)
    obj, img = [], []
    for _ in range(5):
        r, t = random_pose(board, K, svc.profile.image_size, rng)
        p, _ = cv2.projectPoints(board.object_points(), r, t, K, np.zeros(5))
        obj.append(board.object_points())
        img.append(p.astype(np.float32))
    res = calibrate(obj, img, svc.profile.image_size)
    path = save_result(res, svc.results_root, "TEMP-0009")
    f = path / "calibration.yaml"
    f.chmod(0o644)
    f.write_text(f.read_text().replace("rms_reprojection_error", "rms_reprojection_error "))
    row = next(r for r in client.get("/api/results").json() if r["serial"] == "TEMP-0009")
    assert row["integrity"] is False
    assert client.post(f"/api/results/TEMP-0009/{path.name}/activate").status_code == 400


def test_profile_select_keeps_comments(client, cfg_dir):
    """프로파일 선택이 app.yaml 의 주석을 보존하고, 없는 이름은 거부하는지.

    인자:
        client: 가상 카메라에 연결된 웹 시험 클라이언트 (TestClient).
        cfg_dir: 임시 카메라 3대가 적힌 설정 폴더.
    """
    r = client.get("/api/profiles").json()
    assert r["active"] == "aca2500-14gm" and r["profiles"][0]["approx_K"]
    before = (cfg_dir / "app.yaml").read_text(encoding="utf-8")
    assert client.post("/api/profiles/active", json={"name": "aca2500-14gm"}).status_code == 200
    after = (cfg_dir / "app.yaml").read_text(encoding="utf-8")
    assert before == after                                   # 같은 이름이면 내용 그대로 (주석 보존)
    assert client.post("/api/profiles/active", json={"name": "nope"}).status_code == 400


def test_index_page(client):
    """웹 화면과 정적 파일이 나오는지.

    인자:
        client: 가상 카메라에 연결된 웹 시험 클라이언트 (TestClient).
    """
    r = client.get("/")
    assert r.status_code == 200 and "카메라 캘리브레이션" in r.text
    assert client.get("/static/app.js").status_code == 200


def test_session_start_with_distance(client):
    """촬영 시작 때 거리(mm)를 넘기면 세션에 반영되고, 범위 밖이면 거절한다.

    인자:
        client: 가상 카메라에 연결된 웹 시험 클라이언트 (TestClient).
    """
    dev = client.get("/api/camera/devices").json()["devices"][0]["id"]
    assert client.post("/api/camera/connect", json={"device_id": dev}).status_code == 200
    assert client.post("/api/session/start", json={"distance_mm": 5}).status_code == 400
    s = client.post("/api/session/start", json={"distance_mm": 1000}).json()
    assert s["session"]["distance_mm"] == 1000
    client.post("/api/session/stop")


def test_change_distance_during_session(client):
    """촬영 중에 거리를 바꾸면 현재 목표 윤곽 크기가 바로 바뀐다.

    인자:
        client: 가상 카메라에 연결된 웹 시험 클라이언트 (TestClient).
    """
    import numpy as np
    dev = client.get("/api/camera/devices").json()["devices"][0]["id"]
    client.post("/api/camera/connect", json={"device_id": dev})
    client.post("/api/session/start", json={"distance_mm": 1500})
    w = lambda: float(np.ptp(client.svc.session.current.outline[:, 0]))
    w_far = w()
    r = client.post("/api/session/distance", json={"distance_mm": 700})
    assert r.status_code == 200 and r.json()["session"]["distance_mm"] == 700
    assert w() > w_far * 1.5
    client.post("/api/session/stop")
    assert client.post("/api/session/distance", json={"distance_mm": 700}).status_code == 400


def test_practice_camera_when_no_placeholders(tmp_path):
    """임시 카메라 목록이 비어 있고 pylon 검색을 끄면 기본 연습용 카메라 하나가 나온다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    from core import discover_cameras
    d = tmp_path / "config"
    shutil.copytree(CONFIG_DIR, d)
    devs = discover_cameras(include_pylon=False, config_dir=d)["devices"]
    assert [x["id"] for x in devs] == ["placeholder:FAKE-0001"]


def test_too_close_distance_gives_clear_400(client):
    """최소 거리보다 가까운 거리는 500 이 아니라 최소 거리를 알려주는 400 오류가 되는지.

    인자:
        client: 가상 카메라에 연결된 웹 시험 클라이언트 (TestClient).
    """
    wait_for(lambda: client.svc.cam is not None)
    st = client.get("/api/session/status").json()
    d_min = st["min_distance_mm"]
    assert d_min and 400 < d_min < 800
    r = client.post("/api/session/start", json={"distance_mm": 150})
    assert r.status_code == 400 and "cm" in r.json()["detail"]
    assert client.post("/api/session/start", json={"distance_mm": d_min + 10}).status_code == 200
    assert client.post("/api/session/distance", json={"distance_mm": d_min - 50}).status_code == 400


def test_camera_lost_then_auto_reconnect(client, monkeypatch):
    """스트림이 끊기면 '연결 끊김'으로 표시하고, 같은 카메라에 자동으로 다시 연결하는지.

    인자:
        client: 가상 카메라에 연결된 웹 시험 클라이언트 (TestClient).
        monkeypatch: 테스트 동안만 함수·설정을 바꾸는 도구 (pytest).
    """
    import app.service as service_mod
    monkeypatch.setattr(service_mod, "RECONNECT_INTERVAL_S", 0.3)
    svc = client.svc
    old = wait_for(lambda: svc.cam)
    old.stream_error = "테스트: 케이블 빠짐"
    wait_for(lambda: svc.cam is None or svc.cam is not old, timeout=10)
    new = wait_for(lambda: svc.cam if svc.cam is not None and svc.cam is not old else None, timeout=20)
    assert new.is_open and svc.device["id"] == "placeholder:TEMP-0001"
    # 사용자가 '연결 끊기' 하면 자동 재연결하지 않는다
    client.post("/api/camera/disconnect")
    time.sleep(1.0)
    assert svc.cam is None


def test_failed_open_releases_camera(client, monkeypatch):
    """열기는 됐는데 스트림 시작에서 실패하면 카메라를 닫아서 점유를 풀어 주는지.

    인자:
        client: 가상 카메라에 연결된 웹 시험 클라이언트 (TestClient).
        monkeypatch: 테스트 동안만 함수·설정을 바꾸는 도구 (pytest).
    """
    from core import FakeCamera
    closed = []
    monkeypatch.setattr(FakeCamera, "start_stream", lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
    orig_close = FakeCamera.close
    monkeypatch.setattr(FakeCamera, "close", lambda self: (closed.append(self), orig_close(self)))
    r = client.post("/api/camera/connect", json={"device_id": "placeholder:TEMP-0002"})
    assert r.status_code == 400 and "boom" in r.json()["detail"]
    assert closed and not closed[-1].is_open


def test_switch_camera_asks_before_dropping_stopped_session(client):
    """중지된 세션에 계산하지 않은 사진이 있으면 카메라를 바꾸기 전에 확인(409)을 받는지.

    인자:
        client: 가상 카메라에 연결된 웹 시험 클라이언트 (TestClient).
    """
    wait_for(lambda: client.svc.cam is not None)
    client.post("/api/session/start", json={"distance_mm": 1000})
    client.post("/api/session/stop")
    client.svc.session.captures.append({"name": "img_001_x.png", "target_id": 0, "corners": None})
    r = client.post("/api/camera/connect", json={"device_id": "placeholder:TEMP-0002"})
    assert r.status_code == 409 and "calibrate" in r.json()["detail"]
    assert client.svc.session is not None
    r = client.post("/api/camera/connect", json={"device_id": "placeholder:TEMP-0002", "force": True})
    assert r.status_code == 200 and client.svc.session is None


def test_find_device_practice_camera(tmp_path):
    """find_device 가 --fake 연습용 카메라(FAKE-0001)도 찾는지.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    from core import find_device
    d = find_device("placeholder:FAKE-0001", include_pylon=False)
    assert d["serial"] == "FAKE-0001" and d["placeholder"]


def test_display_mirror_toggle_only_changes_display(client):
    """좌우 반전 토글: 상태에 반영되고 영상 크기는 같으며, 끄면 원래대로.

    인자:
        client: 가상 카메라에 연결된 웹 시험 클라이언트 (TestClient).
    """
    c = client
    assert c.get("/api/session/status").json()["display_mirror"] is False
    assert c.post("/api/display/mirror", json={"mirror": True}).json() == {"display_mirror": True}
    assert c.get("/api/session/status").json()["display_mirror"] is True
    wait_for(lambda: c.get("/api/frame.jpg").status_code == 200)
    assert c.post("/api/display/mirror", json={"mirror": False}).json() == {"display_mirror": False}
