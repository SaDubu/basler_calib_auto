"""가짜 리그로 스테레오 서비스와 웹 API의 전체 흐름을 검증한다."""
import shutil
import stat
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from app.server import create_app
from app.service import CalibService
from app.stereo_service import StereoService, pairing_warning
from calib.io import save_result
from calib.solver import CalibrationResult
from calib.stereo_session import StereoSession
from test_stereo import TEST_RIG, cfgdir


@pytest.fixture
def stereo_client(cfgdir, tmp_path):
    """작은 리그를 웹으로 열고 설정 폴더와 결과를 격리한다.

    인자:
        cfgdir: 시험용 설정 폴더.
        tmp_path: 데이터를 저장할 임시 폴더 (pytest).

    반환:
        (TestClient, StereoService) 를 내놓고, 테스트가 끝나면 서버를 닫는다 (yield).
    """
    mono = CalibService(fake=True, config_dir=cfgdir, data_root=tmp_path, auto_connect=False)
    stereo = StereoService(fake=True, config_dir=cfgdir, data_root=tmp_path, stream_width=640, fake_speed=0.75)
    stereo.calib_cfg["stereo"] = {**stereo.calib_cfg["stereo"], "target_pairs": 10, "min_pairs": 8}
    with TestClient(create_app(mono, stereo_service=stereo)) as client:
        yield client, stereo


def wait_for_status(client, predicate, seconds=55):
    """조건이 맞는 스테레오 상태를 기다리고 시간 초과에는 마지막 상태를 보여준다.

    인자:
        client: 웹 시험 클라이언트 (TestClient).
        predicate: 상태 dict 를 받아 기다리던 상태면 True 를 주는 함수.
        seconds: 최대 대기 시간 (초).

    반환:
        조건을 처음 만족한 상태 (dict). 시간이 지나거나 계산이 실패하면 테스트를 실패로 끝낸다.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        state = client.get("/api/stereo/session/status").json()
        if predicate(state):
            return state
        if (state["last_calibration"] or {}).get("error"):
            pytest.fail(str(state["last_calibration"]))
        time.sleep(0.1)
    pytest.fail(str(state))


def connect_stereo(client):
    """테스트용 리그를 연결한다.

    인자:
        client: 웹 시험 클라이언트 (TestClient).
    """
    response = client.post("/api/stereo/connect", json={"rig": "test_rig"})
    assert response.status_code == 200, response.text


def test_stereo_connection_and_stream(stereo_client):
    """모노 점유 확인, 좌우 한 화면 스트림과 양방향 연결 전환을 검증한다.

    인자:
        stereo_client: (TestClient, StereoService).
    """
    client, _ = stereo_client
    host = client.get("/")
    assert 'data-tab="stereo"' in host.text
    devices = client.get("/api/camera/devices").json()["devices"]
    assert client.post("/api/camera/connect", json={"device_id": devices[0]["id"]}).status_code == 200
    assert any(r["name"] == "test_rig" for r in client.get("/api/stereo/rigs").json()["rigs"])
    body = {"rig": "test_rig"}
    assert client.post("/api/stereo/connect", json=body).status_code == 409
    assert client.post("/api/stereo/connect", json={**body, "force": True}).status_code == 200
    assert not client.get("/api/camera/info").json()["connected"]
    wait_for_status(client, lambda s: (s["rig"]["pairing"] or {}).get("pairs", 0) > 0)
    response = client.get("/api/stereo/stream.mjpg?max_frames=2")
    assert response.headers["cache-control"] == "no-store"
    assert response.content.count(b"\xff\xd8") == 2
    response = client.get("/api/stereo/frame.jpg")
    image = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (240, 640, 3)
    body = {"device_id": devices[0]["id"]}
    assert client.post("/api/camera/connect", json=body).status_code == 409
    assert client.post("/api/camera/connect", json={**body, "force": True}).status_code == 200
    assert not client.get("/api/stereo/session/status").json()["rig"]["connected"]


def test_stereo_capture_to_read_only_result(stereo_client, monkeypatch):
    """10쌍 자동 촬영, 계산 중 상태 응답, 정렬과 결과 무결성을 확인한다.

    인자:
        stereo_client: (TestClient, StereoService).
        monkeypatch: 테스트 동안만 함수·설정을 바꾸는 도구 (pytest).
    """
    client, stereo = stereo_client
    entered, release = threading.Event(), threading.Event()
    calibrate = StereoSession.calibrate

    def paused_calibration(session):
        """상태 응답이 계산 종료를 기다리는지 확인할 수 있게 제어한다.

        인자:
            session: 계산할 촬영 세션 (StereoSession).

        반환:
            원래 calibrate 가 준 계산 결과.
        """
        entered.set()
        assert release.wait(8)
        return calibrate(session)

    monkeypatch.setattr(StereoSession, "calibrate", paused_calibration)
    connect_stereo(client)
    assert client.post("/api/stereo/session/start").status_code == 200
    try:
        state = wait_for_status(client, lambda s: s["state"] == "calibrating")
        assert entered.wait(1)
        assert state["session"]["captured"] == 10
        with client.websocket_connect("/ws/stereo/status") as ws:
            start = time.monotonic()
            assert ws.receive_json()["state"] == "calibrating"
            assert time.monotonic() - start < 1
    finally:
        release.set()
    state = wait_for_status(client, lambda s: s["state"] == "done")
    summary = state["last_calibration"]
    assert summary["baseline_mm"] == pytest.approx(np.linalg.norm(stereo.rig.true_T), abs=3)
    saved = summary["saved"]
    base = f"/api/stereo/results/{saved['rig']}/{saved['version']}"
    result = client.get(base).json()
    assert result["integrity"]
    assert len(result["R"]) == 3 and len(result["K1"]) == 3
    assert len(result["report"]["validation"]["checks"]) == 5
    assert {"stereo.yaml", "report.json", "left.yaml", "right.yaml"} <= set(result["files"])
    assert client.get(base + "/download.zip").content[:2] == b"PK"
    assert client.get(base + "/files/left.yaml").status_code == 200
    assert client.get(base + "/rectify.mjpg?max_frames=2").content.count(b"\xff\xd8") == 2
    shots = client.get(base + "/images").json()   # 결과에 쓴 사진 쌍
    assert shots["folder_found"] and {it["status"] for it in shots["items"]} >= {"used"}
    used = next(it for it in shots["items"] if it["status"] == "used")
    assert used["available"] and len(used["error_px"]) == 2
    assert client.get(base + "/images/" + used["name"] + "?w=300").content[:2] == b"\xff\xd8"
    assert client.get(base + "/images/not_a_pair").status_code == 404
    name = state["session"]["captures"][0]
    assert client.get(f"/api/stereo/session/images/{name}").content[:2] == b"\xff\xd8"
    assert client.get("/api/stereo/session/images/..%2Fsession.json").status_code == 404
    assert client.get(base + "/files/..%2F..%2Foutside.yaml").status_code == 404
    for method in ("PUT", "PATCH", "DELETE"):
        assert client.request(method, base).status_code in (404, 405)

    # 골라서 다시 찍기: 고른 1쌍만 다시 찍고 나머지 쌍은 그대로 써서 새 버전으로 저장한다
    kept = [it["name"] for it in shots["items"] if it["status"] in ("used", "holdout")]
    assert client.post(base + "/recapture", json={"names": ["x"]}).status_code == 400
    r = client.post(base + "/recapture", json={"names": [used["name"]], "force": True})
    assert r.status_code == 200, r.text
    st = r.json()
    assert st["state"] == "capturing" and st["recapture"]["redo"] == [used["name"]]
    assert st["session"]["captured"] == len(kept) - 1
    st = wait_for_status(client, lambda s: s["state"] == "done")
    again = st["last_calibration"]["saved"]
    assert again and again["version"] != saved["version"]
    rep2 = client.get(f"/api/stereo/results/{again['rig']}/{again['version']}").json()["report"]
    assert rep2["meta"]["recapture_of"]["version"] == saved["version"]
    assert used["name"] not in set(rep2["pairs"]) | set(rep2["holdout"])

    path = stereo.result_path(saved["rig"], saved["version"]) / "report.json"
    path.chmod(stat.S_IWRITE | stat.S_IREAD)
    path.write_bytes(path.read_bytes() + b" ")
    assert not client.get(base).json()["integrity"]
    assert not next(r for r in client.get("/api/stereo/results").json() if r["version"] == saved["version"])["integrity"]
    assert client.get(base + "/rectify.mjpg?max_frames=1").status_code == 400


def test_stereo_reuses_matching_mono_result(stereo_client):
    """카메라 해상도가 맞는 모노 버전만 가져오고 반대쪽은 쌍으로 계산한다.

    인자:
        stereo_client: (TestClient, StereoService).
    """
    client, stereo = stereo_client
    connect_stereo(client)
    camera = stereo.rig.profiles["left"]
    serial = stereo.rig.info()["left"]["serial"]
    mono = CalibrationResult(camera.approx_camera_matrix(), np.zeros((1, 5)), 0.1,
                             np.array([0.1]), (640, 480), ["img.png"])
    incorrect = save_result(mono, stereo.data_root / "results", serial)
    response = client.post("/api/stereo/session/start", json={"left_result": incorrect.name})
    assert response.status_code == 400
    assert "해상도" in response.json()["detail"]
    mono.image_size = camera.image_size
    valid = save_result(mono, stereo.data_root / "results", serial)
    response = client.post("/api/stereo/session/start", json={"left_result": valid.name})
    assert response.status_code == 200, response.text
    assert response.json()["intrinsics"] == {"left": valid.name}
    assert set(stereo.session.intrinsics) == {"left"}
    assert client.post("/api/stereo/session/stop").status_code == 200


def test_stereo_reconnect_preserves_session(stereo_client, monkeypatch):
    """카메라 스트림이 끊겨도 재연결 뒤 같은 촬영 세션으로 이어간다.

    인자:
        stereo_client: (TestClient, StereoService).
        monkeypatch: 테스트 동안만 함수·설정을 바꾸는 도구 (pytest).
    """
    client, stereo = stereo_client
    monkeypatch.setattr("app.stereo_service.RECONNECT_INTERVAL_S", 0.01)
    connect_stereo(client)
    assert client.post("/api/stereo/session/start").status_code == 200
    original_rig, original_session = stereo.rig, stereo.session
    original_rig.stream_error = "테스트에서 발생시킨 스트림 중단"
    state = wait_for_status(client, lambda s: s["rig"]["connected"] and stereo.rig is not original_rig, seconds=6)
    assert state["state"] == "capturing" and stereo.session is original_session
    assert client.post("/api/stereo/session/stop").status_code == 200


def test_pairing_warning_names_the_missing_camera():
    """쌍이 멈췄을 때 어느 카메라 영상이 없는지, 동기 방식에 맞는 원인을 알려 준다."""
    both = {"left": 5, "right": 5}
    stats = {"pairs": 3, "rejected": 0, "max_dt_ms": 30.0}
    assert pairing_warning(1.0, {"left": 5, "right": 0}, "hardware", stats) is None     # 아직 기다리는 중
    text = pairing_warning(9.0, {"left": 5, "right": 0}, "hardware", stats)
    assert "오른쪽 카메라 영상이 들어오지 않아" in text and "software" in text and "배선" in text
    assert "왼쪽 카메라 영상" in pairing_warning(9.0, {"left": 0, "right": 5}, "software", stats)
    assert "배선" not in pairing_warning(9.0, {"left": 0, "right": 5}, "software", stats)
    for counts in ({"left": 5, "right": 0}, {"left": 0, "right": 0}):
        action = pairing_warning(9.0, counts, "action", stats)
        assert "broadcast" in action and "배선" not in action
    assert "두 카메라 모두" in pairing_warning(9.0, {"left": 0, "right": 0}, "software", stats)
    skew = pairing_warning(9.0, both, "software", {"pairs": 1, "rejected": 40, "max_dt_ms": 30.0})
    assert "시각 차" in skew and "30" in skew and "software_trigger" in skew
    assert "배선" not in pairing_warning(9.0, both, "software_trigger", {"pairs": 0, "rejected": 5})
    assert "좌우 영상 쌍이 만들어지지 않고" in pairing_warning(9.0, both, "hardware", stats)


def test_status_shows_pairing_warning_when_right_frames_stop(stereo_client, monkeypatch):
    """오른쪽 영상이 없어 쌍이 한동안 멈추면 상태에 안내가 나오고, 정상일 때는 나오지 않는다.

    인자:
        stereo_client: (TestClient, StereoService).
        monkeypatch: 테스트 동안만 함수·설정을 바꾸는 도구 (pytest).
    """
    client, stereo = stereo_client
    connect_stereo(client)
    state = wait_for_status(client, lambda s: (s["rig"]["pairing"] or {}).get("pairs", 0) > 0)
    assert state["rig"]["warning"] is None
    monkeypatch.setattr(stereo.rig, "latest_pair", lambda: None)
    monkeypatch.setattr(stereo.rig, "frame_counts", lambda: {"left": 9, "right": 0})
    monkeypatch.setattr(stereo.rig.pairer, "last_rejected_dt_ms", 42.5)
    monkeypatch.setattr(stereo.rig, "stream_stats", lambda: {
        "incomplete": {"left": 0, "right": 2}, "trigger_error": None}, raising=False)
    info = client.get("/api/stereo/session/status").json()["rig"]
    assert info["last_rejected_dt_ms"] == 42.5 and info["frame_counts"]["left"] == 9
    assert info["stream"]["incomplete"]["right"] == 2
    stereo._pair_clock -= 30
    warning = client.get("/api/stereo/session/status").json()["rig"]["warning"]
    assert warning and "오른쪽 카메라 영상이 들어오지 않아" in warning


@pytest.fixture
def real_rig_client(cfgdir, tmp_path):
    """실제 카메라용(fake=False) 서비스와 시리얼이 빠진 리그 설정 복사본을 준비한다 (리그는 열지 않는다).

    인자:
        cfgdir: 시험용 설정 폴더.
        tmp_path: 설정 복사본과 데이터를 둘 임시 폴더 (pytest).

    반환:
        (TestClient, StereoService) 를 내놓고, 테스트가 끝나면 서버를 닫는다 (yield).
    """
    config = tmp_path / "config"
    shutil.copytree(cfgdir, config)

    def write(name, left, right):
        """left/right 카메라 항목을 바꾼 리그 파일을 쓴다.

        인자:
            name: 리그 이름 (파일 이름).
            left: 왼쪽 카메라에서 바꿀 항목 (dict).
            right: 오른쪽 카메라에서 바꿀 항목 (dict).
        """
        data = yaml.safe_load(yaml.safe_dump(TEST_RIG))
        data["rig"]["name"] = name
        data["rig"]["cameras"][0].update(left)
        data["rig"]["cameras"][1].update(right)
        (config / "rigs" / f"{name}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")

    write("no_serial", {"serial": None}, {"serial": None})
    write("half_serial", {"serial": "L-001"}, {"serial": None})
    write("ip_only", {"serial": None, "ip": "192.168.10.2"}, {"serial": None, "ip": "192.168.10.3"})
    write("same_ip", {"serial": None, "ip": "192.168.10.2"}, {"serial": None, "ip": "192.168.10.2"})
    mono = CalibService(fake=True, config_dir=config, data_root=tmp_path, auto_connect=False)
    stereo = StereoService(fake=False, config_dir=config, data_root=tmp_path, stream_width=640)
    with TestClient(create_app(mono, stereo_service=stereo)) as client:
        yield client, stereo


def test_real_rig_without_serials_cannot_connect(real_rig_client):
    """시리얼(또는 IP)이 비었거나 같은 리그는 목록에서 설정 오류로 막히고, 연결해도 모노 카메라를 끊지 않는다.

    인자:
        real_rig_client: (TestClient, 실제 카메라용 StereoService).
    """
    client, _ = real_rig_client
    rigs = {r["name"]: r for r in client.get("/api/stereo/rigs").json()["rigs"]}
    assert "시리얼" in rigs["no_serial"]["error"] and "왼쪽 / 오른쪽" in rigs["no_serial"]["error"]
    assert "오른쪽 카메라 시리얼" in rigs["half_serial"]["error"] and "왼쪽" not in rigs["half_serial"]["error"]
    assert "IP" in rigs["same_ip"]["error"]
    assert "error" not in rigs["ip_only"] and "error" not in rigs["test_rig"]
    devices = client.get("/api/camera/devices").json()["devices"]
    assert client.post("/api/camera/connect", json={"device_id": devices[0]["id"]}).status_code == 200
    response = client.post("/api/stereo/connect", json={"rig": "no_serial", "force": True})
    assert response.status_code == 400 and "시리얼" in response.json()["detail"]
    assert client.get("/api/camera/info").json()["connected"]      # 막힌 요청이 모노 연결을 끊지 않았다


def test_fake_rig_may_leave_serials_empty(cfgdir, tmp_path):
    """가짜 리그(--fake)는 시리얼이 없어도 연결할 수 있다 (연습용).

    인자:
        cfgdir: 시험용 카메라와 리그를 추가한 설정 폴더.
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    config = tmp_path / "config"
    shutil.copytree(cfgdir, config)
    data = yaml.safe_load(yaml.safe_dump(TEST_RIG))
    data["rig"]["name"] = "practice"
    for camera in data["rig"]["cameras"]:
        camera["serial"] = None
    (config / "rigs" / "practice.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    stereo = StereoService(fake=True, config_dir=config, data_root=tmp_path, stream_width=640)
    assert stereo.rig_config("practice").name == "practice"


def test_start_asks_before_replacing_stopped_or_finished_session(stereo_client):
    """모은 쌍이 있는 중지 세션과 끝난 세션은 확인(409) 없이 새 촬영으로 바뀌지 않는다.

    인자:
        stereo_client: (TestClient, StereoService).
    """
    client, stereo = stereo_client
    connect_stereo(client)
    assert client.post("/api/stereo/session/start").status_code == 200
    wait_for_status(client, lambda s: s["session"]["captured"] >= 1)
    assert client.post("/api/stereo/session/stop").status_code == 200
    first = stereo.session
    response = client.post("/api/stereo/session/start")
    assert response.status_code == 409 and "계산하지 않은 촬영" in response.json()["detail"]
    assert stereo.session is first and stereo.session_state == "stopped"
    assert client.post("/api/stereo/session/start", json={"force": True}).status_code == 200
    assert stereo.session is not first
    assert client.post("/api/stereo/session/stop").status_code == 200

    stereo.session_state = "done"                       # 끝난 세션 (저장한 결과가 있는 상태)
    response = client.post("/api/stereo/session/start")
    assert response.status_code == 409 and "방금 끝난 촬영" in response.json()["detail"]
    assert client.post("/api/stereo/session/start", json={"force": True}).status_code == 200
    assert client.post("/api/stereo/session/stop").status_code == 200

    stereo.session_state = "stopped"                    # 쌍이 하나도 없으면 물어볼 필요가 없다
    stereo.session.captures.clear()
    assert client.post("/api/stereo/session/start").status_code == 200
    assert client.post("/api/stereo/session/stop").status_code == 200


def test_start_with_working_distance_range(stereo_client):
    """직접 입력한 작업 거리로 가이드 거리가 정해지고, 잘못된 입력은 이유와 함께 거절된다.

    인자:
        stereo_client: (TestClient, StereoService).
    """
    client, stereo = stereo_client
    connect_stereo(client)
    rig = client.get("/api/stereo/session/status").json()["rig"]
    assert rig["working_range_mm"] == [700, 1100]
    for body, text in (({"near_mm": 800}, "둘 다"), ({"far_mm": 900}, "둘 다"),
                       ({"near_mm": 1000, "far_mm": 800}, "가까운 거리가 먼 거리보다"),
                       ({"near_mm": 50, "far_mm": 800}, "cm 안에서"),
                       ({"near_mm": 800, "far_mm": 9000}, "cm 안에서")):
        response = client.post("/api/stereo/session/start", json=body)
        assert response.status_code == 400 and text in response.json()["detail"], body
    assert stereo.session_state == "idle"
    response = client.post("/api/stereo/session/start", json={"near_mm": 800, "far_mm": 1000})
    assert response.status_code == 200, response.text
    progress = response.json()["session"]
    assert progress["working_range_mm"] == [800, 1000]
    assert progress["distances"] and all(800 <= d <= 1000 for d in progress["distances"])
    assert client.post("/api/stereo/session/stop").status_code == 200
    stereo.session.captures.clear()
    client.post("/api/stereo/session/start")
    assert client.get("/api/stereo/session/status").json()["session"]["working_range_mm"] == [700, 1100]
    assert client.post("/api/stereo/session/stop").status_code == 200


def test_recapture_needed_is_explained_and_not_saved(stereo_client, monkeypatch):
    """재촬영이 필요한 계산 결과는 저장하지 않고, 이유와 다시 찍을 위치를 상태로 알려 준다.

    인자:
        stereo_client: (TestClient, StereoService).
        monkeypatch: 테스트 동안만 함수·설정을 바꾸는 도구 (pytest).
    """
    client, stereo = stereo_client
    connect_stereo(client)
    assert client.post("/api/stereo/session/start").status_code == 200
    assert client.post("/api/stereo/session/stop").status_code == 200
    session = stereo.session

    def needs_recapture():
        """첫 목표를 재촬영 대상으로 되돌린 가짜 계산 결과를 돌려준다.

        반환:
            합격이지만 재촬영할 목표가 남은 계산 결과 흉내 객체.
        """
        session.targets[0].done, session.targets[0].recapture = False, True
        return SimpleNamespace(result=SimpleNamespace(summary=lambda: {"baseline_mm": 384.0}),
                               passed=True, outlier=SimpleNamespace(removed=[]))

    monkeypatch.setattr(session, "calibrate", needs_recapture)
    with stereo._operations:
        stereo._start_calibration()
    state = wait_for_status(client, lambda s: s["state"] == "capturing")
    summary = state["last_calibration"]
    assert summary["recapture"] == 1 and summary["saved"] is None
    assert "결과를 저장하지 않았습니다" in summary["message"] and "건너뛰기" in summary["message"]
    pending = [t for t in state["session"]["targets"] if t["recapture"] and not t["done"]]
    assert [t["id"] for t in pending] == [0] and pending[0]["distance_mm"]
    assert client.get("/api/stereo/results").json() == []
    assert client.post("/api/stereo/session/stop").status_code == 200


def test_web_raw_pair_capture(stereo_client):
    """웹에서 체커보드 없이 원본 쌍을 저장하고, 목록·미리보기를 읽고, 잘못된 요청은 거절한다.

    인자:
        stereo_client: (TestClient, StereoService).
    """
    client, stereo = stereo_client
    body = {"scene_id": "scene_web", "pattern_state": "on", "notes": "웹 저장", "working_distance_mm": 1000,
            "target_ids": ["block_10mm"]}
    assert client.post("/api/stereo/pairs/capture", json=body).status_code == 400  # 리그 연결 전
    connect_stereo(client)
    wait_for_status(client, lambda s: (s["rig"]["pairing"] or {}).get("pairs", 0) > 0)
    first = client.post("/api/stereo/pairs/capture", json=body)
    assert first.status_code == 200, first.text
    saved = first.json()["saved"]
    assert saved["files"] == {"left": "left_on.png", "right": "right_on.png"} and saved["pair_index"] == 1
    # 가이드 촬영 중이어도, 같은 장면에 패턴 OFF 를 따로 저장할 수 있다
    assert client.post("/api/stereo/session/start").status_code == 200
    second = client.post("/api/stereo/pairs/capture", json={**body, "pattern_state": "off"})
    assert second.status_code == 200 and second.json()["saved"]["files"]["left"] == "left_off.png"
    listing = client.get("/api/stereo/pairs").json()
    assert listing["root"].endswith("mavs_data") and len(listing["items"]) == 2
    assert {i["pattern_state"] for i in listing["items"]} == {"on", "off"}
    img = client.get("/api/stereo/pairs/scene/scene_web/left_on.png?w=300")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    saved_png = cv2.imread(str(stereo.pairs_root / "sessions" / "scene_web" / "left_on.png"), cv2.IMREAD_UNCHANGED)
    assert saved_png.shape[:2] == (720, 960)  # 시험 카메라의 원본 해상도 그대로 (축소 없음)
    for bad in ({"scene_id": "../x"}, {"scene_id": ""}, {"pattern_state": "maybe"}, {"kind": "x"},
                {"working_distance_mm": 5}):
        assert client.post("/api/stereo/pairs/capture", json={**body, **bad}).status_code == 400, bad
    assert client.get("/api/stereo/pairs/scene/scene_web/..%2Fcapture.yaml").status_code in (400, 404)
    assert client.get("/api/stereo/pairs/scene/scene_web/left_off_x.png").status_code == 404
    assert 'id="rawCapture"' in client.get("/").text
