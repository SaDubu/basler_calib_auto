"""멀티 뷰(카메라 최대 8대 격자) 검증: 칸 배치, 카메라 묶음, 모드 전환, 웹 API (가상 카메라)."""
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.grid import GridComposer, TileLabel, grid_cells, grid_layout
from app.multiview_service import MultiViewService
from app.server import create_app
from app.service import CalibService
from core import (CameraBase, CameraError, FakeCamera, MultiCamera, discover_cameras,
                  find_device, load_board, load_profile, practice_devices)


def test_grid_cells_and_layout():
    """카메라 수 → 칸 수 (3대 → 4칸 등)와 칸 수 → 가로x세로."""
    assert [grid_cells(n) for n in range(1, 9)] == [1, 2, 4, 4, 6, 6, 8, 8]
    assert grid_layout(1) == (1, 1) and grid_layout(2) == (2, 1)
    assert grid_layout(4) == (2, 2) and grid_layout(6) == (3, 2) and grid_layout(8) == (4, 2)
    with pytest.raises(ValueError):
        grid_cells(9)
    with pytest.raises(ValueError):
        grid_cells(0)
    with pytest.raises(ValueError):
        grid_layout(3)


def test_composer_size_and_tile_cache():
    """합친 화면 크기, 흑백·컬러 섞기, 같은 프레임 번호면 다시 축소하지 않는지."""
    comp = GridComposer(width=800)
    gray = np.full((480, 640), 200, np.uint8)
    color = np.zeros((300, 400, 3), np.uint8)
    frames = [(1, gray), (1, color), (0, None)]
    labels = [TileLabel("1"), TileLabel("2"), TileLabel("3", error="끊김")]
    vis = comp.compose(frames, labels)
    W, H = comp.canvas_size(4)
    assert vis.shape == (H, W, 3) and W <= 800
    tile = comp._cache[0][2]
    comp.compose(frames, labels)
    assert comp._cache[0][2] is tile            # 같은 번호 → 캐시 그대로
    comp.compose([(2, gray), (1, color), (0, None)], labels)
    assert comp._cache[0][2] is not tile        # 새 번호 → 다시 축소
    one = comp.compose(frames, labels, order=[1])   # 한 칸 크게 보기
    assert one.shape[:2] == comp.canvas_size(1)[::-1]


def test_camera_classes_share_base():
    """실제·가상 카메라가 같은 부모(CameraBase)를 쓰고, 가상 카메라 프레임 속도를 바꿀 수 있는지."""
    from core import Camera
    assert issubclass(Camera, CameraBase) and issubclass(FakeCamera, CameraBase)
    prof = load_profile()
    cam = FakeCamera(prof, board=load_board())
    cam.set_frame_rate(3.0)
    assert cam.profile.acquisition.frame_rate == 3.0
    with cam:
        cam.start_stream()
        img = cam.grab(3000)       # 스트림 중이면 새 프레임을 기다려서 받는다
        assert img is not None and cam.is_streaming
        fid, _ = cam.latest_frame()
        assert fid >= 1
    assert not cam.is_streaming


def test_practice_devices_up_to_eight():
    """연습 모드 가상 카메라 8대 목록과 ID 로 찾기."""
    devs = discover_cameras(include_pylon=False, practice_count=8)["devices"]
    assert [d["serial"] for d in devs] == [f"FAKE-{i:04d}" for i in range(1, 9)]
    assert find_device("placeholder:FAKE-0005", include_pylon=False)["serial"] == "FAKE-0005"
    # 기본(모노)은 예전처럼 1대
    assert len(discover_cameras(include_pylon=False)["devices"]) == 1


def test_multicamera_limits_and_partial_failure():
    """최대 8대·중복 금지, 한 대가 열리지 않아도 나머지는 열리는지, 프레임 속도 상한."""
    devs = practice_devices(8)
    with pytest.raises(CameraError):
        MultiCamera(devs + [dict(devs[0], id="placeholder:X9")])
    with pytest.raises(CameraError):
        MultiCamera([devs[0], devs[0]])
    with pytest.raises(CameraError):
        MultiCamera([])
    bad = dict(devs[2], profile="없는프로파일")
    group = MultiCamera([devs[0], devs[1], bad], max_fps=4)
    try:
        group.open()
        assert [s.ok for s in group.slots] == [True, True, False]
        assert "없는프로파일" in group.slots[2].error
        assert group.slots[0].profile.acquisition.frame_rate <= 4
        group.start_stream()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and min(group.frame_counts().values()) < 2:
            time.sleep(0.05)
        assert set(group.frame_counts()) == {"0", "1"}
        assert min(group.frame_counts().values()) >= 2
        # 칸 하나만 노출 변경 (다른 칸 프로파일은 그대로)
        group.set_exposure(1, 1234)
        assert group.slots[1].profile.acquisition.exposure_us == 1234
        assert group.slots[0].profile.acquisition.exposure_us != 1234
        with pytest.raises(CameraError):
            group.set_gain(2, 1.0)     # 열리지 않은 칸
        # 끊김 처리: 스트림 오류가 난 칸은 닫히고 오류가 남는다
        group.slots[0].cam.stream_error = "케이블 빠짐"
        assert group.check_lost() == [0]
        assert not group.slots[0].ok and group.slots[0].error == "케이블 빠짐"
        # 다시 열면 스트림까지 이어서 시작
        assert group.open_slot(0).ok and group.slots[0].cam.is_streaming
    finally:
        group.close()


def test_value_for_count_table():
    """카메라 수에 맞는 GigE 패킷 간 지연을 고르고, 없으면 더 작은 수의 값을 쓴다."""
    from core.multi import value_for_count
    table = {"1": 0, "2": 1500, 4: 4500}
    assert value_for_count(None, 4) is None
    assert value_for_count(table, 1) == 0
    assert value_for_count(table, 3) == 1500
    assert value_for_count(table, 8) == 4500
    assert value_for_count({2: 1500}, 1) is None


def test_multicamera_applies_value_for_count(monkeypatch):
    """묶음 카메라 수에 맞는 패킷 간 지연이 열리는 모든 칸에 걸린다.

    인자:
        monkeypatch: 테스트 동안만 함수·설정을 바꾸는 도구 (pytest).
    """
    applied: list[int] = []
    monkeypatch.setattr(FakeCamera, "set_inter_packet_delay", lambda self, t: applied.append(t), raising=False)
    group = MultiCamera(practice_devices(4), inter_packet_delay={1: 0, 2: 1500, 4: 4500})
    try:
        group.open()
        assert group.shared_delay == 4500
        assert applied == [4500] * 4
    finally:
        group.close()


def test_multiview_fps_limit_by_count():
    """카메라 수별 프레임 속도 상한과 max_fps 중 작은 값을 쓴다."""
    svc = MultiViewService(fake=True, max_fps=10)
    svc.max_fps_by_count = {1: 14, 2: 10, 4: 5}
    assert svc.fps_limit_for(1) == 10
    assert svc.fps_limit_for(4) == 5
    assert svc.fps_limit_for(8) == 5
    svc.max_fps, svc.max_fps_by_count = None, None
    assert svc.fps_limit_for(4) is None


def test_multicamera_all_fail_raises():
    """한 대도 못 열면 이유를 모아 예외."""
    dev = dict(practice_devices(1)[0], profile="없는프로파일")
    with pytest.raises(CameraError, match="하나도"):
        MultiCamera([dev]).open()


@pytest.fixture
def multi_client(tmp_path):
    """가상 카메라 모드 웹 앱 (모노는 자동 연결하지 않음, 멀티 뷰는 빠르게).

    인자:
        tmp_path: 데이터를 저장할 임시 폴더 (pytest).

    반환:
        (TestClient, MultiViewService) 를 내놓고, 테스트가 끝나면 서버를 닫는다 (yield).
    """
    mono = CalibService(fake=True, data_root=tmp_path, auto_connect=False)
    multi = MultiViewService(fake=True, stream_width=640, max_fps=5, preview_fps=20)
    with TestClient(create_app(mono, multiview_service=multi)) as client:
        yield client, multi


def wait_multi(client, predicate, seconds=20):
    """조건에 맞는 멀티 뷰 상태를 기다린다.

    인자:
        client: TestClient.
        predicate: 상태 dict → bool.
        seconds: 최대 대기 (초).

    반환:
        상태 dict.
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        st = client.get("/api/multi/status").json()
        if predicate(st):
            return st
        time.sleep(0.1)
    pytest.fail(str(st))


def test_multiview_web_flow(multi_client):
    """3대 → 4칸 격자, 스트림, 칸 설정, 배치 바꾸기, 스냅샷, 연결 끊기.

    인자:
        multi_client: (TestClient, MultiViewService).
    """
    client, multi = multi_client
    assert 'data-tab="multi"' in client.get("/").text
    devs = client.get("/api/multi/devices").json()
    assert devs["max_cameras"] == 8 and len(devs["devices"]) == 8
    ids = [d["id"] for d in devs["devices"]]

    r = client.post("/api/multi/connect", json={"device_ids": ids[:3]})
    assert r.status_code == 200, r.text
    st = r.json()
    assert st["connected"] and st["cells"] == 4 and (st["cols"], st["rows"]) == (2, 2)
    st = wait_multi(client, lambda s: all(sl["fps"] > 0 for sl in s["slots"]))
    assert [sl["serial"] for sl in st["slots"]] == ["FAKE-0001", "FAKE-0002", "FAKE-0003"]

    jpg = client.get("/api/multi/frame.jpg")
    assert jpg.status_code == 200
    img = cv2.imdecode(np.frombuffer(jpg.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == multi.composer.canvas_size(4)[0]
    with client.stream("GET", "/api/multi/stream.mjpg?max_frames=2") as s:
        assert b"image/jpeg" in b"".join(s.iter_bytes())

    # 칸 설정: 노출·게인, 범위 오류
    assert client.post("/api/multi/cameras/1", json={"exposure_us": 2500, "gain_db": 3}).status_code == 200
    sl = client.get("/api/multi/status").json()["slots"][1]
    assert sl["exposure_us"] == 2500 and sl["gain_db"] == 3
    assert client.post("/api/multi/cameras/1", json={"gain_db": 99}).status_code == 400
    assert client.post("/api/multi/cameras/7", json={"gain_db": 1}).status_code == 400
    # 칸 프로파일 바꿔 다시 열기
    r = client.post("/api/multi/cameras/2/reopen", json={"profile": "a2a2048-37gcbas"})
    assert r.status_code == 200 and r.json()["slots"][2]["profile"] == "a2a2048-37gcbas"
    assert client.post("/api/multi/cameras/2/reopen", json={"profile": "없음"}).status_code == 400

    # 배치: 3대는 2칸에 못 넣음, 8칸 가능, 한 칸 크게 보기
    assert client.post("/api/multi/view", json={"layout": 2}).status_code == 400
    assert client.post("/api/multi/view", json={"layout": 8}).json()["cells"] == 8
    st = client.post("/api/multi/view", json={"layout": 8, "focus": 1, "selected": 1}).json()
    assert st["cells"] == 1 and st["focus"] == 1 and st["selected"] == 1
    st = client.post("/api/multi/view", json={"layout": 0, "focus": -1}).json()
    assert st["cells"] == 4 and st["focus"] is None

    snap = client.get("/api/multi/cameras/0/frame.jpg?w=320")
    assert snap.status_code == 200
    assert cv2.imdecode(np.frombuffer(snap.content, np.uint8), cv2.IMREAD_COLOR).shape[1] == 320

    # 8대 모두 → 8칸, 9대는 거부
    st = client.post("/api/multi/connect", json={"device_ids": ids}).json()
    assert st["cells"] == 8 and len(st["slots"]) == 8
    r = client.post("/api/multi/connect", json={"device_ids": ids + ["placeholder:FAKE-0009"]})
    assert r.status_code == 400 and "최대 8" in r.json()["detail"]
    assert client.post("/api/multi/connect", json={"device_ids": []}).status_code == 400

    st = client.post("/api/multi/disconnect").json()
    assert not st["connected"] and not multi.owns_devices()


def test_multiview_mode_switch(multi_client):
    """모노와 멀티 뷰가 카메라를 동시에 쥐지 않도록 확인(409) 후 전환하는지.

    인자:
        multi_client: (TestClient, MultiViewService).
    """
    client, multi = multi_client
    mono_dev = client.get("/api/camera/devices").json()["devices"][0]["id"]
    assert client.post("/api/camera/connect", json={"device_id": mono_dev}).status_code == 200
    ids = [d["id"] for d in client.get("/api/multi/devices").json()["devices"]][:2]
    r = client.post("/api/multi/connect", json={"device_ids": ids})
    assert r.status_code == 409 and "모노" in r.json()["detail"]
    assert client.post("/api/multi/connect", json={"device_ids": ids, "force": True}).status_code == 200
    assert not client.get("/api/camera/info").json().get("connected")
    r = client.post("/api/camera/connect", json={"device_id": mono_dev})
    assert r.status_code == 409 and "멀티 뷰" in r.json()["detail"]
    assert client.post("/api/camera/connect", json={"device_id": mono_dev, "force": True}).status_code == 200
    assert not multi.owns_devices()


def test_multicamera_per_slot_run_control():
    """칸마다 따로: 정지, 주기 촬영(시작 지연), 수동 한 장, 연속 fps, 잘못된 값 거부."""
    from core import RunSettings
    group = MultiCamera(practice_devices(4), max_fps=10,
                        fake_kwargs_for=lambda i, d: {"board": load_board(), "seed": i})
    with group:
        group.start_stream()
        group.stop_slot(0)                                                     # 1번만 정지
        group.configure_slot(1, RunSettings(mode="interval", interval_s=0.2, delay_s=0.6))
        group.configure_slot(2, RunSettings(mode="manual"))
        group.configure_slot(3, RunSettings(mode="continuous", fps=4))
        assert [group.run_status(i).state for i in range(4)] == ["stopped", "waiting", "running", "running"]
        assert group.slots[3].profile.acquisition.frame_rate == 4
        with pytest.raises(CameraError):
            group.trigger_slot(1)                                              # 시작 지연 중
        with pytest.raises(CameraError):
            group.trigger_slot(3)                                              # 연속 모드
        time.sleep(0.4)
        assert group.run_status(1).triggers == 0                                    # 아직 시작 전
        before = [s.latest_frame()[0] for s in group.slots]
        time.sleep(0.9)
        assert group.run_status(1).state == "running" and 3 <= group.run_status(1).triggers <= 6
        assert group.slots[2].latest_frame()[0] == before[2]                   # 수동: 누르기 전엔 그대로
        group.trigger_slot(2)
        time.sleep(0.3)
        after = [s.latest_frame()[0] for s in group.slots]
        assert after[0] == before[0]                                           # 정지한 칸은 그대로
        assert after[2] == before[2] + 1                                       # 한 장만
        assert after[3] > before[3]                                            # 연속은 계속
        group.start_slot(0)
        time.sleep(0.4)
        assert group.slots[0].latest_frame()[0] > before[0]
        for bad in (RunSettings(mode="what"), RunSettings(mode="interval", interval_s=0.001),
                    RunSettings(mode="continuous", autosave=True), RunSettings(fps=500),
                    RunSettings(mode="hardware", line="Line9"), RunSettings(delay_s=-1)):
            with pytest.raises(CameraError):
                group.configure_slot(0, bad)
        assert group.slots[0].run.mode == "continuous"                         # 실패하면 그대로


def test_multiview_run_api_and_autosave(tmp_path):
    """웹 API 로 칸별 실행 방식·실행/정지·한 장 찍기, 찍힐 때마다 데이터셋에 자동 저장.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    from app.annotate_service import AnnotationService
    mono = CalibService(fake=True, data_root=tmp_path, auto_connect=False)
    multi = MultiViewService(fake=True, stream_width=640, max_fps=5, preview_fps=20)
    ann = AnnotationService(dataset_dir=tmp_path / "ds")
    with TestClient(create_app(mono, multiview_service=multi, annotation_service=ann)) as client:
        ids = [d["id"] for d in practice_devices(2)]
        st = client.post("/api/multi/connect", json={"device_ids": ids}).json()
        assert [s["state"] for s in st["slots"]] == ["running", "running"]
        assert len(st["tiles"]) == 2 and st["run_modes"]["interval"]["label"] == "주기 촬영"
        assert [s["can_trigger"] for s in st["slots"]] == [False, False]
        assert 0 <= st["tiles"][1]["x"] < 1 and st["tiles"][1]["w"] < 0.5
        r = client.post("/api/multi/cameras/1/run", json={"mode": "manual", "autosave": True, "delay_s": 0})
        assert r.status_code == 200 and r.json()["slots"][1]["run"]["mode"] == "manual"
        assert r.json()["slots"][1]["can_trigger"] and r.json()["slots"][1]["run_text"].startswith("수동")
        assert client.post("/api/multi/cameras/0/trigger").status_code == 400       # 연속 모드
        assert client.post("/api/multi/cameras/0/run", json={"mode": "continuous", "autosave": True}).status_code == 400
        for _ in range(2):
            assert client.post("/api/multi/cameras/1/trigger").status_code == 200
            time.sleep(0.4)
        st = wait_multi(client, lambda s: s["slots"][1]["autosave_saved"] >= 2)
        assert st["slots"][1]["triggers"] == 2
        items = client.get("/api/annotate/items").json()["items"]
        assert len(items) == 2 and all(i["camera"] == "FAKE-0002" for i in items)
        cap = ann.dataset.load(items[0]["id"]).capture
        assert cap["run_mode"] == "manual" and cap["note"] == "자동 저장"
        st = client.post("/api/multi/cameras/0/stop").json()
        assert st["slots"][0]["state"] == "stopped" and st["slots"][1]["state"] == "running"
        st = client.post("/api/multi/stop", json={}).json()
        assert all(s["state"] == "stopped" for s in st["slots"])
        assert client.post("/api/multi/cameras/1/trigger").status_code == 400       # 정지 중
        st = client.post("/api/multi/start", json={"indexes": [0]}).json()
        assert [s["state"] for s in st["slots"]] == ["running", "stopped"]
        assert client.post("/api/multi/cameras/5/start").status_code == 400


def test_run_modes_strategy():
    """실행 방식 클래스: 등록, 화면용 정보, 주기 계산(밀린 주기 건너뛰기), 새 방식 추가 시 설정 검사."""
    from core import RUN_MODE_TYPES, RunSettings, get_mode
    from core.run_modes import RunMode, register_mode
    assert list(RUN_MODE_TYPES) == ["continuous", "interval", "manual", "hardware"]
    assert get_mode("manual").to_dict() == {"label": "수동 (한 장씩)", "fields": [], "can_trigger": True,
                                            "allows_autosave": True}
    iv, rs = get_mode("interval"), RunSettings(mode="interval", interval_s=2.0)
    assert iv.first_trigger(10.0, rs) == 10.0
    assert iv.next_trigger(10.0, 10.5, rs) == 12.0                              # 제때
    assert iv.next_trigger(10.0, 15.0, rs) == 17.0                              # 밀린 주기는 건너뜀
    assert get_mode("continuous").first_trigger(0, rs) is None
    with pytest.raises(CameraError):
        get_mode("nope")
    assert RunSettings().updated(mode="manual", delay_s=1).mode == "manual"
    with pytest.raises(CameraError):
        RunSettings().updated(bogus=1)

    @register_mode
    class BurstMode(RunMode):
        """시험용 방식: 소프트웨어 트리거, 자동 저장 불가."""
        key, label = "test_burst", "시험"
        allows_autosave = False

        def apply(self, cam, settings, fps_caps):
            """소프트웨어 트리거.

            인자:
                cam: 설정을 적용할 카메라.
                settings: 칸의 실행 방식 값 (쓰지 않는다).
                fps_caps: 프레임 속도 상한 목록 (쓰지 않는다).
            """
            cam.set_trigger("Software")

    try:
        assert RunSettings(mode="test_burst").validate().mode == "test_burst"
        with pytest.raises(CameraError):
            RunSettings(mode="test_burst", autosave=True).validate()
    finally:
        RUN_MODE_TYPES.pop("test_burst")
