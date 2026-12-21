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


def test_multicamera_all_fail_raises():
    """한 대도 못 열면 이유를 모아 예외."""
    dev = dict(practice_devices(1)[0], profile="없는프로파일")
    with pytest.raises(CameraError, match="하나도"):
        MultiCamera([dev]).open()


@pytest.fixture
def multi_client(tmp_path):
    """가상 카메라 모드 웹 앱 (모노는 자동 연결하지 않음, 멀티 뷰는 빠르게)."""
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
    """3대 → 4칸 격자, 스트림, 칸 설정, 배치 바꾸기, 스냅샷, 연결 끊기."""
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
    """모노와 멀티 뷰가 카메라를 동시에 쥐지 않도록 확인(409) 후 전환하는지."""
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
