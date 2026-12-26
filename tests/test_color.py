"""컬러 카메라(BayerRG8 등) 지원 테스트: 영상은 컬러 그대로, 판정만 내부에서 흑백.

    .venv\\Scripts\\python -m pytest -q tests/test_color.py
"""
import copy
import shutil
import time
import types

import cv2
import numpy as np
import pytest
import yaml

from core import FakeCamera, ProfileError, load_board, load_calibration_config, load_profile
from core.camera import Camera
from core.fake import render_board_view
from core.fake_stereo import FakeStereoRig
from core.profile import CONFIG_DIR, is_color_format, validate_profile
from core.rig import load_rig
from calib.capture_policy import GuidedSession
from calib.patterns import detect_checkerboard, sharpness, to_gray


def small_color_profile():
    """시험용 작은 컬러 프로파일 (aca2500 화각 유지, 해상도 절반, BayerRG8).

    반환:
        BayerRG8, 1296x972 로 바꾼 프로파일 복사본 (CameraProfile).
    """
    prof = copy.deepcopy(load_profile())
    prof.sensor.width, prof.sensor.height, prof.sensor.pixel_size_um = 1296, 972, 4.4
    prof.acquisition.pixel_format = "BayerRG8"
    return prof


def is_colorful(img: np.ndarray) -> bool:
    """3채널이고 채널끼리 평균이 확실히 다른지 (흑백을 3채널로 복사한 것이 아닌지).

    인자:
        img: 검사할 영상.

    반환:
        컬러로 보이면 True, 흑백이거나 채널이 모두 비슷하면 False.
    """
    if img.ndim != 3 or img.shape[2] != 3:
        return False
    m = img.reshape(-1, 3).mean(axis=0)
    return abs(m[0] - m[2]) > 5


def wait_for(fn, timeout=30.0):
    """fn() 이 참이 될 때까지 기다린다.

    인자:
        fn: 인자 없이 부르는 조건 함수.
        timeout: 최대 대기 시간 (초). 지나면 TimeoutError.
    """
    t0 = time.time()
    while time.time() - t0 < timeout:
        if fn():
            return
        time.sleep(0.05)
    raise TimeoutError


def test_color_formats_and_product_profile():
    """컬러 포맷이 허용되고, 제품용 컬러 프로파일은 BayerRG8, 이상한 포맷은 거절되는지."""
    gc = load_profile("a2a2048-37gcbas")
    assert gc.acquisition.pixel_format == "BayerRG8" and gc.is_color
    assert not load_profile("a2a2048-37gmbas").is_color
    assert not load_profile("aca2500-14gm").is_color
    assert is_color_format("BGR8") and not is_color_format("Mono12")
    bad = copy.deepcopy(gc)
    bad.acquisition.pixel_format = "YUV422"
    with pytest.raises(ProfileError):
        validate_profile(bad)


def test_fake_color_camera_gives_bgr_and_detects():
    """컬러 프로파일이면 가짜 카메라가 (H, W, 3) 컬러를 주고, 코너 검출·선명도는 흑백 결과와 같은지."""
    prof = small_color_profile()
    board = load_board()
    with FakeCamera(prof, board=board, seed=4) as cam:
        img = cam.grab()
    assert img.shape == (972, 1296, 3) and img.dtype == np.uint8 and is_colorful(img)
    det_c = detect_checkerboard(img, board)
    det_g = detect_checkerboard(to_gray(img), board)
    assert det_c is not None and np.allclose(det_c.corners, det_g.corners)
    assert sharpness(img, det_c) == pytest.approx(sharpness(to_gray(img), det_g))


def test_guided_capture_keeps_color(tmp_path):
    """가이드 자동 촬영이 컬러 프레임을 판정하고, 저장 사진도 컬러 그대로인지.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    prof, board, cfg = small_color_profile(), load_board(), load_calibration_config()
    s = GuidedSession(prof, board, cfg, tmp_path)
    t = s.current
    img = render_board_view(board, s.K, t.rvec, t.tvec, prof.image_size, noise=0, color=True)
    st = None
    for i in range(cfg["capture"]["still_frames"] + 3):
        st = s.feed(img, now=i)
        if st.captured:
            break
    assert st.captured, st.hints
    saved = cv2.imread(str(tmp_path / st.captured), cv2.IMREAD_UNCHANGED)
    assert saved.shape == img.shape and is_colorful(saved)


def test_camera_converts_color_with_pylon_converter(monkeypatch):
    """실제 카메라 경로: 컬러 포맷이면 pylon 변환기(BGR8)를 거치고, 흑백 포맷이면 그대로인지 (pylon 흉내).

    인자:
        monkeypatch: 테스트 동안만 함수·설정을 바꾸는 도구 (pytest).
    """
    calls = []

    class FakeConverter:
        """pylon.ImageFormatConverter 흉내: Convert 하면 BGR 3채널을 돌려준다."""
        OutputPixelFormat = None
        OutputBitAlignment = None

        def Convert(self, res):  # noqa: N802
            """변환 호출을 기록하고 (H, W, 3) 이미지를 돌려준다.

            인자:
                res: pylon 촬영 결과 흉내 (GetArray 로 원본 배열을 준다).

            반환:
                GetArray 로 BGR 배열을 주는 객체.
            """
            calls.append(self.OutputPixelFormat)
            bgr = np.dstack([res.GetArray()] * 3)
            return types.SimpleNamespace(GetArray=lambda: bgr)

    fake_pylon = types.SimpleNamespace(ImageFormatConverter=FakeConverter, PixelType_BGR8packed="BGR8packed",
                                       OutputBitAlignment_MsbAligned="msb")
    monkeypatch.setattr("core.camera._pylon", lambda: (fake_pylon, None))
    raw = np.arange(12, dtype=np.uint8).reshape(3, 4)
    res = types.SimpleNamespace(GetArray=lambda: raw)
    cam = Camera(small_color_profile())
    out = cam._to_array(res)
    assert out.shape == (3, 4, 3) and calls == ["BGR8packed"]
    cam._to_array(res)
    assert len(calls) == 2 and cam._conv is not None   # 변환기는 한 번만 만들어 재사용
    mono = Camera(load_profile())
    assert mono._to_array(res).shape == (3, 4)


def test_web_preview_is_color(tmp_path):
    """웹 미리보기(JPEG)가 컬러로 나오는지.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    from fastapi.testclient import TestClient
    from app.server import create_app
    from app.service import CalibService

    svc = CalibService(fake=True, data_root=tmp_path / "data", stream_width=640, fake_speed=0.6)
    _open = svc._open_camera

    def open_color(dev, profile=None):
        """작은 컬러 프로파일로 연다.

        인자:
            dev: 열 장치 정보 (dict).
            profile: 원래 함수와 모양을 맞추기 위한 값 (쓰지 않는다).
        """
        _open(dev, profile=small_color_profile())
    svc._open_camera = open_color
    with TestClient(create_app(svc)) as c:
        wait_for(lambda: svc.latest_raw() is not None)
        assert svc.latest_raw().ndim == 3
        r = c.get("/api/frame.jpg")
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        assert is_colorful(img)


def test_stereo_color_pair(tmp_path):
    """컬러 리그면 가짜 스테레오 리그가 두 화면 모두 컬러 쌍을 주고 보드가 검출되는지.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    d = tmp_path / "config"
    shutil.copytree(CONFIG_DIR, d)
    (d / "cameras" / "test_color.yaml").write_text(yaml.safe_dump({
        "camera": {"model": "TestCam", "interface": "GigE"},
        "sensor": {"width": 960, "height": 720, "pixel_size_um": 5.86, "shutter": "global"},
        "lens": {"focal_length_mm": 8.0}, "acquisition": {"frame_rate": 30.0, "pixel_format": "BayerRG8"}}),
        encoding="utf-8")
    (d / "rigs" / "test_color_rig.yaml").write_text(yaml.safe_dump({
        "rig": {"name": "test_color_rig",
                "cameras": [{"role": "left", "profile": "test_color", "serial": "L-1"},
                            {"role": "right", "profile": "test_color", "serial": "R-1"}],
                "nominal_baseline_mm": 150, "nominal_toe_in_deg": 4, "working_range_mm": [700, 1100]},
        "sync": {"mode": "software", "max_pair_dt_ms": 30}}), encoding="utf-8")
    rig, board = load_rig("test_color_rig", d), load_board(None, d)
    with FakeStereoRig(rig, board, d, seed=5) as fake:
        p = fake.grab_pair()
    assert is_colorful(p.left) and is_colorful(p.right)
    assert detect_checkerboard(p.left, board) is not None
    assert detect_checkerboard(p.right, board) is not None
