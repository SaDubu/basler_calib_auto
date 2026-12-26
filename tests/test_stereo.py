"""스테레오 기능을 카메라 없이 가짜 스테레오 리그(정답 R, T 를 앎)로 검증한다.

    .venv\\Scripts\\python -m pytest -q tests/test_stereo.py
"""
import os
import shutil
import stat
import time

import cv2
import numpy as np
import pytest
import yaml

from core.errors import CameraError
from core import ProfileError, load_board, load_calibration_config
from core.fake_stereo import FakeStereoRig
from core.profile import CONFIG_DIR
from core.rig import load_rig
from core.sync import FramePairer, configure_sync, make_trigger_fn
from calib import ResultIntegrityError, list_results, set_active_result, verify_result
from calib.evaluate import select_outliers
from calib.guide import generate_targets, transform_target
from calib.patterns import detect_checkerboard
from calib.simulate import SimulatedHand
from calib.stereo import (align_right_corners, rectify, rectified_row_errors, run_stereo_calibration,
                          split_holdout)
from calib.stereo_io import load_stereo_result, save_stereo_result
from calib.stereo_session import StereoSession

TEST_RIG = {
    "rig": {"name": "test_rig",
            "cameras": [{"role": "left", "profile": "test_small", "serial": "L-001"},
                        {"role": "right", "profile": "test_small", "serial": "R-001"}],
            "nominal_baseline_mm": 150, "nominal_toe_in_deg": 4, "working_range_mm": [700, 1100]},
    "sync": {"mode": "software", "max_pair_dt_ms": 30},
}


@pytest.fixture(scope="module")
def cfgdir(tmp_path_factory):
    """설정 폴더 복사본 + 시험용 작은 카메라(960x720, 8 mm) + 시험용 리그 (속도를 위해 해상도를 줄임).

    인자:
        tmp_path_factory: 임시 폴더를 만드는 도구 (pytest).

    반환:
        시험용 카메라와 리그를 추가한 설정 폴더 경로.
    """
    d = tmp_path_factory.mktemp("cfg") / "config"
    shutil.copytree(CONFIG_DIR, d)
    (d / "cameras" / "test_small.yaml").write_text(yaml.safe_dump({
        "camera": {"model": "TestCam", "interface": "GigE"},
        "sensor": {"width": 960, "height": 720, "pixel_size_um": 5.86, "shutter": "global"},
        "lens": {"focal_length_mm": 8.0}, "acquisition": {"frame_rate": 30.0}}), encoding="utf-8")
    (d / "rigs" / "test_rig.yaml").write_text(yaml.safe_dump(TEST_RIG), encoding="utf-8")
    return d


@pytest.fixture(scope="module")
def env(cfgdir):
    """(리그, 보드, 기준값).

    인자:
        cfgdir: 시험용 설정 폴더.

    반환:
        (리그 설정 RigProfile, 보드 BoardSpec, 촬영·계산 기준값 dict).
    """
    return load_rig("test_rig", cfgdir), load_board(None, cfgdir), load_calibration_config(cfgdir)


@pytest.fixture(scope="module")
def dataset(cfgdir, env):
    """가짜 리그로 만든 쌍들의 코너 (오른쪽 순서는 왼쪽에 맞춤) + 정답.

    인자:
        cfgdir: 시험용 설정 폴더.
        env: (리그, 보드, 기준값).

    반환:
        (정답을 아는 가짜 리그, 왼쪽 코너 목록, 오른쪽 코너 목록, 쌍 이름 목록). 각각 18쌍.
    """
    rig, board, _ = env
    fake = FakeStereoRig(rig, board, cfgdir, seed=3)
    K_l, K_r = (rig.camera_profile(r, cfgdir).approx_camera_matrix() for r in ("left", "right"))
    R0, T0 = rig.nominal_extrinsics()
    cl, cr, names = [], [], []
    with fake:
        while len(names) < 18:
            p = fake.grab_pair()
            dl = detect_checkerboard(p.left, board, accurate=True)
            dr = detect_checkerboard(p.right, board, accurate=True)
            if dl is None or dr is None:
                continue
            c, _, _ = align_right_corners(dr.corners, dl.corners, board, K_l, K_r, R0, T0)
            cl.append(dl.corners)
            cr.append(c)
            names.append(f"pair_{len(names):03d}")
    return fake, cl, cr, names


# ---------------------------------------------------------------- 설정
def test_rig_config_and_nominal_extrinsics(env):
    """리그 설정을 읽고, 설계값 외부 파라미터가 '오른쪽 카메라가 +x 쪽, 안쪽으로 모음'과 맞는지.

    인자:
        env: (리그, 보드, 기준값).
    """
    rig, _, _ = env
    R, T = rig.nominal_extrinsics()
    assert rig.left.serial == "L-001" and rig.right.serial == "R-001"
    assert T[0] < 0                                       # 왼쪽 카메라 원점은 오른쪽 카메라에서 -x 쪽
    assert np.linalg.norm(T) == pytest.approx(150, abs=1e-6)
    ang = np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))
    assert ang == pytest.approx(8.0, abs=1e-6)            # 두 카메라 toe-in 합


def test_rig_config_errors(cfgdir):
    """시리얼 중복, 오른쪽 누락, 잘못된 동기 방식은 읽을 때 오류.

    인자:
        cfgdir: 시험용 카메라와 리그를 추가한 설정 폴더.
    """
    bad = yaml.safe_load(yaml.safe_dump(TEST_RIG))
    bad["rig"]["cameras"][1]["serial"] = "L-001"
    bad["sync"]["mode"] = "magic"
    (cfgdir / "rigs" / "bad.yaml").write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ProfileError) as e:
        load_rig("bad", cfgdir)
    assert "시리얼" in str(e.value) and "sync.mode" in str(e.value)
    bad["rig"]["cameras"] = bad["rig"]["cameras"][:1]
    (cfgdir / "rigs" / "bad.yaml").write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ProfileError, match="right"):
        load_rig("bad", cfgdir)
    (cfgdir / "rigs" / "bad.yaml").unlink()


def test_product_rig_config_loads():
    """제품 리그 설정(mavs_lite)과 컬러 카메라 프로파일이 읽힌다."""
    rig = load_rig("mavs_lite")
    assert rig.sync.mode == "software" and rig.left.profile == "a2a2048-37gcbas"
    prof = rig.camera_profile("left")
    assert prof.image_size == (2048, 1536)
    assert np.linalg.norm(rig.nominal_extrinsics()[1]) == pytest.approx(387)


# ---------------------------------------------------------------- 동기화
def test_frame_pairer():
    """같은 프레임은 두 번 짝짓지 않고, 시각 차가 크면 오래된 쪽을 버린다."""
    img = np.zeros((4, 4), np.uint8)
    p = FramePairer(5.0)
    assert p.offer((0, None, 0, 0), (1, img, 0, 0)) is None
    a = p.offer((1, img, 1_000_000, 0), (1, img, 3_000_000, 0))      # 2 ms 차 → 짝
    assert a is not None and a.dt_ms == pytest.approx(2.0)
    assert p.offer((1, img, 1_000_000, 0), (1, img, 3_000_000, 0)) is None   # 같은 프레임
    assert p.offer((2, img, 10_000_000, 0), (2, img, 30_000_000, 0)) is None  # 20 ms 차 → 왼쪽 버림
    assert p.last_rejected_dt_ms == 20
    assert p.offer((2, img, 10_000_000, 0), (2, img, 30_000_000, 0)) is None
    b = p.offer((3, img, 29_000_000, 0), (2, img, 30_000_000, 0))    # 새 왼쪽과 기다리던 오른쪽
    assert b is not None and p.stats() == {"pairs": 2, "rejected": 1, "max_dt_ms": 5.0}


class _RecCam:
    """트리거 설정 호출을 기록하는 가짜 카메라."""
    def __init__(self):
        """호출 기록을 비운다."""
        self.calls = []

    def __getattr__(self, name):
        """어떤 메서드든 (이름, 인자) 를 기록하는 함수를 돌려준다.

        인자:
            name: 메서드 이름.

        반환:
            기록 함수.
        """
        return lambda *a: self.calls.append((name, a))


def test_configure_sync_hardware_and_action(env):
    """hardware: 주 카메라 소프트웨어 트리거 + 출력선, 보조 카메라 입력선 트리거. action: 둘 다 Action1.

    인자:
        env: (리그, 보드, 기준값).
    """
    rig, _, _ = env
    sync = rig.sync
    sync.mode = "hardware"
    left, right = _RecCam(), _RecCam()
    configure_sync(left, right, sync)
    assert ("set_trigger", ("Software",)) in left.calls
    assert ("set_output_line", ("Line2", "ExposureActive")) in left.calls
    assert right.calls[0][0] == "set_trigger" and right.calls[0][1][0] == "Line1"
    assert make_trigger_fn(left, right, sync) is not None
    sync.mode = "action"
    left, right = _RecCam(), _RecCam()
    configure_sync(left, right, sync)
    assert ("set_trigger", ("Action1",)) in left.calls and ("set_trigger", ("Action1",)) in right.calls
    sync.mode = "software"
    assert make_trigger_fn(left, right, sync) is None


def test_software_trigger_pair(cfgdir):
    """좌우 각 카메라가 한 번씩 촬영하고, 설정을 읽어 확인할 수 없으면 중단한다.

    인자:
        cfgdir: 시험용 카메라와 리그를 추가한 설정 폴더.
    """
    sync = load_rig("test_rig", cfgdir).sync
    sync.mode = "software_trigger"
    left, right = _RecCam(), _RecCam()
    nodes = {"TriggerSelector": "FrameStart", "TriggerMode": "On", "TriggerSource": "Software"}
    left.get = right.get = nodes.get
    configure_sync(left, right, sync)
    fire = make_trigger_fn(left, right, sync)
    fire()
    fire()
    for cam in (left, right):
        assert cam.calls == [("set_trigger", ("Software",)), ("software_trigger", ()), ("software_trigger", ())]
    nodes["TriggerMode"] = "Off"
    with pytest.raises(CameraError, match="TriggerMode"):
        configure_sync(left, right, sync)


def test_trigger_window(cfgdir):
    """인접한 촬영 주기의 허용 구간이 겹치지 않게 설정을 검사한다.

    인자:
        cfgdir: 시험용 카메라와 리그를 추가한 설정 폴더.
    """
    data = {**TEST_RIG, "sync": {"mode": "software_trigger", "trigger_hz": 5, "max_pair_dt_ms": 100}}
    path = cfgdir / "rigs" / "test_window.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ProfileError, match="트리거 주기"):
        load_rig("test_window", cfgdir)


def test_fake_stereo_stream(env, cfgdir):
    """가짜 리그 스트림에서 짝이 만들어지고, 오른쪽이 늦으면 기준 초과로 버려진다.

    인자:
        env: (리그, 보드, 기준값).
        cfgdir: 시험용 카메라와 리그를 추가한 설정 폴더.
    """
    rig, board, _ = env
    with FakeStereoRig(rig, board, cfgdir, seed=0) as fake:
        fake.start_stream()
        pair = None
        for _ in range(300):
            pair = fake.latest_pair()
            if pair is not None:
                break
            time.sleep(0.01)
        fake.stop_stream()
    assert pair is not None and pair.left.shape == (720, 960) and pair.dt_ms < 1
    with FakeStereoRig(rig, board, cfgdir, seed=0, right_delay_ms=50) as fake:
        p = fake.grab_pair()
        assert p.dt_ms == pytest.approx(50, abs=0.01)


# ---------------------------------------------------------------- 가이드 / 코너 순서
def test_transform_target_matches_truth(env, dataset):
    """왼쪽 기준 목표를 정답 R, T 로 옮긴 윤곽이 가짜 리그가 실제로 그리는 위치와 같다.

    인자:
        env: (리그, 보드, 기준값).
        dataset: (가짜 리그, 왼쪽 코너, 오른쪽 코너, 쌍 이름).
    """
    rig, board, _ = env
    fake = dataset[0]
    K = fake.true_K["left"]
    t = generate_targets(board, K, fake.image_size, distance_mm=900)[0]
    tr = transform_target(t, fake.true_R, fake.true_T, fake.true_K["right"], board)
    rv, tv = fake.right_pose(t.rvec, t.tvec)
    assert np.allclose(tr.rvec, rv) and np.allclose(tr.tvec, tv)


def test_align_right_corners_fixes_flip(env, dataset):
    """오른쪽 코너 순서를 일부러 뒤집으면 설계값으로 되돌린다.

    인자:
        env: (리그, 보드, 기준값).
        dataset: (가짜 리그, 왼쪽 코너, 오른쪽 코너, 쌍 이름).
    """
    rig, board, _ = env
    _, cl, cr, _ = dataset
    R0, T0 = rig.nominal_extrinsics()
    Kl = dataset[0].profiles["left"].approx_camera_matrix()
    Kr = dataset[0].profiles["right"].approx_camera_matrix()
    flipped_in = cr[0].reshape(-1, 2)[::-1].reshape(-1, 1, 2).copy()
    out, flipped, d = align_right_corners(flipped_in, cl[0], board, Kl, Kr, R0, T0)
    assert flipped and np.allclose(out, cr[0]) and d < 60
    out2, flipped2, _ = align_right_corners(cr[0], cl[0], board, Kl, Kr, R0, T0)
    assert not flipped2 and np.allclose(out2, cr[0])


# ---------------------------------------------------------------- 이상치 규칙 (모노와 공용)
def test_select_outliers_rule():
    """중앙값 x factor 초과만, 예산 안에서, 커버리지를 지키며 고른다."""
    errs = np.array([0.20, 0.21, 0.19, 0.22, 0.95, 0.18, 0.20, 0.21, 0.20, 0.80])
    sel = select_outliers(errs, None, factor=2.0, min_error_px=0.3, max_drop_fraction=0.1, min_keep=5)
    assert sel.drop == [4] and sel.stop is None            # 10개의 10% = 1개만
    cells = [{(0, 0)}] * 10
    cells = [set(c) for c in cells]
    cells[4] = {(9, 9)}                                      # 4번만 덮는 칸
    sel = select_outliers(errs, cells, factor=2.0, min_error_px=0.3, max_drop_fraction=0.2, min_keep=5)
    assert sel.drop == [9] and [k for k, _ in sel.protected] == [4]
    sel = select_outliers(errs, None, min_keep=10)
    assert sel.stop == "min_images" and not sel.drop


def test_split_holdout():
    """검증용 쌍은 고르게, 학습과 겹치지 않게."""
    train, hold = split_holdout(20, 0.2, 3)
    assert len(hold) == 4 and not set(train) & set(hold) and len(train) + len(hold) == 20
    assert split_holdout(5, 0.2, 3) == (list(range(5)), [])


# ---------------------------------------------------------------- 계산 정확도
def test_stereo_calibration_recovers_truth(env, dataset):
    """내부 파라미터를 쌍 사진으로 계산해도 R, T 를 정답에 가깝게 찾고, 정렬 후 행이 맞는다.

    인자:
        env: (리그, 보드, 기준값).
        dataset: (가짜 리그, 왼쪽 코너, 오른쪽 코너, 쌍 이름).
    """
    rig, board, cfg = env
    fake, cl, cr, names = dataset
    rep = run_stereo_calibration(board, cl, cr, names, fake.image_size, cfg)
    r = rep.result
    assert rep.intrinsics_source == {"left": "computed", "right": "computed"}
    assert len(rep.holdout) >= 3 and not set(rep.holdout) & set(r.pair_names)
    assert abs(r.baseline_mm - np.linalg.norm(fake.true_T)) < 0.5          # 150 mm 중 0.5 mm 이내
    dR = cv2.Rodrigues(r.R @ fake.true_R.T)[0]
    assert np.degrees(np.linalg.norm(dR)) < 0.3          # 저해상도(960x720)·14쌍 기준
    v = rep.validation
    assert v["n_pairs"] == len(rep.holdout)
    assert v["row_err_mean_px"] < 0.3 and v["epipolar_mean_px"] < 0.3
    assert v["length_err_pct"] < 0.5
    assert set(v["checks"]) == {"rms", "epipolar", "row_alignment", "length", "plane"}
    assert not rep.warnings or all("바뀌" not in w for w in rep.warnings)


def test_stereo_calibration_with_given_intrinsics_and_outlier(env, dataset):
    """정답 내부 파라미터를 주면 그대로 쓰고, 어긋난 쌍(시각 차로 한쪽이 움직인 것)은 이상치로 빠진다.

    인자:
        env: (리그, 보드, 기준값).
        dataset: (가짜 리그, 왼쪽 코너, 오른쪽 코너, 쌍 이름).
    """
    rig, board, cfg = env
    fake, cl, cr, names = dataset
    cr2 = [c.copy() for c in cr]
    cr2[1] = cr2[1] + np.float32([4.0, 3.0])        # 오른쪽만 밀린 쌍
    intr = {r: (fake.true_K[r], np.asarray(fake.true_dist[r]).reshape(1, -1)) for r in ("left", "right")}
    cfg2 = {**cfg, "stereo": {**cfg["stereo"], "holdout_fraction": 0.0, "min_pairs": 10}}
    rep = run_stereo_calibration(board, cl, cr2, names, fake.image_size, cfg2, intrinsics=intr)
    assert rep.intrinsics_source == {"left": "given", "right": "given"}
    assert np.allclose(rep.result.K1, fake.true_K["left"])
    # 빼거나(removed), 빼면 화면 칸이 비어 남겼으면 재촬영 요청(recapture) 으로 표시된다
    flagged = [x["name"] for x in rep.outlier.removed + rep.outlier.recapture]
    assert names[1] in flagged
    if names[1] in [x["name"] for x in rep.outlier.recapture]:
        assert any("재촬영" in w for w in rep.warnings)
    else:
        assert abs(rep.result.baseline_mm - np.linalg.norm(fake.true_T)) < 0.3
    assert "note" in rep.validation                 # 검증용 쌍이 없을 때 안내


def test_rectified_rows_with_truth(env, dataset):
    """정답 파라미터로 정렬하면 대응 코너의 행 차이가 검출 오차 수준이다 (정렬 계산 자체 확인).

    인자:
        env: (리그, 보드, 기준값).
        dataset: (가짜 리그, 왼쪽 코너, 오른쪽 코너, 쌍 이름).
    """
    from calib.stereo import StereoResult
    rig, board, _ = env
    fake, cl, cr, _ = dataset
    tr = StereoResult(K1=fake.true_K["left"], D1=np.asarray(fake.true_dist["left"]).reshape(1, -1),
                      K2=fake.true_K["right"], D2=np.asarray(fake.true_dist["right"]).reshape(1, -1),
                      R=fake.true_R, T=fake.true_T.reshape(3, 1), E=np.eye(3), F=np.eye(3), rms=0,
                      per_pair_errors=np.zeros((0, 2)), pair_names=[], image_size=fake.image_size)
    rect = rectify(tr)
    err = np.concatenate([rectified_row_errors(a, b, tr, rect) for a, b in zip(cl, cr)])
    assert err.mean() < 0.2


# ---------------------------------------------------------------- 결과 저장
def test_stereo_result_save_load_integrity(env, dataset, tmp_path):
    """새 버전 폴더, 읽기 전용, 해시 검사, ROS 내보내기, 사용할 버전 지정 (모노와 같은 규칙).

    인자:
        env: (리그, 보드, 기준값).
        dataset: (가짜 리그, 왼쪽 코너, 오른쪽 코너, 쌍 이름).
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    rig, board, cfg = env
    fake, cl, cr, names = dataset
    rep = run_stereo_calibration(board, cl, cr, names, fake.image_size, cfg)
    p1 = save_stereo_result(rep, tmp_path, rig.name, {"left": "L-001", "right": "R-001"},
                            meta={"rig": rig.to_dict()})
    p2 = save_stereo_result(rep, tmp_path, rig.name)
    assert p1 != p2 and {f.name for f in p1.iterdir()} == {
        "stereo.yaml", "report.json", "left.yaml", "right.yaml", "manifest.json"}
    d = load_stereo_result(p1)
    assert d["serials"] == {"left": "L-001", "right": "R-001"}
    assert np.allclose(d["T"].ravel(), rep.result.T.ravel()) and d["Q"].shape == (4, 4)
    assert d["report"]["validation"]["n_pairs"] == len(rep.holdout)
    ros = yaml.safe_load((p1 / "left.yaml").read_text(encoding="utf-8"))
    assert ros["projection_matrix"]["rows"] == 3 and ros["distortion_model"] == "plumb_bob"
    assert not (p1 / "stereo.yaml").stat().st_mode & stat.S_IWUSR    # 읽기 전용
    assert list_results(tmp_path, rig.name) == sorted([p1, p2])
    assert set_active_result(tmp_path, rig.name, p1.name)["version"] == p1.name
    f = p1 / "stereo.yaml"
    os.chmod(f, stat.S_IREAD | stat.S_IWRITE)
    f.write_text(f.read_text(encoding="utf-8").replace("baseline_mm", "baseline_mm_x"), encoding="utf-8")
    with pytest.raises(ResultIntegrityError):
        verify_result(p1)


# ---------------------------------------------------------------- 가이드 세션 (가상의 손)
def test_stereo_session_guided_capture(env, cfgdir, tmp_path):
    """가상의 손이 목표를 따라가면 두 화면 판정을 통과해 자동 촬영되고, 다 모이면 계산된다.

    인자:
        env: (리그, 보드, 기준값).
        cfgdir: 시험용 카메라와 리그를 추가한 설정 폴더.
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    rig, board, cfg = env
    cfg2 = {**cfg, "stereo": {**cfg["stereo"], "target_pairs": 10, "min_pairs": 8}}
    profiles = {r: rig.camera_profile(r, cfgdir) for r in ("left", "right")}
    s = StereoSession(rig, profiles, board, cfg2, tmp_path / "sess")
    assert len(s.targets) >= 20
    assert {t.pose for t in s.targets[:5]} == {"front", "left_far", "right_far", "top_far", "bottom_far"}
    fake = FakeStereoRig(rig, board, cfgdir, seed=2, pose_provider=SimulatedHand(s, seed=1))
    t = 0.0
    with fake:
        for _ in range(400):
            if s.finished_capturing:
                break
            st = s.feed(fake.grab_pair(), now=t)
            t += 0.1
    assert s.n_captured == 10 and s.should_auto_calibrate()
    assert len(list((tmp_path / "sess").glob("pair_*_L.png"))) == 10
    assert all(c["order_px"] < 60 for c in s.captures)
    rep = s.calibrate()
    assert abs(rep.result.baseline_mm - np.linalg.norm(fake.true_T)) < 3.0
    assert (tmp_path / "sess" / "session.json").is_file()
    assert st.to_dict()["left"]["detected"] in (True, False)


def test_real_rig_requires_serials_before_opening(cfgdir):
    """시리얼(또는 IP)이 빈 리그는 카메라를 열기 전에 막는다 (둘 다 '첫 카메라'를 여는 일을 방지).

    인자:
        cfgdir: 시험용 카메라와 리그를 추가한 설정 폴더.
    """
    from core.rig import StereoRig
    rig = load_rig("test_rig", cfgdir)
    rig.cameras["right"].serial = None
    stereo = StereoRig(rig, cfgdir)
    stereo.profiles["right"].camera.serial = None
    with pytest.raises(CameraError, match="비어 있습니다"):
        stereo.open()
    stereo.profiles["right"].camera.serial = "L-001"
    with pytest.raises(CameraError, match="같습니다"):
        stereo.open()


def test_offline_calib_serials_come_from_args_or_rig(cfgdir):
    """저장한 사진으로 계산할 때 시리얼은 명령줄 값을 먼저, 없으면 리그 파일 값을 쓴다.

    인자:
        cfgdir: 시험용 카메라와 리그를 추가한 설정 폴더.
    """
    from app.stereo_cli import offline_serials
    rig = load_rig("test_rig", cfgdir)
    assert offline_serials(rig) == {"left": "L-001", "right": "R-001"}
    assert offline_serials(rig, "A", None) == {"left": "A", "right": "R-001"}
    rig.cameras["left"].serial = rig.cameras["right"].serial = None
    assert offline_serials(rig) == {"left": "", "right": ""}
    with pytest.raises(SystemExit):
        offline_serials(rig, "X", "X")
