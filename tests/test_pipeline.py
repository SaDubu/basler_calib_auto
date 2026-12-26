"""카메라 없이 합성 이미지로 전체 흐름을 검증한다.

    .venv\\Scripts\\python -m pytest -q
"""
import json
import os
import stat

import numpy as np
import pytest
import yaml

from core import FakeCamera, ProfileError, load_board, load_profile
from core.fake import random_pose, render_board_view
from calib import (ResultIntegrityError, calibrate, calibrate_with_outlier_removal,
                   detect_checkerboard, load_result, save_result)
from calib.board_pdf import make_board_pdf

TRUE_DIST = np.array([-0.12, 0.08, 0.0005, -0.0003, 0.0])


@pytest.fixture(scope="module")
def setup():
    """테스트용 프로파일·보드·기준값을 읽는다.

    반환:
        (프로파일, 보드, 주점을 조금 옮긴 정답 카메라 행렬 K).
    """
    prof = load_profile()
    board = load_board()
    K = prof.approx_camera_matrix()
    K[0, 2] += 15
    K[1, 2] -= 10
    return prof, board, K


@pytest.fixture(scope="module")
def dataset(setup):
    """알고 있는 K/왜곡으로 만든 합성 사진들의 코너 데이터 (일부는 이상치).

    인자:
        setup: (프로파일, 보드, 정답 K).

    반환:
        (사진별 보드 3D 좌표, 사진별 검출 코너, 사진 이름) 목록 3개. 각각 18장.
    """
    prof, board, K = setup
    rng = np.random.default_rng(7)
    obj, img, names = [], [], []
    for i in range(18):
        rvec, tvec = random_pose(board, K, prof.image_size, rng)
        im = render_board_view(board, K, rvec, tvec, prof.image_size, dist=TRUE_DIST, rng=rng)
        det = detect_checkerboard(im, board, scale=0.5)
        assert det is not None, f"합성 이미지 {i} 검출 실패"
        obj.append(board.object_points())
        img.append(det.corners)
        names.append(f"img_{i:03d}.png")
    return obj, img, names


def test_profile_loads(setup):
    """기본 프로파일과 근사 카메라 행렬이 정상인지.

    인자:
        setup: (프로파일, 보드, 정답 K).
    """
    prof, board, _ = setup
    assert prof.image_size == (2592, 1944)
    assert prof.lens.focal_length_mm == 12.0
    assert abs(prof.approx_camera_matrix()[0, 0] - 12 / 0.0022) < 1e-6
    assert board.pattern_size == (9, 6)


def test_profile_validation(tmp_path):
    """범위를 벗어나거나 모르는 항목이 있는 프로파일을 거부하는지.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    (tmp_path / "cameras").mkdir()
    bad = {"sensor": {"width": 100, "height": 100, "pixel_size_um": 2.2},
           "acquisition": {"exposure_us": 1}}
    (tmp_path / "cameras" / "bad.yaml").write_text(yaml.safe_dump(bad))
    with pytest.raises(ProfileError):
        load_profile("bad", config_dir=tmp_path)
    (tmp_path / "cameras" / "typo.yaml").write_text(yaml.safe_dump({"sensor": {"widht": 1}}))
    with pytest.raises(ProfileError, match="알 수 없는 항목"):
        load_profile("typo", config_dir=tmp_path)


def test_fake_camera_grab_and_detect(setup):
    """가짜 카메라 사진에서 체커보드가 검출되는지.

    인자:
        setup: (프로파일, 보드, 정답 K).
    """
    prof, board, _ = setup
    with FakeCamera(prof, board=board, seed=3) as cam:
        img = cam.grab()
    assert img.shape == (1944, 2592) and img.dtype == np.uint8
    assert detect_checkerboard(img, board, scale=0.5) is not None


def test_calibration_recovers_intrinsics(setup, dataset):
    """합성 데이터로 캘리브레이션하면 원래 K/왜곡이 복원되는지.

    인자:
        setup: (프로파일, 보드, 정답 K).
        dataset: (보드 3D 좌표, 검출 코너, 사진 이름) 목록.
    """
    prof, _, K = setup
    obj, img, names = dataset
    res = calibrate(obj, img, prof.image_size, names)
    assert res.rms < 0.3
    assert abs(res.camera_matrix[0, 0] - K[0, 0]) / K[0, 0] < 0.01   # fx 1% 이내
    assert abs(res.camera_matrix[0, 2] - K[0, 2]) < 10                 # cx 10 px 이내
    assert abs(res.dist_coeffs.ravel()[0] - TRUE_DIST[0]) < 0.03       # k1


def test_outlier_removal(setup, dataset):
    """이상치 사진이 자동으로 제거되는지.

    인자:
        setup: (프로파일, 보드, 정답 K).
        dataset: (보드 3D 좌표, 검출 코너, 사진 이름) 목록.
    """
    prof, _, _ = setup
    obj, img, names = dataset
    img = [c.copy() for c in img]
    img[3] = img[3] + np.random.default_rng(0).normal(0, 3.0, img[3].shape).astype(np.float32)
    rep = calibrate_with_outlier_removal(obj, img, prof.image_size, names, min_images=10,
                                         protect_coverage=False)
    assert [r["name"] for r in rep.removed] == ["img_003.png"]
    assert rep.result.rms < 0.3
    assert rep.history[0]["rms"] > rep.history[-1]["rms"]


def test_min_images_respected(setup, dataset):
    """최소 장수 아래로는 사진을 빼지 않는지.

    인자:
        setup: (프로파일, 보드, 정답 K).
        dataset: (보드 3D 좌표, 검출 코너, 사진 이름) 목록.
    """
    prof, _, _ = setup
    obj, img, names = dataset
    img = [c + np.random.default_rng(i).normal(0, 2.0, c.shape).astype(np.float32) if i < 4 else c
           for i, c in enumerate(img)]
    rep = calibrate_with_outlier_removal(obj, img, prof.image_size, names, min_images=len(names),
                                         protect_coverage=False)
    assert rep.removed == [] and rep.stop_reason == "min_images"


def test_result_save_is_versioned_and_tamper_evident(setup, dataset, tmp_path):
    """결과가 버전별로 저장되고, 파일을 고치면 불러올 때 감지되는지.

    인자:
        setup: (프로파일, 보드, 정답 K).
        dataset: (보드 3D 좌표, 검출 코너, 사진 이름) 목록.
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    prof, _, _ = setup
    obj, img, names = dataset
    res = calibrate(obj, img, prof.image_size, names)
    p1 = save_result(res, tmp_path, "SN123", meta={"profile": prof.to_dict()})
    p2 = save_result(res, tmp_path, "SN123")
    assert p1 != p2 and p1.parent.name == "SN123"
    loaded = load_result(p1)
    assert np.allclose(loaded["camera_matrix"], res.camera_matrix)
    f = p1 / "calibration.yaml"
    assert not (f.stat().st_mode & stat.S_IWUSR)   # 읽기 전용
    os.chmod(f, stat.S_IREAD | stat.S_IWRITE)
    f.write_text(f.read_text().replace("camera_matrix", "camera_matrix", 1) + "\n# edited\n")
    with pytest.raises(ResultIntegrityError):
        load_result(p1)


def test_board_pdf(setup, tmp_path):
    """체커보드 PDF 가 만들어지는지.

    인자:
        setup: (프로파일, 보드, 정답 K).
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    _, board, _ = setup
    out = make_board_pdf(board, tmp_path / "b.pdf")
    data = out.read_bytes()
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF")
    assert data.count(b" re\n") + data.count(b" re") >= 35  # 10x7 칸 중 검은 칸 35개
