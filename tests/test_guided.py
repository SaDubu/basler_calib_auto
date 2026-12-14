"""가이드 촬영 판정 로직 테스트 (카메라 / 창 없이)."""
import copy

import numpy as np
import pytest

from core import FakeCamera, load_board, load_calibration_config, load_profile
from core.fake import render_board_view
from calib.capture_policy import GuidedSession
from calib.guide import generate_targets, polygon_iou
from calib.patterns import detect_checkerboard
from calib.pose import estimate_pose
from calib.simulate import SimulatedHand


@pytest.fixture()
def small():
    """테스트 속도를 위해 해상도를 절반으로 (화각은 같게)."""
    prof = copy.deepcopy(load_profile())
    prof.sensor.width, prof.sensor.height, prof.sensor.pixel_size_um = 1296, 972, 4.4
    return prof, load_board(), load_calibration_config()


def test_targets_cover_grid_and_fit(small):
    """목표 45개가 만들어지고, 모두 화면 안에 있으며, 기울임 각도가 맞는지."""
    prof, board, _ = small
    K = prof.approx_camera_matrix()
    ts = generate_targets(board, K, prof.image_size)
    assert len(ts) == 45
    assert [t.pose for t in ts[:9]] == ["front"] * 9
    w, h = prof.image_size
    for t in ts:
        assert t.outline[:, 0].min() > 0 and t.outline[:, 0].max() < w
        assert t.outline[:, 1].min() > 0 and t.outline[:, 1].max() < h
        if t.pose == "left_far":
            assert t.yaw_deg == pytest.approx(30, abs=0.5)
        if t.pose == "bottom_far":
            assert t.pitch_deg == pytest.approx(30, abs=0.5)


@pytest.mark.parametrize("idx", [4, 13, 22, 31, 40])
def test_pose_estimation_matches_target_tilt(small, idx):
    """목표 자세로 렌더링한 보드에서 추정한 기울기가 목표와 1.5° 이내인지."""
    prof, board, _ = small
    K = prof.approx_camera_matrix()
    t = generate_targets(board, K, prof.image_size)[idx]
    img = render_board_view(board, K, t.rvec, t.tvec, prof.image_size)
    det = detect_checkerboard(img, board)
    pose = estimate_pose(det, board, K)
    assert pose.yaw_deg == pytest.approx(t.yaw_deg, abs=1.5)
    assert pose.pitch_deg == pytest.approx(t.pitch_deg, abs=1.5)
    assert polygon_iou(det.outline, t.outline) > 0.95


def test_wrong_tilt_is_rejected_with_hint(small, tmp_path):
    """위치는 맞지만 기울기가 틀리면 촬영하지 않고 '빨간 모서리를 뒤로' 안내를 하는지."""
    prof, board, cfg = small
    s = GuidedSession(prof, board, cfg, tmp_path)
    left = next(t for t in s.targets if t.pose == "left_far" and t.pos == (1, 1))
    front = next(t for t in s.targets if t.pose == "front" and t.pos == (1, 1))
    s.current = left
    img = render_board_view(board, s.K, front.rvec, front.tvec, prof.image_size, noise=0)
    for i in range(cfg["capture"]["still_frames"] + 2):
        st = s.feed(img, now=i)
    assert st.captured is None and not st.tilt.ok and st.still.ok
    assert st.cues.push_edge == "left"            # 왼쪽 모서리를 뒤로 밀어야 함
    assert st.hints == ["빨간 모서리를 뒤로 밀기"]


def test_moving_board_is_not_captured(small, tmp_path):
    """보드가 계속 움직이면 정지 판정이 실패해서 촬영하지 않는지."""
    prof, board, cfg = small
    s = GuidedSession(prof, board, cfg, tmp_path)
    t = s.current
    for i in range(10):
        tv = np.asarray(t.tvec, float) + np.array([3.0 * (i % 2), 0, 0])  # 좌우로 흔들림
        img = render_board_view(board, s.K, t.rvec, tv, prof.image_size, noise=0)
        st = s.feed(img, now=i)
        assert st.captured is None
    assert not st.still.ok


def test_full_simulated_session(small, tmp_path):
    """가상의 손으로 15장 자동 촬영 → 캘리브레이션 RMS < 0.3 px, fx 가 2% 이내로 맞는지."""
    prof, board, cfg = small
    cfg = copy.deepcopy(cfg)
    cfg["capture"]["target_images"] = 15
    s = GuidedSession(prof, board, cfg, tmp_path)
    cam = FakeCamera(prof, board=board, pose_provider=SimulatedHand(s, seed=1))
    with cam:
        for i in range(600):
            s.feed(cam.grab(), now=i * 0.1)
            if s.n_captured >= 15:
                break
    assert s.n_captured == 15
    assert (tmp_path / "session.json").is_file()
    rep = s.calibrate()
    fx = rep.result.camera_matrix[0, 0]
    assert rep.result.rms < 0.3
    assert fx == pytest.approx(s.K[0, 0], rel=0.02)


def test_recapture_reopens_target(small, tmp_path):
    """재촬영 요청된 목표가 다음 목표로 먼저 나오는지."""
    prof, board, cfg = small
    s = GuidedSession(prof, board, cfg, tmp_path)
    t = s.targets[5]
    t.done, t.image_name = True, "x.png"
    t.done, t.recapture = False, True
    s._advance()
    assert s.current is t      # 재촬영 목표가 먼저 나온다


def test_move_cue_points_to_target(small, tmp_path):
    """보드를 옮겨야 할 때 화살표/문구가 목표 방향(오른쪽)을 가리키는지."""
    prof, board, cfg = small
    s = GuidedSession(prof, board, cfg, tmp_path)
    right = next(t for t in s.targets if t.pose == "front" and t.pos == (2, 1))
    left = next(t for t in s.targets if t.pose == "front" and t.pos == (0, 1))
    s.current = right
    img = render_board_view(board, s.K, left.rvec, left.tvec, prof.image_size, noise=0)
    st = s.feed(img, now=0)
    assert st.cues.move[0] > 0 and len(st.cues.corner_pairs) == 4
    assert st.hints[0].startswith("→")
    for a, b in st.cues.corner_pairs:      # 코너 화살표가 모두 오른쪽을 향함
        assert b[0] > a[0]


def test_guide_size_follows_working_distance():
    """작업 거리를 주면 정면 가이드가 그 거리에 놓이고, 가까울수록 가이드가 커진다."""
    prof, board = load_profile(), load_board()
    K = prof.approx_camera_matrix()

    def front_width(d):
        """중앙 정면 목표의 화면상 가로 폭 (px) 과 거리 (mm)."""
        t = generate_targets(board, K, prof.image_size, distance_mm=d)[4]
        return float(np.ptp(t.outline[:, 0])), float(np.linalg.norm(t.tvec))

    w_near, _ = front_width(800)
    w_far, z_far = front_width(1500)
    assert w_near > w_far * 1.5
    assert abs(z_far - 1500) < 100
