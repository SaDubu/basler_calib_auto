"""가이드 촬영 판정 로직 테스트 (카메라 / 창 없이)."""
import copy
import json
from collections import Counter

import numpy as np
import pytest

from core import FakeCamera, load_board, load_calibration_config, load_profile
from core.fake import render_board_view
from calib.capture_policy import GuidedSession
from calib.guide import generate_targets, polygon_iou, random_capture_order
from calib.patterns import detect_checkerboard
from calib.pose import estimate_pose
from calib.simulate import SimulatedHand


@pytest.fixture()
def small():
    """테스트 속도를 위해 해상도를 절반으로 (화각은 같게).

    반환:
        (프로파일, 보드, 촬영·계산 기준값).
    """
    prof = copy.deepcopy(load_profile())
    prof.sensor.width, prof.sensor.height, prof.sensor.pixel_size_um = 1296, 972, 4.4
    return prof, load_board(), load_calibration_config()


def test_targets_cover_grid_and_fit(small):
    """목표 45개가 만들어지고, 모두 화면 안에 있으며, 기울임 각도가 맞는지.

    인자:
        small: (프로파일, 보드, 기준값).
    """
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
    """목표 자세로 렌더링한 보드에서 추정한 기울기가 목표와 1.5° 이내인지.

    인자:
        small: (프로파일, 보드, 기준값).
        idx: 확인할 가이드 목표 번호.
    """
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
    """위치는 맞지만 기울기가 틀리면 촬영하지 않고 '빨간 모서리를 뒤로' 안내를 하는지.

    인자:
        small: (프로파일, 보드, 기준값).
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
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
    """보드가 계속 움직이면 정지 판정이 실패해서 촬영하지 않는지.

    인자:
        small: (프로파일, 보드, 기준값).
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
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
    """가상의 손으로 15장 자동 촬영 → 캘리브레이션 RMS < 0.3 px, fx 가 2% 이내로 맞는지.

    인자:
        small: (프로파일, 보드, 기준값).
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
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


@pytest.mark.parametrize("seed", range(20))
def test_order_has_all_fronts_then_balanced_random_tilts(small, seed):
    """어떤 난수로 섞어도: 정면 9곳이 먼저, 25장이면 네 방향이 4장씩, 위치도 고르고, 모든 목표가 한 번씩 나오는지.

    인자:
        small: (프로파일, 보드, 기준값).
        seed: 난수 시드.
    """
    prof, board, _ = small
    ts = generate_targets(board, prof.approx_camera_matrix(), prof.image_size)
    order = random_capture_order(ts, np.random.default_rng(seed))
    assert sorted(order) == list(range(45))
    first = [ts[i] for i in order[:25]]
    assert len({t.pos for t in first[:9]}) == 9 and {t.pose for t in first[:9]} == {"front"}
    tilts = first[9:]
    assert Counter(t.pose for t in tilts) == {
        "left_far": 4, "right_far": 4, "top_far": 4, "bottom_far": 4}
    per_pos = Counter(t.pos for t in tilts)
    assert len(per_pos) == 9 and max(per_pos.values()) <= 2
    assert len({t.pose for t in tilts[:4]}) == 4       # 일찍 멈춰도 네 방향이 다 있다


def test_order_changes_between_sessions_but_ids_do_not(small, tmp_path):
    """세션마다 순서는 달라지지만 목표 번호의 뜻(위치·자세)은 같고, 거리를 바꿔도 순서가 유지되며 기록에 남는지.

    인자:
        small: (프로파일, 보드, 기준값).
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    prof, board, cfg = small
    a = GuidedSession(prof, board, cfg, tmp_path / "a", rng=np.random.default_rng(1))
    b = GuidedSession(prof, board, cfg, tmp_path / "b", rng=np.random.default_rng(2))
    assert a.order != b.order
    assert [(t.id, t.pos, t.pose) for t in a.targets] == [(t.id, t.pos, t.pose) for t in b.targets]
    for i in a.order[:9]:                              # 정면 9장을 끝낸 상태
        a.targets[i].done = True
    before = list(a.order)
    a._advance()
    assert a.current.id == before[9]
    a.set_distance(900)
    assert a.order == before and a.current.id == before[9]
    a.skip()
    assert a.current.id == before[10]
    a._save_progress()
    assert json.loads((tmp_path / "a" / "session.json").read_text(encoding="utf-8"))["order"] == before


def test_recapture_reopens_target(small, tmp_path):
    """재촬영 요청된 목표가 다음 목표로 먼저 나오는지.

    인자:
        small: (프로파일, 보드, 기준값).
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    prof, board, cfg = small
    s = GuidedSession(prof, board, cfg, tmp_path)
    t = s.targets[5]
    t.done, t.image_name = True, "x.png"
    t.done, t.recapture = False, True
    s._advance()
    assert s.current is t      # 재촬영 목표가 먼저 나온다


def test_move_cue_points_to_target(small, tmp_path):
    """보드를 옮겨야 할 때 화살표/문구가 목표 방향(오른쪽)을 가리키는지.

    인자:
        small: (프로파일, 보드, 기준값).
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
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
        """중앙 정면 목표의 화면상 가로 폭 (px) 과 거리 (mm).

        인자:
            d: 작업 거리 (mm).

        반환:
            (목표의 화면상 가로 폭 px, 카메라에서 목표까지 거리 mm).
        """
        t = generate_targets(board, K, prof.image_size, distance_mm=d)[4]
        return float(np.ptp(t.outline[:, 0])), float(np.linalg.norm(t.tvec))

    w_near, _ = front_width(800)
    w_far, z_far = front_width(1500)
    assert w_near > w_far * 1.5
    assert abs(z_far - 1500) < 100


def test_too_close_distance_is_rejected_not_silently_moved():
    """최소 거리보다 가까우면 가이드가 조용히 다른 거리로 바뀌지 않고 오류가 나며, 최소 거리에서는 그 거리 그대로 만들어지는지."""
    from calib.guide import min_working_distance
    prof, board = load_profile(), load_board()
    K = prof.approx_camera_matrix()
    d_min = min_working_distance(board, K, prof.image_size)
    assert 400 < d_min < 800                       # 12 mm 렌즈, 9x6/25 mm 보드 → 약 58 cm
    with pytest.raises(ValueError):
        generate_targets(board, K, prof.image_size, distance_mm=d_min - 5)
    ts = generate_targets(board, K, prof.image_size, distance_mm=d_min)
    c3 = np.array([(board.inner_cols - 1) * board.square_mm / 2,
                   (board.inner_rows - 1) * board.square_mm / 2, 0.0])
    import cv2
    for t in ts:                                  # 모든 목표의 보드 중심 z 가 입력한 거리 그대로
        center = cv2.Rodrigues(np.asarray(t.rvec, float))[0] @ c3 + t.tvec
        assert center[2] == pytest.approx(d_min, abs=1e-6)


def test_auto_calibrate_again_after_recapture(small, tmp_path):
    """재촬영으로 장수가 그대로여도 새 사진이 들어오면 자동 계산을 다시 하는지 (장수가 아닌 저장 횟수로 판단).

    인자:
        small: (프로파일, 보드, 기준값).
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    prof, board, cfg = small
    cfg = copy.deepcopy(cfg)
    cfg["capture"].update(target_images=1, min_images=1)
    s = GuidedSession(prof, board, cfg, tmp_path)
    t = s.current
    img = render_board_view(board, s.K, t.rvec, t.tvec, prof.image_size, noise=0)
    assert s.capture(img)
    assert s.should_auto_calibrate()
    s.mark_auto_calibrated()
    assert not s.should_auto_calibrate()           # 같은 사진으로 두 번 계산하지 않음
    t.done, t.recapture = False, True              # 계산 결과 이 목표를 다시 찍으라고 나옴
    s._advance()
    assert s.current is t and not s.should_auto_calibrate()
    assert s.capture(img) and s.n_captured == 1    # 재촬영: 장수는 그대로
    assert s.should_auto_calibrate()


def test_render_mirror_flips_picture_and_hint_arrows(small, tmp_path):
    """좌우 반전 표시: 그림은 거울상이 되고, 안내 화살표(←→)는 보이는 방향으로 바뀐다. 판정 자체는 그대로.

    인자:
        small: (프로파일, 보드, 기준값).
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    from app.guided import flip_hint_arrows, render
    prof, board, cfg = small
    s = GuidedSession(prof, board, cfg, tmp_path)
    right = next(t for t in s.targets if t.pose == "front" and t.pos == (2, 1))
    left = next(t for t in s.targets if t.pose == "front" and t.pos == (0, 1))
    s.current = right
    img = render_board_view(board, s.K, left.rvec, left.tvec, prof.image_size, noise=0)
    st = s.feed(img, now=0)
    assert st.hints[0].startswith("→")                      # 판정은 원본 기준 그대로
    assert flip_hint_arrows(st.hints[0]).startswith("←")
    plain = render(img, st, s, 0.5)
    mir = render(img, st, s, 0.5, mirror=True)
    assert plain.shape == mir.shape
    # 글자·HUD 가 없는 가운데 띠는 좌우 대칭이어야 한다 (점선의 시작 위치 차이로 생기는 몇 픽셀만 허용)
    H, W = plain.shape[:2]
    band = (slice(int(H * 0.45), int(H * 0.55)), slice(W // 4, 3 * W // 4))
    diff = np.any(plain[band][:, ::-1] != mir[band], axis=2).mean()
    assert diff < 0.03
    assert not np.array_equal(plain, mir)
