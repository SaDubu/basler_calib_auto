"""카메라 없이 스테레오 기능을 개발/테스트하기 위한 가짜 스테레오 리그.

StereoRig 와 같은 인터페이스를 제공한다. 같은 보드 자세를 '정답' 외부 파라미터(R, T)를 가진
가상 카메라 2대로 렌더링하므로, 계산 결과를 정답과 직접 비교할 수 있다.

    fake = FakeStereoRig(rig_prof, board)          # 정답 = 설계값 + 약간의 오차
    pair = fake.grab_pair()                          # 무작위 자세 (두 화면 모두 보이게)
    fake.true_R, fake.true_T                         # 정답
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .errors import CameraNotOpenError
from .fake import FakeCamera, blank_frame, random_pose, render_board_view
from .frame_speed import plan_speed
from .profile import CONFIG_DIR, BoardSpec
from .rig import ROLES, FramePair, RigProfile
from .sync import FramePairer


def _board_visible(board: BoardSpec, rvec, tvec, K, size, margin: float = 5.0) -> bool:
    """바깥 칸 2개까지 포함한 보드가 화면 안에 있고 카메라 앞에 있는지 (렌더링 가능 여부).

    인자:
        board: 체커보드 사양.
        rvec: 보드 회전 벡터.
        tvec: 보드 위치 (mm).
        K: 카메라 행렬.
        size: 이미지 크기 (가로, 세로).
        margin: 화면 가장자리 여백 (px).

    반환:
        보이면 True.
    """
    sq = board.square_mm
    bw = (board.inner_cols - 1) * sq
    bh = (board.inner_rows - 1) * sq
    pts = np.array([[-2 * sq, -2 * sq, 0], [bw + 2 * sq, -2 * sq, 0],
                    [bw + 2 * sq, bh + 2 * sq, 0], [-2 * sq, bh + 2 * sq, 0]], np.float64)
    R = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3))[0]
    z = (R @ pts.T).T[:, 2] + float(np.asarray(tvec).reshape(3)[2])
    if np.any(z <= 0):
        return False
    p, _ = cv2.projectPoints(pts, np.asarray(rvec, np.float64), np.asarray(tvec, np.float64), K, np.zeros(5))
    p = p.reshape(-1, 2)
    w, h = size
    return bool(p[:, 0].min() > margin and p[:, 1].min() > margin
                and p[:, 0].max() < w - margin and p[:, 1].max() < h - margin)


class FakeStereoRig:
    """StereoRig 와 같은 인터페이스의 가짜 스테레오 리그 (정답 K, 왜곡, R, T 를 알고 있음)."""

    def __init__(self, rig: RigProfile, board: BoardSpec, config_dir: Path = CONFIG_DIR,
                 seed: int | None = 0, true_K: dict | None = None, true_dist: dict | None = None,
                 true_R: np.ndarray | None = None, true_T: np.ndarray | None = None,
                 extrinsic_error: tuple[float, float] = (0.5, 3.0), pose_provider=None,
                 noise: float = 2.0, right_delay_ms: float = 0.0, drop_right_every: int = 0):
        """가짜 리그 설정.

        인자:
            rig: 리그 설정 (카메라 프로파일, 설계 간격·각도, 작업 거리).
            board: 그릴 체커보드.
            config_dir: 설정 폴더.
            seed: 난수 시드 (None 이면 매번 다름).
            true_K: {'left': K, 'right': K} 정답 카메라 행렬. None 이면 프로파일 근사값에서 조금 바꾼 값.
            true_dist: {'left': d, 'right': d} 정답 왜곡 계수. None 이면 약한 왜곡.
            true_R: 정답 회전 (왼쪽 → 오른쪽). None 이면 설계값에 extrinsic_error 만큼 오차를 더한 값.
            true_T: 정답 이동 (mm). None 이면 위와 같음.
            extrinsic_error: (각도 오차 °, 위치 오차 mm) — 설계값과 정답의 차이 (가이드가 근사값이어도 되는지 시험).
            pose_provider: 인자 없이 불러 (rvec, tvec)(왼쪽 카메라 기준) 또는 None 을 주는 함수 (가상의 손).
            noise: 영상 잡음 표준편차 (밝기).
            right_delay_ms: 오른쪽 프레임 수신 시각을 늦춤 (짝짓기 시험용).
            drop_right_every: n 이면 오른쪽 프레임을 n 번째마다 빠뜨림 (0 = 안 빠뜨림).
        """
        self.rig = rig  # 리그 설정
        self.profiles = {r: rig.camera_profile(r, config_dir) for r in ROLES}  # 역할별 프로파일
        self.board = board  # 그릴 보드
        self.rng = np.random.default_rng(seed)  # 난수 생성기
        self.image_size = self.profiles["left"].image_size  # (가로, 세로) — 같은 모델 전제
        self.color = {r: self.profiles[r].is_color for r in ROLES}  # 역할별 컬러 여부 (pixel_format 기준)
        self.noise = noise  # 영상 잡음
        self.pose_provider = pose_provider  # 가상의 손 (왼쪽 기준 자세)
        self.right_delay_ms = right_delay_ms  # 오른쪽 수신 지연 (ms)
        self.drop_right_every = drop_right_every  # 오른쪽 프레임 빠뜨리기 주기
        self.true_K = true_K or {}  # 정답 카메라 행렬
        self.true_dist = true_dist or {}  # 정답 왜곡 계수
        for i, r in enumerate(ROLES):
            if r not in self.true_K:
                K = self.profiles[r].approx_camera_matrix().copy()
                K[0, 0] *= 1.01 + 0.005 * i
                K[1, 1] = K[0, 0] * 1.0005
                K[0, 2] += 6 - 12 * i
                K[1, 2] += -4 + 7 * i
                self.true_K[r] = K
            if r not in self.true_dist:
                self.true_dist[r] = np.array([-0.08 + 0.02 * i, 0.12, 0.0005, -0.0003, 0.0])
        R0, T0 = rig.nominal_extrinsics()
        if true_R is None:
            ang = np.radians(extrinsic_error[0]) * self.rng.uniform(-1, 1, 3)
            true_R = cv2.Rodrigues(ang)[0] @ R0
        if true_T is None:
            true_T = T0 + extrinsic_error[1] * self.rng.uniform(-1, 1, 3)
        self.true_R = np.asarray(true_R, np.float64)  # 정답 회전 (왼쪽 → 오른쪽)
        self.true_T = np.asarray(true_T, np.float64).reshape(3)  # 정답 이동 (mm)
        self.pairer = FramePairer(rig.sync.max_pair_dt_ms)  # 짝짓기 (실제 리그와 같은 코드)
        self._open = False  # 열려 있는지
        self._lock = threading.Lock()  # 최신 프레임 보호
        self._grab_lock = threading.Lock()  # grab_pair 동시 호출 방지
        self._meta = {r: (0, None, 0, 0) for r in ROLES}  # 역할별 최신 (번호, 이미지, 시각, 0)
        self._n = 0  # 만든 프레임 수
        self._thread: threading.Thread | None = None  # 스트림 스레드
        self._stop = threading.Event()  # 스트림 종료 신호
        self.stream_error: str | None = None  # 스트림이 멈춘 이유

    # ------------------------------------------------------------------ 연결 (인터페이스 맞춤)
    def open(self) -> None:
        """연다 (실제로 할 일은 없음)."""
        self._open = True

    def close(self) -> None:
        """스트림을 멈추고 닫는다."""
        self.stop_stream()
        self._open = False

    def __enter__(self):
        """with 문 시작: 연다.

        반환:
            self.
        """
        self.open()
        return self

    def __exit__(self, *exc):
        """with 문 끝: 닫는다.

        인자:
            *exc: 쓰지 않음.
        """
        self.close()

    def info(self) -> dict[str, Any]:
        """리그와 두 가상 카메라 정보.

        반환:
            {rig, sync_mode, fake, left: {...}, right: {...}}.
        """
        w, h = self.image_size
        out = {"rig": self.rig.name, "sync_mode": "fake", "fake": True}
        for r in ROLES:
            rc = self.rig.cameras[r]
            a = self.profiles[r].acquisition
            out[r] = {"model": self.profiles[r].camera.model, "serial": rc.serial or f"FAKE-{r.upper()}",
                      "device_class": "fake", "width": w, "height": h, "pixel_format": a.pixel_format,
                      "exposure_us": a.exposure_us, "gain_db": a.gain_db, "offset_x": 0, "offset_y": 0}
        return out

    # ------------------------------------------------------------------ 영상 만들기
    def right_pose(self, rvec: np.ndarray, tvec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """왼쪽 기준 보드 자세를 정답 R, T 로 오른쪽 기준 자세로 바꾼다.

        인자:
            rvec: 왼쪽 기준 보드 회전 벡터.
            tvec: 왼쪽 기준 보드 위치 (mm).

        반환:
            (rvec, tvec) 오른쪽 기준.
        """
        Rb = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3))[0]
        R2 = self.true_R @ Rb
        t2 = self.true_R @ np.asarray(tvec, np.float64).reshape(3) + self.true_T
        return cv2.Rodrigues(R2)[0].reshape(3), t2

    def random_pose(self, max_tilt_deg: float = 35.0) -> tuple[np.ndarray, np.ndarray]:
        """두 화면 모두에 보드가 보이고 작업 거리 범위 안에 있는 무작위 자세 (왼쪽 기준).

        인자:
            max_tilt_deg: 최대 기울기 (°).

        반환:
            (rvec, tvec).

        예외:
            RuntimeError: 500번 시도해도 못 찾을 때 (보드가 너무 크거나 겹침 영역이 작음).
        """
        lo, hi = self.rig.rig.working_range_mm
        K = self.true_K["left"]
        bw = (self.board.inner_cols + 1) * self.board.square_mm
        w = self.image_size[0]
        f_lo, f_hi = K[0, 0] * bw / (hi * w), K[0, 0] * bw / (lo * w)   # 거리 범위에 해당하는 화면 비율
        for _ in range(500):
            rvec, tvec = random_pose(self.board, K, self.image_size, self.rng, max_tilt_deg=max_tilt_deg,
                                     fill=(f_lo, f_hi))
            if not (lo * 0.9 <= tvec[2] <= hi * 1.1):
                continue
            r2, t2 = self.right_pose(rvec, tvec)
            if _board_visible(self.board, r2, t2, self.true_K["right"], self.image_size):
                return rvec, tvec
        raise RuntimeError("두 화면 모두에 보이는 자세를 찾지 못했습니다.")

    def render_pair(self, rvec: np.ndarray, tvec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """왼쪽 기준 자세로 두 화면을 렌더링한다.

        인자:
            rvec: 왼쪽 기준 보드 회전 벡터.
            tvec: 왼쪽 기준 보드 위치 (mm).

        반환:
            (왼쪽 이미지, 오른쪽 이미지). 보드가 화면 밖이면 그 화면은 빈 배경. 프로파일이 컬러면 BGR 3채널.
        """
        out = []
        for r, (rv, tv) in (("left", (rvec, tvec)), ("right", self.right_pose(rvec, tvec))):
            K = self.true_K[r]
            if _board_visible(self.board, rv, tv, K, self.image_size, margin=-2000):
                img = render_board_view(self.board, K, rv, tv, self.image_size, dist=self.true_dist[r],
                                        noise=self.noise, rng=self.rng, color=self.color[r])
            else:
                img = blank_frame(self.image_size, self.color[r])
            out.append(img)
        return out[0], out[1]

    def grab_pair(self, pose: tuple[np.ndarray, np.ndarray] | None = None) -> FramePair:
        """한 쌍을 바로 만든다 (스트림 없이). pose 가 없으면 pose_provider, 그것도 없으면 무작위 자세.

        인자:
            pose: (rvec, tvec) 왼쪽 기준. None 이면 위 순서로 정한다.

        반환:
            FramePair (수신 시각은 지금, 오른쪽은 right_delay_ms 만큼 늦춤).

        예외:
            CameraNotOpenError: open() 전.
        """
        if not self._open:
            raise CameraNotOpenError("가짜 리그가 열려 있지 않습니다.")
        with self._grab_lock:
            if pose is None and self.pose_provider is not None:
                pose = self.pose_provider()
            if pose is None and self.pose_provider is not None:
                left = blank_frame(self.image_size, self.color["left"])
                right = blank_frame(self.image_size, self.color["right"])
            else:
                rvec, tvec = pose if pose is not None else self.random_pose()
                left, right = self.render_pair(rvec, tvec)
            self._n += 1
            now = time.monotonic_ns()
            return FramePair(pair_id=self._n, left=left, right=right, t_left_ns=now,
                             t_right_ns=now + int(self.right_delay_ms * 1e6))

    # ------------------------------------------------------------------ 스트림 (StereoRig 와 같은 사용법)
    def start_stream(self) -> None:
        """두 대가 한 포트를 나눠 쓸 때의 자동 속도로 쌍을 만드는 스트림 스레드를 시작한다."""
        if self._thread is not None:
            return
        self._stop.clear()
        self.stream_error = None
        period = 1.0 / min(plan_speed(self.profiles["left"], len(self.profiles)).fps, FakeCamera.max_fps)

        def run():
            """스트림 스레드 본체: 쌍을 만들어 역할별 최신 프레임으로 보관한다."""
            while not self._stop.is_set():
                try:
                    p = self.grab_pair()
                except Exception as e:
                    self.stream_error = f"가상 스테레오 영상 생성 실패: {e}"
                    return
                with self._lock:
                    lid = self._meta["left"][0] + 1
                    self._meta["left"] = (lid, p.left, p.t_left_ns, 0)
                    if not (self.drop_right_every and lid % self.drop_right_every == 0):
                        rid = self._meta["right"][0] + 1
                        self._meta["right"] = (rid, p.right, p.t_right_ns, 0)
                time.sleep(period)

        self._thread = threading.Thread(target=run, name="fake-stereo", daemon=True)
        self._thread.start()

    def stop_stream(self) -> None:
        """스트림 스레드를 멈춘다."""
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=3)
        self._thread = None

    def frame_counts(self) -> dict[str, int]:
        """카메라별로 지금까지 받은 프레임 번호 (StereoRig 와 같은 인터페이스).

        반환:
            {'left': 번호, 'right': 번호}.
        """
        with self._lock:
            return {r: int(self._meta[r][0]) for r in ROLES}

    def latest_pair(self) -> FramePair | None:
        """두 가상 카메라의 최신 프레임으로 새 짝을 만든다 (StereoRig.latest_pair 와 같음).

        반환:
            FramePair 또는 None.
        """
        with self._lock:
            ml, mr = self._meta["left"], self._meta["right"]
        return self.pairer.offer(ml, mr)
