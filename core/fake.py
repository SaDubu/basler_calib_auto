"""카메라 없이 개발/테스트하기 위한 가짜 카메라.

Camera 와 같은 인터페이스를 제공한다.
- 이미지 폴더 모드: 폴더의 이미지를 순서대로 돌려준다.
- 합성 모드: 체커보드를 무작위 위치/기울기로 렌더링한 이미지를 만든다.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .base import CameraBase
from .errors import CameraNotOpenError, GrabError
from .profile import BoardSpec, CameraProfile

IMG_EXTS = {".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg"}


# 컬러 가짜 영상의 색 (BGR): 약간 따뜻한 흰 종이, 검은 잉크, 푸른 회색 배경.
PAPER_BGR = (212, 226, 236)
INK_BGR = (32, 26, 24)
BACKGROUND_BGR = (120, 96, 70)


def blank_frame(size: tuple[int, int], color: bool = False) -> np.ndarray:
    """보드가 없는 빈 화면 (배경색만).

    인자:
        size: 이미지 크기 (가로, 세로) px.
        color: True 면 (H, W, 3) BGR 배경, False 면 (H, W) 흑백 90.

    반환:
        uint8 이미지.
    """
    w, h = size
    if color:
        return np.full((h, w, 3), BACKGROUND_BGR, np.uint8)
    return np.full((h, w), 90, np.uint8)


def render_board_view(
    board: BoardSpec,
    K: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    size: tuple[int, int],
    dist: np.ndarray | None = None,
    noise: float = 2.0,
    rng: np.random.Generator | None = None,
    color: bool = False,
) -> np.ndarray:
    """주어진 포즈로 체커보드를 투영한 8bit 이미지를 만든다 (테스트용). color=True 면 BGR 컬러.

    보드 좌표계: 첫 내부 코너가 원점, 단위 mm. 바깥 테두리 한 칸 + 흰 여백 포함.

    인자:
        board: 체커보드 사양 (BoardSpec: 내부 코너 수, 칸 크기 mm).
        K: 카메라 행렬 3x3 (fx, fy, cx, cy 단위 px). 캘리브레이션 전에는 프로파일의 근사 행렬.
        rvec: 회전 벡터 (Rodrigues, 3개 값, 단위 rad). 보드 좌표계 → 카메라 좌표계.
        tvec: 이동 벡터 (3개 값, 단위 mm). 카메라에서 본 보드 원점 위치.
        size: 이미지 크기 (가로, 세로) px.
        dist: 왜곡 계수 (k1, k2, p1, p2, k3). None 이면 왜곡 없음.
        noise: 가우시안 잡음 표준편차 (밝기 단위). 0 이면 잡음 없음.
        rng: 잡음용 난수 생성기. None 이면 새로 만든다.
        color: True 면 컬러 카메라 흉내 (약간 따뜻한 흰 종이 + 푸른 배경, (H, W, 3) BGR).

    반환:
        흑백이면 (H, W) uint8, color=True 면 (H, W, 3) uint8 BGR 이미지.

    사용 예:
        img = render_board_view(board, K, rvec, tvec, (2592, 1944))
    """
    w, h = size
    sq = board.square_mm
    cols, rows = board.inner_cols + 1, board.inner_rows + 1  # 칸 수
    ppm = 4.0  # 텍스처 해상도 (px/mm)
    margin = sq  # 흰 여백
    tw = int(round((cols * sq + 2 * margin) * ppm))
    th = int(round((rows * sq + 2 * margin) * ppm))
    tex = np.full((th, tw, 3) if color else (th, tw), 230, np.uint8)
    if color:
        tex[:] = PAPER_BGR
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                x0 = int(round((margin + c * sq) * ppm))
                y0 = int(round((margin + r * sq) * ppm))
                x1 = int(round((margin + (c + 1) * sq) * ppm))
                y1 = int(round((margin + (r + 1) * sq) * ppm))
                tex[y0:y1, x0:x1] = INK_BGR if color else 25
    # 텍스처 픽셀 -> 보드 mm 좌표 (첫 내부 코너 = 원점)
    off = margin + sq
    tex_corners = np.array([[0, 0], [tw, 0], [tw, th], [0, th]], np.float32)
    board_mm = tex_corners / ppm - off
    obj = np.hstack([board_mm, np.zeros((4, 1), np.float32)]).astype(np.float32)
    img_pts, _ = cv2.projectPoints(obj, rvec, tvec, K, np.zeros(5))
    H = cv2.getPerspectiveTransform(tex_corners, img_pts.reshape(4, 2).astype(np.float32))
    out = cv2.warpPerspective(tex, H, (w, h), flags=cv2.INTER_AREA,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=BACKGROUND_BGR if color else 90)
    if dist is not None and np.any(dist):
        # 왜곡 적용: 출력 픽셀 -> 이상적 픽셀 좌표를 계산해서 remap
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        pts = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, K, dist, P=K).reshape(h, w, 2)
        out = cv2.remap(out, und[..., 0], und[..., 1], cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=BACKGROUND_BGR if color else 90)
    if noise > 0:
        rng = rng or np.random.default_rng()
        out = np.clip(out.astype(np.float32) + rng.normal(0, noise, out.shape), 0, 255).astype(np.uint8)
    return out


def random_pose(
    board: BoardSpec,
    K: np.ndarray,
    size: tuple[int, int],
    rng: np.random.Generator,
    max_tilt_deg: float = 40.0,
    fill: tuple[float, float] = (0.35, 0.6),
) -> tuple[np.ndarray, np.ndarray]:
    """보드 전체가 화면 안에 들어오는 무작위 포즈 (rvec, tvec).

    인자:
        board: 체커보드 사양 (BoardSpec: 내부 코너 수, 칸 크기 mm).
        K: 카메라 행렬 3x3 (fx, fy, cx, cy 단위 px). 캘리브레이션 전에는 프로파일의 근사 행렬.
        size: 이미지 크기 (가로, 세로) px.
        rng: 난수 생성기 (numpy Generator). 같은 시드면 같은 결과.
        max_tilt_deg: 좌우/상하 기울기 최대값 (°).
        fill: 보드 폭이 화면 폭에서 차지할 비율 범위 (최소, 최대).

    반환:
        (rvec, tvec) — 바깥 칸까지 화면 안에 들어오는 자세.

    예외:
        RuntimeError: 200번 시도해도 맞는 자세가 없을 때.
    """
    w, h = size
    bw = (board.inner_cols - 1) * board.square_mm
    bh = (board.inner_rows - 1) * board.square_mm
    center = np.array([bw / 2, bh / 2, 0.0])
    for _ in range(200):
        tilt_x = np.deg2rad(rng.uniform(-max_tilt_deg, max_tilt_deg))
        tilt_y = np.deg2rad(rng.uniform(-max_tilt_deg, max_tilt_deg))
        roll = np.deg2rad(rng.uniform(-15, 15))
        R = (cv2.Rodrigues(np.array([tilt_x, 0, 0]))[0]
             @ cv2.Rodrigues(np.array([0, tilt_y, 0]))[0]
             @ cv2.Rodrigues(np.array([0, 0, roll]))[0])
        frac = rng.uniform(*fill)
        z = K[0, 0] * (bw + 2 * board.square_mm) / (frac * w)
        u = rng.uniform(0.08, 0.92) * w
        v = rng.uniform(0.08, 0.92) * h
        c_cam = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
        t = c_cam - R @ center
        rvec = cv2.Rodrigues(R)[0]
        # 바깥 칸 포함 전체가 화면 안에 있는지 확인
        sq = board.square_mm
        corners = np.array([[-2 * sq, -2 * sq, 0], [bw + 2 * sq, -2 * sq, 0],
                            [bw + 2 * sq, bh + 2 * sq, 0], [-2 * sq, bh + 2 * sq, 0]])
        p, _ = cv2.projectPoints(corners, rvec, t, K, np.zeros(5))
        p = p.reshape(-1, 2)
        if (p[:, 0].min() > 5 and p[:, 1].min() > 5 and p[:, 0].max() < w - 5
                and p[:, 1].max() < h - 5):
            return rvec.reshape(3), t.reshape(3)
    raise RuntimeError("화면 안에 들어오는 포즈를 찾지 못했습니다.")


class FakeCamera(CameraBase):
    """Camera 와 같은 인터페이스(CameraBase)의 가짜 카메라."""
    max_fps = 20.0  # 합성 영상을 만드는 최대 속도 (fps, PC 부담을 줄이려고 둔 값)

    def __init__(
        self,
        profile: CameraProfile,
        image_dir: str | Path | None = None,
        board: BoardSpec | None = None,
        seed: int | None = 0,
        true_K: np.ndarray | None = None,
        true_dist: np.ndarray | None = None,
        pose_provider=None,
        device: dict | None = None,
        reuse_same_pose: bool = False,
    ):
        """가짜 카메라 설정: 이미지 폴더 또는 보드(합성), 실제 K/왜곡, 자세 공급 함수(pose_provider), 표시용 장치 정보.

        인자:
            profile: 카메라 프로파일 (CameraProfile). None 이면 기본값/현재 값을 쓴다.
            image_dir: 이 폴더의 이미지를 차례로 돌려준다 (지정하면 합성 모드보다 우선).
            board: 합성 모드에서 그릴 보드.
            seed: 난수 시드. None 이면 매번 다른 값.
            true_K: 합성에 쓸 '진짜' 카메라 행렬. None 이면 프로파일의 근사 행렬.
            true_dist: 합성에 쓸 '진짜' 왜곡 계수. None 이면 왜곡 없음.
            pose_provider: 인자 없이 불러서 (rvec, tvec) 또는 None 을 돌려주는 함수. None 을 돌려주면 보드 없는 화면.
            device: 화면에 보여줄 장치 정보 (임시 카메라 목록 항목: model, serial, ip).
            reuse_same_pose: True 면 pose_provider 가 지난번과 같은 자세를 주면 다시 그리지 않고 지난 영상을 쓴다
                (멀티 뷰에서 가상 카메라 여러 대를 띄울 때 CPU 절약용).

        사용 예:
            cam = FakeCamera(load_profile(), board=load_board())
            with cam: img = cam.grab()
        """
        super().__init__(profile)  # 프로파일, 최신 프레임 보관함, 스트림 표시, stream_error
        self.image_dir = Path(image_dir) if image_dir else None  # 이미지 폴더 모드일 때 폴더
        self.board = board  # 합성 모드에서 그릴 보드
        self.rng = np.random.default_rng(seed)  # 잡음·무작위 자세용 난수 생성기
        self.true_K = true_K if true_K is not None else profile.approx_camera_matrix()  # 합성에 쓰는 '진짜' 카메라 행렬
        self.true_dist = true_dist  # 합성에 쓰는 '진짜' 왜곡 계수
        # pose_provider() -> (rvec, tvec) 또는 None. 지정하면 그 포즈로 보드를 렌더링한다
        # (가이드 화면 시뮬레이션용: 사람이 보드를 들고 움직이는 것을 흉내냄)
        self.pose_provider = pose_provider  # 보드 자세 (rvec, tvec) 를 주는 함수 (가상의 손)
        # 임시(가짜) 카메라 목록에서 고른 장치 정보 (모델/시리얼/IP 표시용)
        self.device = dict(device or {})  # 임시 카메라 목록에서 고른 장치 정보
        self._files: list[Path] = []  # 이미지 폴더 모드의 파일 목록
        self._idx = 0  # 다음에 돌려줄 파일 순번
        self._open = False  # 열려 있는지
        self._grab_lock = threading.Lock()  # grab() 동시 호출 방지 (난수 생성기 공유)
        self.reuse_same_pose = reuse_same_pose  # 같은 자세면 지난 영상을 다시 쓸지
        self._pose_cache: tuple[bytes, np.ndarray] | None = None  # (자세 바이트, 그린 영상)
        self.trigger_source: str | None = None  # None = 연속(free run), 'Software' / 'Line1' 등 = 트리거 한 번에 한 장
        self._trigger = threading.Event()  # 소프트웨어 트리거 신호

    def open(self) -> None:
        """이미지 폴더 모드면 파일 목록을 읽고, 아니면 보드가 있는지 확인한다.

        예외:
            GrabError: 폴더에 이미지가 없을 때. ValueError: image_dir 와 board 가 둘 다 없을 때.
        """
        if self.image_dir:
            self._files = sorted(p for p in self.image_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
            if not self._files:
                raise GrabError(f"이미지가 없습니다: {self.image_dir}")
        elif self.board is None:
            raise ValueError("image_dir 또는 board 중 하나가 필요합니다.")
        self._open = True
        self.use_max_speed()

    def close(self) -> None:
        """스트림을 멈추고 닫는다."""
        self.stop_stream()
        self._open = False

    @property
    def is_open(self) -> bool:
        """열려 있는지.

        반환:
            열려 있으면 True.
        """
        return self._open

    def apply_profile(self, profile: CameraProfile | None = None) -> None:
        """프로파일을 바꾼다 (실제 카메라와 인터페이스를 맞추기 위한 것).

        인자:
            profile: 새 프로파일. None 이면 그대로.
        """
        if profile is not None:
            self.profile = profile

    def set_exposure(self, us: float) -> None:
        """노출 값만 기록한다 (영상에는 영향 없음).

        인자:
            us: 노출 시간 (µs).
        """
        self.profile.acquisition.exposure_us = us

    def set_gain(self, db: float) -> None:
        """게인 값만 기록한다 (영상에는 영향 없음).

        인자:
            db: 게인 (dB).
        """
        self.profile.acquisition.gain_db = db

    def set_frame_rate(self, fps: float) -> None:
        """합성 스트림의 프레임 속도를 바꾼다 (다음 스트림 시작부터 적용).

        인자:
            fps: 프레임 속도 (fps).
        """
        self.profile.acquisition.frame_rate = float(fps)

    def max_frame_rate(self) -> float | None:
        """합성 영상을 만드는 최대 속도.

        반환:
            fps.
        """
        return self.max_fps

    def set_roi(self, x: int, y: int, w: int, h: int) -> None:  # noqa: ARG002
        """아무것도 하지 않는다 (인터페이스 맞춤용).

        인자:
            x: ROI 왼쪽 위 x (px).
            y: ROI 왼쪽 위 y (px).
            w: ROI 가로 크기 (px).
            h: ROI 세로 크기 (px).
        """
        pass

    def info(self) -> dict[str, Any]:
        """카메라 정보. 임시 카메라 목록에서 고른 장치면 그 모델/시리얼/IP 를 보여준다.

        반환:
            {model, serial, ip, device_class='fake', width, height, source}.
        """
        d = self.device
        return {"model": d.get("model") or "FakeCamera", "serial": d.get("serial") or "FAKE-0001",
                "ip": d.get("ip"), "device_class": "fake",
                "width": self.profile.sensor.width, "height": self.profile.sensor.height,
                "source": str(self.image_dir) if self.image_dir else "synthetic"}

    def current_settings(self) -> dict[str, Any]:
        """결과 파일에 기록할 설정값 (가짜 카메라 표시 포함).

        반환:
            {fake: True, pixel_format, exposure_us, gain_db, frame_rate}.
        """
        return {"fake": True, **self.profile.to_dict()["acquisition"]}

    def grab(self, timeout_ms: int = 2000) -> np.ndarray:  # noqa: ARG002
        """한 장을 만든다: 폴더 이미지를 차례로, 또는 pose_provider/무작위 자세로 보드를 렌더링한다.

        인자:
            timeout_ms: 쓰지 않음 (Camera 와 인터페이스를 맞추기 위한 인자).

        반환:
            (H, W) uint8 흑백 또는 (H, W, 3) uint8 BGR (프로파일 pixel_format 이 컬러일 때).

        예외:
            CameraNotOpenError: open() 전. GrabError: 이미지 파일을 읽지 못했을 때.
        """
        if not self._open:
            raise CameraNotOpenError("카메라가 열려 있지 않습니다.")
        with self._grab_lock:
            return self._grab_unlocked()

    def _grab_unlocked(self) -> np.ndarray:
        """grab() 본체 (잠금은 grab 이 잡는다).

        반환:
            (H, W) uint8 흑백 또는 (H, W, 3) uint8 BGR 이미지.

        예외:
            GrabError: 이미지 파일을 읽지 못했을 때.
        """
        if self.image_dir:
            p = self._files[self._idx % len(self._files)]
            self._idx += 1
            color = self.profile.is_color
            img = cv2.imread(str(p), cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise GrabError(f"이미지를 읽지 못했습니다: {p}")
            return img
        pose = self.pose_provider() if self.pose_provider else None
        if pose is None and self.pose_provider is not None:
            return blank_frame(self.profile.image_size, self.profile.is_color)
        rvec, tvec = pose if pose is not None else random_pose(
            self.board, self.true_K, self.profile.image_size, self.rng)
        key = None
        if self.reuse_same_pose and pose is not None:
            key = np.concatenate([np.ravel(rvec), np.ravel(tvec)]).astype(np.float64).tobytes()
            if self._pose_cache is not None and self._pose_cache[0] == key:
                return self._pose_cache[1]
        img = render_board_view(self.board, self.true_K, rvec, tvec, self.profile.image_size,
                                dist=self.true_dist, rng=self.rng, color=self.profile.is_color)
        if key is not None:
            self._pose_cache = (key, img)
        return img

    def start_stream(self) -> None:
        """frame_rate 간격으로 grab() 을 반복하는 스트림 스레드를 시작한다."""
        if self._stream_thread is not None:
            return
        self._stream_stop.clear()
        self.stream_error = None

        def run():
            """스트림 스레드 본체: 만든 프레임을 최신 프레임으로 보관한다. 만들기에 실패하면 stream_error 를 남기고 끝낸다.
            트리거 모드면 트리거가 올 때만 한 장 만든다 (외부 신호는 가상 카메라에 없으므로 오지 않는다).
            """
            while not self._stream_stop.is_set():
                if self.trigger_source is not None:
                    if not self._trigger.wait(0.1):
                        continue
                    self._trigger.clear()
                    if self._stream_stop.is_set():
                        return
                try:
                    img = self.grab()
                except Exception as e:
                    self.stream_error = f"가상 카메라 영상 생성 실패: {e}"
                    return
                self._frames.put(img, time.monotonic_ns())
                if self.trigger_source is None:
                    # 매번 다시 읽어서 스트림 중 set_frame_rate 도 바로 반영된다
                    self._stream_stop.wait(1.0 / max(self.profile.acquisition.frame_rate, 0.1))

        self._stream_thread = threading.Thread(target=run, daemon=True)
        self._stream_thread.start()

    def stop_stream(self) -> None:
        """스트림 스레드를 멈춘다."""
        self._join_stream_thread()

    # ------------------------------------------------------------------ 트리거 (실제 카메라 흉내)
    def set_free_run(self) -> None:
        """트리거를 끄고 frame_rate 대로 계속 만든다."""
        self.trigger_source = None
        self._trigger.clear()

    def set_trigger(self, source: str, activation: str = "RisingEdge") -> None:  # noqa: ARG002
        """트리거가 올 때만 한 장씩 만든다. 'Software' 는 software_trigger() 로, 외부 신호(Line*)는 가상 카메라에 없다.

        인자:
            source: 'Software' / 'Line1' 등.
            activation: 쓰지 않음 (인터페이스 맞춤).
        """
        self.trigger_source = source
        self._trigger.clear()

    def software_trigger(self) -> None:
        """소프트웨어 트리거 한 번 (스트림 중이면 한 장 만든다).

        예외:
            CameraNotOpenError: 열려 있지 않을 때. GrabError: 소프트웨어 트리거 모드가 아닐 때.
        """
        if not self._open:
            raise CameraNotOpenError("카메라가 열려 있지 않습니다.")
        if self.trigger_source != "Software":
            raise GrabError("소프트웨어 트리거 모드가 아닙니다.")
        self._trigger.set()
