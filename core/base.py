"""카메라 공통 부모 클래스와 최신 프레임 보관함.

실제 카메라(Camera)와 가짜 카메라(FakeCamera)가 같은 인터페이스를 갖도록 CameraBase 를 상속한다.
나중에 다른 종류의 카메라(USB3, 다른 회사 SDK, 녹화 파일 재생 등)를 추가할 때도 이 클래스를 상속하면
모노·스테레오·멀티 뷰 화면을 그대로 쓸 수 있다.

    class MyCamera(CameraBase):
        def open(self): ...
        def grab(self, timeout_ms=2000): ...
        ...
"""
from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from .errors import CameraError, GrabError
from .frame_speed import plan_speed
from .profile import CameraProfile


class FrameBuffer:
    """스트림 스레드가 넣고 화면/처리 스레드가 읽는 '최신 프레임 한 장' 보관함 (스레드 안전).

    최신 프레임만 남기므로 처리 쪽이 느려도 프레임이 쌓이지 않는다 (메모리·지연이 늘지 않음).
    """

    def __init__(self):
        """빈 보관함을 만든다."""
        self._lock = threading.Lock()  # 아래 값들 보호
        self._image: np.ndarray | None = None  # 가장 최근 프레임
        self._id = 0  # 프레임 번호 (새 프레임마다 +1)
        self._recv_ns = 0  # 최신 프레임을 PC 가 받은(만든) 시각 (ns)
        self._cam_ts = 0  # 최신 프레임의 카메라 타임스탬프 (tick, 없으면 0)

    def put(self, image: np.ndarray, recv_ns: int, cam_ts: int = 0) -> None:
        """새 프레임을 넣는다 (이전 프레임은 버린다).

        인자:
            image: 프레임 이미지.
            recv_ns: 받은 시각 (ns).
            cam_ts: 카메라 타임스탬프 (없으면 0).
        """
        with self._lock:
            self._image = image
            self._id += 1
            self._recv_ns = recv_ns
            self._cam_ts = cam_ts

    def latest(self) -> tuple[int, np.ndarray | None]:
        """(프레임 번호, 이미지). 아직 없으면 (0, None).

        반환:
            (프레임 번호, 이미지).
        """
        with self._lock:
            return self._id, self._image

    def latest_meta(self) -> tuple[int, np.ndarray | None, int, int]:
        """최신 프레임과 시각 정보.

        반환:
            (프레임 번호, 이미지, 받은 시각 ns, 카메라 타임스탬프). 아직 없으면 (0, None, 0, 0).
        """
        with self._lock:
            return self._id, self._image, self._recv_ns, self._cam_ts

    def wait_new(self, timeout_ms: int) -> np.ndarray:
        """지금 번호 다음의 새 프레임이 들어올 때까지 기다린다.

        인자:
            timeout_ms: 최대 대기 시간 (ms).

        반환:
            새 프레임 이미지.

        예외:
            GrabError: 시간 안에 새 프레임이 없을 때.
        """
        start_id, _ = self.latest()
        t_end = time.monotonic() + timeout_ms / 1000
        while time.monotonic() < t_end:
            fid, img = self.latest()
            if fid != start_id and img is not None:
                return img
            time.sleep(0.005)
        raise GrabError("스트림에서 새 프레임을 받지 못했습니다 (타임아웃)")


class CameraBase(ABC):
    """모든 카메라의 공통 부모. 연결·설정·촬영·스트림 인터페이스와 최신 프레임 보관을 정의한다.

    자식 클래스가 구현할 것: open, close, is_open, apply_profile, set_exposure, set_gain, set_roi,
    set_frame_rate, info, current_settings, grab, start_stream, stop_stream.
    공통으로 제공: with 문, use_max_speed (프레임 속도 자동), latest_frame, latest_frame_meta, is_streaming, incomplete_frames, stream_error.
    """

    def __init__(self, profile: CameraProfile):
        """공통 상태(프로파일, 최신 프레임 보관함, 스트림 스레드 표시)를 준비한다.

        인자:
            profile: 카메라 프로파일.
        """
        self.profile = profile  # 적용할 카메라 프로파일
        self._frames = FrameBuffer()  # 최신 프레임 보관함
        self._stream_thread: threading.Thread | None = None  # 연속 취득 스레드 (스트림 중이 아니면 None)
        self._stream_stop = threading.Event()  # 스트림 스레드 종료 신호
        self.stream_error: str | None = None  # 스트림이 멈춘 이유 (케이블/전원 끊김 등). 정상이면 None
        self.incomplete_frames = 0  # 취득 실패(불완전 프레임) 수
        self.link_share = 1  # 네트워크 포트를 함께 쓰는 카메라 수 (여러 대를 여는 쪽이 open() 전에 정한다)
        self._link_fps: float | None = None  # 네트워크가 감당하는 속도 (use_max_speed 가 정함)

    # ------------------------------------------------------------------ with 문
    def __enter__(self):
        """with 문 시작: 카메라를 연다.

        반환:
            self (열린 카메라).
        """
        self.open()
        return self

    def __exit__(self, *exc):
        """with 문 끝: 카메라를 닫는다.

        인자:
            *exc: with 블록에서 난 예외 정보 (쓰지 않음).
        """
        self.close()

    # ------------------------------------------------------------------ 최신 프레임 (공통)
    @property
    def is_streaming(self) -> bool:
        """스트림 스레드가 돌고 있는지.

        반환:
            스트림 중이면 True.
        """
        return self._stream_thread is not None

    def latest_frame(self) -> tuple[int, np.ndarray | None]:
        """(프레임 번호, 이미지). 아직 프레임이 없으면 (0, None).

        반환:
            (프레임 번호, 이미지). 번호는 새 프레임마다 1씩 증가.
        """
        return self._frames.latest()

    def latest_frame_meta(self) -> tuple[int, np.ndarray | None, int, int]:
        """최신 프레임과 그 시각 정보 (스테레오 짝짓기용).

        반환:
            (프레임 번호, 이미지, PC 수신 시각 ns, 카메라 타임스탬프 tick). 아직 없으면 (0, None, 0, 0).
        """
        return self._frames.latest_meta()

    def _wait_new_frame(self, timeout_ms: int) -> np.ndarray:
        """스트림 중에 새 프레임이 들어올 때까지 기다려서 돌려준다.

        인자:
            timeout_ms: 최대 대기 시간 (ms).

        반환:
            새 프레임 이미지.

        예외:
            GrabError: 시간 안에 새 프레임이 없을 때.
        """
        return self._frames.wait_new(timeout_ms)

    def _join_stream_thread(self) -> bool:
        """스트림 스레드에 종료 신호를 보내고 끝날 때까지(최대 3초) 기다린다.

        반환:
            멈춘 스레드가 있었으면 True, 원래 스트림 중이 아니었으면 False.
        """
        if self._stream_thread is None:
            return False
        self._stream_stop.set()
        self._stream_thread.join(timeout=3)
        self._stream_thread = None
        return True

    # ------------------------------------------------------------------ 자식이 구현할 것
    @abstractmethod
    def open(self) -> None:
        """카메라를 열고 프로파일 설정을 적용한다."""

    @abstractmethod
    def close(self) -> None:
        """스트림을 멈추고 카메라를 닫는다."""

    @property
    @abstractmethod
    def is_open(self) -> bool:
        """카메라가 열려 있는지.

        반환:
            열려 있으면 True.
        """

    @abstractmethod
    def apply_profile(self, profile: CameraProfile | None = None) -> None:
        """프로파일 설정(픽셀 포맷, 노출, 게인, 프레임 속도 등)을 카메라에 적용한다.

        인자:
            profile: 새 프로파일. None 이면 현재 프로파일.
        """

    @abstractmethod
    def set_exposure(self, us: float) -> None:
        """노출 시간을 바꾼다.

        인자:
            us: 노출 시간 (µs).
        """

    @abstractmethod
    def set_gain(self, db: float) -> None:
        """게인을 바꾼다.

        인자:
            db: 게인 (dB).
        """

    @abstractmethod
    def set_roi(self, x: int, y: int, w: int, h: int) -> None:
        """관심 영역(ROI)을 정한다.

        인자:
            x: 왼쪽 위 x (px).
            y: 왼쪽 위 y (px).
            w: 가로 크기 (px).
            h: 세로 크기 (px).
        """

    @abstractmethod
    def set_frame_rate(self, fps: float) -> None:
        """프레임 속도를 바꾼다. 보통은 직접 부르지 않고 use_max_speed 가 정하게 둔다.

        인자:
            fps: 프레임 속도 (fps).
        """

    def use_max_speed(self) -> None:
        """프레임이 깨지지 않는 가장 빠른 속도와 그에 맞는 패킷 간 지연을 건다 (카메라를 열 때 자동으로 부른다).
        기종(영상 크기)과 link_share(포트를 함께 쓰는 대수)로 계산한다. 실제 속도는 profile.acquisition.frame_rate 에 남는다.
        """
        plan = plan_speed(self.profile, self.link_share)
        self.set_inter_packet_delay(round(plan.packet_delay_ns / self.delay_tick_ns()))
        self.set_frame_rate(plan.fps)
        self._link_fps = plan.fps
        self.refresh_frame_rate()

    def refresh_frame_rate(self) -> None:
        """지금 설정(노출 등)으로 실제로 나오는 속도를 프로파일에 다시 적는다. 노출을 바꾼 뒤에 부른다."""
        if self._link_fps is None:
            return
        limit = self.max_frame_rate()
        self.profile.acquisition.frame_rate = min(self._link_fps, limit) if limit else self._link_fps

    def max_frame_rate(self) -> float | None:
        """카메라가 지금 설정으로 낼 수 있는 최대 속도. 알 수 있는 카메라가 덮어쓴다.

        반환:
            fps. 모르면 None.
        """
        return None

    def delay_tick_ns(self) -> float:
        """패킷 간 지연 1 틱의 길이. 모델마다 다른 카메라가 덮어쓴다.

        반환:
            나노초 (기본: ace Classic 의 8 ns).
        """
        return 8.0

    def setting_limits(self) -> dict[str, tuple[float, float]]:
        """이 카메라가 지금 받아들이는 촬영 설정 범위. 범위를 알 수 있는 카메라가 덮어쓴다.

        반환:
            {'exposure_us' / 'gain_db': (최소, 최대)}. 모르는 항목은 뺀다 (기본: 빈 dict).
        """
        return {}

    def set_inter_packet_delay(self, ticks: int) -> None:  # noqa: B027 (GigE 가 아닌 카메라는 할 일이 없다)
        """GigE 패킷 간 지연(GevSCPD)을 바꾼다. 여러 대가 한 네트워크 카드를 나눠 쓸 때 전송 속도를 나눈다.
        GigE 가 아닌 카메라(가상 카메라 등)는 아무것도 하지 않는다.

        인자:
            ticks: 패킷 간 지연 (카메라 틱, 1 틱의 길이는 delay_tick_ns).
        """

    @abstractmethod
    def info(self) -> dict[str, Any]:
        """카메라 정보 (모델, 시리얼, IP, 해상도 등).

        반환:
            정보 dict.
        """

    @abstractmethod
    def current_settings(self) -> dict[str, Any]:
        """결과 파일에 기록할 현재 설정값.

        반환:
            설정 dict.
        """

    @abstractmethod
    def grab(self, timeout_ms: int = 2000) -> np.ndarray:
        """프레임 한 장을 받는다 (스트림 중이면 새 최신 프레임).

        인자:
            timeout_ms: 최대 대기 시간 (ms).

        반환:
            (H, W) 흑백 또는 (H, W, 3) BGR 이미지.
        """

    @abstractmethod
    def start_stream(self) -> None:
        """백그라운드 연속 취득을 시작한다 (latest_frame 으로 읽는다)."""

    @abstractmethod
    def stop_stream(self) -> None:
        """연속 취득을 멈춘다."""

    # ------------------------------------------------------------------ 트리거 (기본: 지원 안 함)
    def set_free_run(self) -> None:
        """트리거를 끄고 frame_rate 대로 계속 찍는다. 트리거를 지원하는 카메라가 덮어쓴다.

        예외:
            CameraError: 이 카메라 종류가 지원하지 않을 때.
        """
        raise CameraError(f"{type(self).__name__} 는 실행 방식 바꾸기(트리거)를 지원하지 않습니다.")

    def set_trigger(self, source: str, activation: str = "RisingEdge") -> None:
        """한 장씩 트리거로 찍게 한다. 트리거를 지원하는 카메라가 덮어쓴다.

        인자:
            source: 'Software'(PC 명령) / 'Line1' 등 외부 신호.
            activation: 외부 신호 기준 ('RisingEdge' / 'FallingEdge').

        예외:
            CameraError: 이 카메라 종류가 지원하지 않을 때.
        """
        raise CameraError(f"{type(self).__name__} 는 트리거를 지원하지 않습니다.")

    def software_trigger(self) -> None:
        """소프트웨어 트리거를 한 번 보낸다. 트리거를 지원하는 카메라가 덮어쓴다.

        예외:
            CameraError: 이 카메라 종류가 지원하지 않을 때.
        """
        raise CameraError(f"{type(self).__name__} 는 소프트웨어 트리거를 지원하지 않습니다.")
