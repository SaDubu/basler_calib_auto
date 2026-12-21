"""여러 카메라 묶음의 공통 부모 (스테레오 리그, 멀티 카메라 뷰가 상속).

카메라 묶음이 공통으로 하는 일(모두 닫기, 스트림 시작/정지, 프레임 수·끊김 확인)을 한 곳에 둔다.
스테레오(StereoRig)는 여기에 시리얼 확인·동기화·짝짓기를 더하고,
멀티 뷰(MultiCamera)는 최대 8대를 슬롯으로 관리하며 한 대가 실패해도 나머지는 계속 쓰게 한다.
"""
from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)


class CameraGroup:
    """카메라 여러 대를 이름(키)으로 묶는다. self.cams = {키: 카메라(CameraBase)}.

    자식 클래스가 open() 을 구현한다. 나머지(닫기, 스트림, 상태 확인)는 공통으로 쓴다.
    """

    def __init__(self):
        """빈 묶음을 만든다."""
        self.cams: dict[str, Any] = {}  # 키(역할 'left' / 슬롯 번호 등) → 카메라 객체
        self.stream_error: str | None = None  # 한 대라도 끊겼을 때 이유 (자식 클래스가 채운다)

    def open(self) -> None:
        """카메라들을 연다 (자식 클래스가 구현).

        예외:
            NotImplementedError: 자식 클래스가 구현하지 않았을 때.
        """
        raise NotImplementedError

    def close(self) -> None:
        """스트림을 멈추고 모든 카메라를 닫는다 (닫기 오류는 기록만 하고 계속)."""
        self.stop_stream()
        for cam in self.cams.values():
            try:
                cam.close()
            except Exception as e:  # 이미 빠진 카메라 등
                log.warning("카메라 닫기 오류 (무시): %s", e)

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
            *exc: with 블록에서 난 예외 정보 (쓰지 않음).
        """
        self.close()

    def start_stream(self) -> None:
        """열린 카메라들의 스트림을 시작한다."""
        for cam in self.cams.values():
            if cam.is_open:
                cam.start_stream()

    def stop_stream(self) -> None:
        """모든 카메라 스트림을 멈춘다 (오류는 기록만 하고 계속)."""
        for cam in self.cams.values():
            try:
                cam.stop_stream()
            except Exception as e:
                log.warning("스트림 정지 오류 (무시): %s", e)

    def frame_counts(self) -> dict[str, int]:
        """카메라별로 지금까지 받은 프레임 번호 (0 이면 아직 한 장도 안 들어온 것).

        반환:
            {키: 번호}.
        """
        return {key: int(cam.latest_frame_meta()[0]) for key, cam in self.cams.items()}

    def stream_errors(self) -> dict[str, str]:
        """스트림이 멈춘(케이블/전원 끊김 등) 카메라와 그 이유.

        반환:
            {키: 이유}. 모두 정상이면 빈 dict.
        """
        return {key: cam.stream_error for key, cam in self.cams.items() if getattr(cam, "stream_error", None)}

    def incomplete_counts(self) -> dict[str, int]:
        """카메라별 불완전 프레임(패킷 손실 등) 수.

        반환:
            {키: 수}.
        """
        return {key: int(getattr(cam, "incomplete_frames", 0)) for key, cam in self.cams.items()}
