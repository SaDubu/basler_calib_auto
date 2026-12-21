"""카메라 한 대의 연결 관리: 열기·닫기·끊김 처리·자동 재연결.

CalibService(모노 가이드 촬영)에서 연결 부분만 떼어 낸 것이다. 세션·결과와 상관없이 '카메라 한 대를 계속 붙여 두는'
일만 하므로, 나중에 수집(라벨링용 촬영) 모드 같은 다른 서비스도 그대로 쓸 수 있다.

    hub = CameraHub(config_dir)
    prof = hub.open(device)            # 실패해도 예외 없이 hub.error 에 이유
    fid, img = hub.cam.latest_frame()
    hub.disconnect()                   # 자동 재연결도 멈춤
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable

from core import CONFIG_DIR, CameraProfile, open_device

log = logging.getLogger(__name__)

RECONNECT_INTERVAL_S = 3.0  # 카메라가 끊겼을 때 다시 연결을 시도하는 간격 (초)


class CameraHub:
    """카메라 한 대 연결 상태 (열린 카메라, 고른 장치, 마지막 오류, 자동 재연결 예약)."""

    def __init__(self, config_dir: Path = CONFIG_DIR,
                 reconnect_interval_s: float | Callable[[], float] = RECONNECT_INTERVAL_S):
        """연결 전 상태를 준비한다.

        인자:
            config_dir: 설정 폴더 (프로파일 찾기용).
            reconnect_interval_s: 자동 재연결 시도 간격 (초), 또는 그 값을 돌려주는 함수 (쓸 때마다 읽음).
        """
        self.config_dir = Path(config_dir)  # 설정 폴더
        self.reconnect_interval_s = reconnect_interval_s  # 재연결 간격 (초)
        self.cam = None  # 열린 카메라 (Camera / FakeCamera). 연결 안 됐으면 None
        self.device: dict[str, Any] | None = None  # 연결된(또는 연결 시도한) 장치
        self.error: str | None = None  # 마지막 연결 실패·끊김 이유 (없으면 None)
        self.info: dict[str, Any] = {}  # 카메라 정보 캐시 (모델, 시리얼 등)
        self.auto_reconnect = False  # True: 끊기면 같은 카메라에 자동으로 다시 연결 ('연결 끊기' 하면 False)
        self.next_reconnect = 0.0  # 다음 자동 재연결 시도 시각 (monotonic 초)

    def _interval(self) -> float:
        """지금 쓸 재연결 간격 (초).

        반환:
            간격 (초).
        """
        v = self.reconnect_interval_s
        return float(v() if callable(v) else v)

    # ------------------------------------------------------------------ 연결
    def open(self, dev: dict, profile: CameraProfile | None = None,
             prepare: Callable[[Any, CameraProfile], None] | None = None, **fake_kwargs) -> CameraProfile | None:
        """장치를 열고 스트림을 시작한다. 실패해도 예외 없이 error 에 기록한다
        (카메라가 없어도 웹 서버와 결과 조회는 동작해야 하므로).

        인자:
            dev: 연결할 장치 dict.
            profile: 강제로 쓸 프로파일 (None 이면 장치에 맞는 것).
            prepare: 카메라를 열기 직전에 부를 함수 (카메라 객체, 적용할 프로파일). 가상 카메라 속도 조절 등.
            **fake_kwargs: 가상 카메라일 때 FakeCamera 에 넘길 인자.

        반환:
            적용한 프로파일 (장치는 찾았지만 열기에 실패해도 돌려준다). 장치 단계에서 실패하면 None.
        """
        self.error = None
        self.device = {k: v for k, v in dev.items() if k != "connected"}
        self.auto_reconnect = True
        cam, prof = None, None
        try:
            cam, prof = open_device(dev, profile=profile, config_dir=self.config_dir, **fake_kwargs)
            if prepare is not None:
                prepare(cam, prof)
            cam.open()
            cam.start_stream()
            self.cam = cam
            self.info = cam.info()
            log.info("카메라 연결: %s", self.info)
        except Exception as e:
            log.error("카메라 연결 실패 (%s): %s", dev.get("id"), e)
            if cam is not None:   # 열기는 됐는데 스트림 시작 등에서 실패하면 닫아서 점유를 풀어 준다
                try:
                    cam.close()
                except Exception as ce:  # pragma: no cover
                    log.warning("실패한 카메라 닫기 오류: %s", ce)
            self.cam, self.error, self.info = None, str(e), {}
        return prof

    def close(self) -> None:
        """카메라를 닫는다 (자동 재연결 예약은 그대로)."""
        if self.cam is not None:
            try:
                self.cam.close()
            except Exception as e:  # pragma: no cover
                log.warning("카메라 닫기 오류: %s", e)
            self.cam = None
            self.info = {}

    def disconnect(self) -> None:
        """카메라를 닫고 자동 재연결도 멈춘다 (사용자가 '연결 끊기' 할 때)."""
        self.close()
        self.auto_reconnect = False
        self.error = None

    def owns(self) -> bool:
        """카메라를 쥐고 있거나 자동 재연결을 기다리는지 (모드 전환 관리자가 쓴다).

        반환:
            그렇다면 True.
        """
        return self.cam is not None or self.auto_reconnect

    # ------------------------------------------------------------------ 끊김 / 재연결
    def stream_error(self) -> str | None:
        """열린 카메라의 스트림이 멈췄으면 그 이유.

        반환:
            이유 문자열 또는 None.
        """
        return getattr(self.cam, "stream_error", None) if self.cam is not None else None

    def mark_lost(self, cam) -> bool:
        """스트림이 멈춘 카메라를 닫고 오류를 남긴 뒤 자동 재연결을 예약한다.

        인자:
            cam: 멈춘 카메라 객체 (그 사이 다른 카메라로 바뀌었으면 무시).

        반환:
            처리했으면 True, 이미 다른 카메라로 바뀌었으면 False.
        """
        if self.cam is not cam:
            return False
        err = cam.stream_error
        self.close()
        self.error = f"{err} 자동으로 다시 연결을 시도합니다."
        self.next_reconnect = time.monotonic() + self._interval()
        return True

    def reconnect_due(self) -> bool:
        """지금 자동 재연결을 시도할 때인지 (예약됨 + 카메라 없음 + 간격 지남). True 면 다음 시도 시각을 미룬다.

        반환:
            시도할 때면 True.
        """
        if not self.auto_reconnect or self.device is None or self.cam is not None:
            return False
        if time.monotonic() < self.next_reconnect:
            return False
        self.next_reconnect = time.monotonic() + self._interval()
        return True

    # ------------------------------------------------------------------ 조회
    def settings(self) -> dict:
        """카메라에 실제 적용된 설정값 (결과 파일에 기록).

        반환:
            설정 dict (카메라가 없으면 빈 dict).
        """
        try:
            return self.cam.current_settings() if self.cam is not None else {}
        except Exception as e:  # pragma: no cover
            return {"error": str(e)}

    def serial(self, fallback: str | None = None) -> str:
        """카메라 시리얼 (카메라 정보 > fallback > 'unknown').

        인자:
            fallback: 정보가 없을 때 쓸 값 (보통 프로파일의 시리얼).

        반환:
            시리얼 문자열.
        """
        return str(self.info.get("serial") or fallback or "unknown")
