"""웹 영상의 최신 JPEG·원본 프레임, 배너와 처리 속도를 공유한다."""
from __future__ import annotations

import threading
import time
from typing import Generic, TypeVar

import cv2
import numpy as np

RawFrame = TypeVar("RawFrame")


class FramePublisher(Generic[RawFrame]):
    """인코딩한 화면과 원본을 같은 프레임 번호로 공개한다."""

    def __init__(self, jpeg_quality: int):
        """초기 프레임과 표시 상태를 준비한다.

        인자:
            jpeg_quality: JPEG 품질 (1~100).
        """
        self.jpeg_quality = jpeg_quality
        self._condition = threading.Condition()
        self._id = 0
        self._jpeg: bytes | None = None
        self._raw: RawFrame | None = None
        self._banner: tuple[tuple[str, str], float] | None = None
        self._previous_tick = time.monotonic()
        self.fps = 0.0

    def publish(self, image: np.ndarray, raw: RawFrame | None) -> None:
        """JPEG를 만들고 원본이 있으면 함께 저장한 뒤 대기자에게 알린다.

        인자:
            image: 화면에 보낼 BGR 영상.
            raw: 그 화면의 원본 프레임. None 이면 이전 원본을 그대로 둔다.
        """
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            return
        with self._condition:
            self._id += 1
            self._jpeg = jpeg.tobytes()
            if raw is not None:
                self._raw = raw
            self._condition.notify_all()

    def clear(self) -> None:
        """연결이 바뀔 때 이전 장치의 영상과 원본을 비운다."""
        with self._condition:
            self._id += 1
            self._jpeg = None
            self._raw = None
            self._condition.notify_all()

    def latest_jpeg(self) -> tuple[int, bytes | None]:
        """가장 최근 화면의 번호와 JPEG를 반환한다.

        반환:
            (화면 번호, JPEG 바이트). 아직 공개한 화면이 없으면 JPEG 자리는 None.
        """
        with self._condition:
            return self._id, self._jpeg

    def wait_jpeg(self, after_id: int, timeout: float = 2.0) -> tuple[int, bytes | None]:
        """다음 JPEG를 기다리며, 시간이 지나면 현재 상태를 반환한다.

        인자:
            after_id: 이미 받은 화면 번호. 번호가 바뀔 때까지 기다린다.
            timeout: 최대 대기 시간 (초).

        반환:
            (화면 번호, JPEG 바이트). 시간이 지나면 번호가 after_id 와 같다.
        """
        with self._condition:
            self._condition.wait_for(lambda: self._id != after_id, timeout=timeout)
            return self._id, self._jpeg

    def latest_raw(self) -> RawFrame | None:
        """가장 최근 화면의 원본을 반환한다.

        반환:
            원본 프레임. 아직 없으면 None.
        """
        with self._condition:
            return self._raw

    def wait_raw(self, after_id: int, timeout: float = 1.0) -> tuple[int, RawFrame | None]:
        """다음 화면 번호와 그에 대응하는 원본을 반환한다.

        인자:
            after_id: 이미 받은 화면 번호. 번호가 바뀔 때까지 기다린다.
            timeout: 최대 대기 시간 (초).

        반환:
            (화면 번호, 원본 프레임). 시간이 지나면 번호가 after_id 와 같다.
        """
        with self._condition:
            self._condition.wait_for(lambda: self._id != after_id, timeout=timeout)
            return self._id, self._raw

    def set_banner(self, ko: str, en: str, seconds: float) -> None:
        """두 언어의 배너 문구와 마감 시간을 함께 갱신한다.

        인자:
            ko: 한국어 문구.
            en: 영어 문구 (한글 글꼴이 없을 때 쓴다).
            seconds: 보여 줄 시간 (초).
        """
        self._banner = ((ko, en), time.monotonic() + seconds)

    def current_banner(self) -> tuple[str, str] | None:
        """표시 시간이 남은 배너를 반환한다.

        반환:
            (한국어, 영어) 문구. 배너가 없거나 시간이 지났으면 None.
        """
        banner = self._banner
        return banner[0] if banner and time.monotonic() < banner[1] else None

    def tick(self) -> None:
        """처리 속도의 지수 이동 평균을 갱신한다."""
        now = time.monotonic()
        elapsed = now - self._previous_tick
        self._previous_tick = now
        if elapsed > 0:
            self.fps = 0.8 * self.fps + 0.2 / elapsed if self.fps else 1.0 / elapsed
