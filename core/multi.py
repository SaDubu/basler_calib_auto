"""멀티 카메라 뷰: 최대 8대 카메라를 동시에 열어 각자 최신 프레임을 받는다.

카메라마다 기존 Camera / FakeCamera 를 그대로 쓰고(스트림 스레드, 프로파일 설정 동일),
CameraGroup 을 상속해서 닫기·스트림·끊김 확인은 스테레오와 같은 코드를 쓴다.
한 대가 열리지 않아도 나머지는 계속 쓸 수 있도록 카메라마다 슬롯(CameraSlot)에 오류를 따로 기록한다.

효율:
    - 각 카메라는 pylon 'LatestImageOnly' 스트림 → 처리 쪽이 느려도 프레임이 쌓이지 않는다.
    - max_fps 를 주면 카메라 프레임 속도를 그 이하로 낮춰서 GigE 대역폭과 PC 의 색 변환(디모자이크) 부담을 줄인다.
      (프로파일 파일은 바꾸지 않고, 멀티 뷰로 연 동안만 적용)

    group = MultiCamera(devices[:4], max_fps=10)
    group.open(); group.start_stream()
    for slot in group.slots:
        fid, img = slot.latest_frame()
    group.close()
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .discovery import open_device
from .errors import CameraError
from .group import CameraGroup
from .profile import CONFIG_DIR, CameraProfile, load_profile

log = logging.getLogger(__name__)

MAX_CAMERAS = 8  # 동시에 열 수 있는 최대 카메라 수


@dataclass
class CameraSlot:
    """멀티 뷰의 칸 하나 = 카메라 한 대와 그 상태."""
    index: int  # 슬롯 번호 (0 부터, 화면 칸 순서)
    device: dict[str, Any]  # 장치 정보 (discover_cameras 의 항목)
    profile_name: str | None = None  # 강제로 쓸 프로파일 이름 (None 이면 장치에 맞는 것을 자동 선택)
    cam: Any = None  # 열린 카메라 (Camera / FakeCamera). 실패했으면 None
    profile: CameraProfile | None = None  # 실제 적용한 프로파일
    error: str | None = None  # 열기 실패 / 끊김 이유 (정상이면 None)
    info: dict[str, Any] = field(default_factory=dict)  # 카메라 정보 캐시 (모델, 시리얼, 해상도)

    @property
    def key(self) -> str:
        """CameraGroup.cams 에서 쓰는 키 (슬롯 번호 문자열).

        반환:
            '0' ~ '7'.
        """
        return str(self.index)

    @property
    def ok(self) -> bool:
        """카메라가 열려 있고 오류가 없는지.

        반환:
            정상이면 True.
        """
        return self.cam is not None and self.error is None

    def latest_frame(self) -> tuple[int, np.ndarray | None]:
        """이 칸 카메라의 최신 프레임.

        반환:
            (프레임 번호, 이미지). 카메라가 없으면 (0, None).
        """
        if self.cam is None:
            return 0, None
        return self.cam.latest_frame()

    def latest_frame_meta(self) -> tuple[int, np.ndarray | None, int, int]:
        """이 칸 카메라의 최신 프레임과 그 시각 (여러 칸을 함께 저장할 때 시각 차이 기록용).

        반환:
            (프레임 번호, 이미지, PC 수신 시각 ns (time.monotonic_ns 기준), 카메라 타임스탬프 tick).
            카메라가 없으면 (0, None, 0, 0).
        """
        if self.cam is None:
            return 0, None, 0, 0
        return self.cam.latest_frame_meta()

    def summary(self) -> dict[str, Any]:
        """화면(JSON)에 보낼 칸 정보.

        반환:
            {index, device_id, name, serial, model, profile, ok, error, width, height, exposure_us, gain_db, frame_rate}.
        """
        acq = self.profile.acquisition if self.profile else None
        return {
            "index": self.index, "device_id": self.device.get("id"), "name": self.device.get("name"),
            "serial": self.device.get("serial"), "model": self.info.get("model") or self.device.get("model"),
            "placeholder": bool(self.device.get("placeholder")),
            "profile": self.profile.name if self.profile else self.profile_name,
            "ok": self.ok, "error": self.error,
            "width": self.info.get("width"), "height": self.info.get("height"),
            "exposure_us": acq.exposure_us if acq else None, "gain_db": acq.gain_db if acq else None,
            "frame_rate": acq.frame_rate if acq else None,
        }


class MultiCamera(CameraGroup):
    """카메라 최대 8대 묶음. 카메라마다 자기 프로파일(노출·게인·포맷)을 그대로 쓴다."""

    def __init__(self, devices: list[dict[str, Any]], config_dir: Path = CONFIG_DIR,
                 max_fps: float | None = None, profiles: dict[str, str] | None = None,
                 fake_kwargs_for: Callable[[int, dict], dict] | None = None):
        """열 장치 목록을 슬롯으로 만든다 (열기는 open()).

        인자:
            devices: 장치 dict 목록 (discover_cameras 의 항목). 최대 MAX_CAMERAS 대.
            config_dir: 설정 폴더.
            max_fps: 카메라 프레임 속도 상한 (None 이면 프로파일 값 그대로).
            profiles: {장치 ID: 프로파일 이름} 강제 지정 (없으면 장치에 맞는 것 자동 선택).
            fake_kwargs_for: 가상 카메라일 때 FakeCamera 에 넘길 인자를 만드는 함수 (슬롯 번호, 장치) → dict.

        예외:
            CameraError: 장치가 없거나 MAX_CAMERAS 보다 많거나 같은 장치가 두 번 들어 있을 때.
        """
        super().__init__()
        if not devices:
            raise CameraError("멀티 뷰로 열 카메라를 하나 이상 고르세요.")
        if len(devices) > MAX_CAMERAS:
            raise CameraError(f"멀티 뷰는 최대 {MAX_CAMERAS}대까지 열 수 있습니다 (고른 수: {len(devices)}).")
        ids = [d.get("id") for d in devices]
        if len(set(ids)) != len(ids):
            raise CameraError("같은 카메라를 두 번 고를 수 없습니다.")
        self.config_dir = Path(config_dir)  # 설정 폴더
        self.max_fps = max_fps  # 프레임 속도 상한 (fps)
        self.fake_kwargs_for = fake_kwargs_for  # 가상 카메라 인자 생성 함수
        self._streaming = False  # start_stream() 했는지 (다시 연 칸도 바로 스트림을 시작하기 위해)
        profiles = profiles or {}
        self.slots: list[CameraSlot] = [  # 칸 목록 (화면 순서)
            CameraSlot(index=i, device=dict(d), profile_name=profiles.get(d.get("id")))
            for i, d in enumerate(devices)]

    # ------------------------------------------------------------------ 연결
    def open(self) -> None:
        """모든 칸의 카메라를 연다. 한 대가 실패해도 나머지는 연다 (실패한 칸은 error 에 이유).

        예외:
            CameraError: 한 대도 열지 못했을 때 (모든 칸의 이유를 모아서).
        """
        for slot in self.slots:
            self.open_slot(slot.index)
        if not any(s.ok for s in self.slots):
            reasons = "; ".join(f"{s.device.get('name')}: {s.error}" for s in self.slots)
            raise CameraError(f"멀티 뷰 카메라를 하나도 열지 못했습니다 ({reasons})")

    def open_slot(self, index: int, profile_name: str | None = None) -> CameraSlot:
        """칸 하나의 카메라를 (다시) 연다. 이미 열려 있으면 닫고 새로 연다. 실패하면 예외 대신 slot.error 에 기록.

        인자:
            index: 슬롯 번호.
            profile_name: 바꿀 프로파일 이름 (None 이면 지금 지정된 것).

        반환:
            그 슬롯.
        """
        slot = self.slots[index]
        if profile_name is not None:
            slot.profile_name = profile_name or None
        self.close_slot(index)
        cam = None
        try:
            prof = load_profile(slot.profile_name, self.config_dir) if slot.profile_name else None
            kwargs = self.fake_kwargs_for(index, slot.device) if self.fake_kwargs_for else {}
            if not slot.device.get("placeholder"):
                kwargs = {}
            cam, prof = open_device(slot.device, profile=prof, config_dir=self.config_dir, **kwargs)
            cam.profile = prof = copy.deepcopy(prof)   # 칸마다 자기 프로파일 복사본 (노출·게인을 따로 바꿈)
            cam.open()
            if self.max_fps and prof.acquisition.frame_rate > self.max_fps:
                prof.acquisition.frame_rate = float(self.max_fps)
                cam.set_frame_rate(self.max_fps)
            slot.cam, slot.profile, slot.error = cam, prof, None
            slot.info = cam.info()
            self.cams[slot.key] = cam
            if self._streaming:
                cam.start_stream()
        except Exception as e:
            log.error("멀티 뷰 %d번 카메라 열기 실패 (%s): %s", index + 1, slot.device.get("id"), e)
            if cam is not None:
                try:
                    cam.close()
                except Exception as ce:  # pragma: no cover
                    log.warning("실패한 카메라 닫기 오류: %s", ce)
            slot.cam, slot.error, slot.info = None, str(e), {}
        return slot

    def start_stream(self) -> None:
        """열린 칸들의 스트림을 시작한다. 이후 다시 여는 칸도 자동으로 스트림을 시작한다."""
        self._streaming = True
        super().start_stream()

    def stop_stream(self) -> None:
        """모든 칸의 스트림을 멈춘다."""
        self._streaming = False
        super().stop_stream()

    def close_slot(self, index: int) -> None:
        """칸 하나의 카메라를 닫는다 (다른 칸은 그대로).

        인자:
            index: 슬롯 번호.
        """
        slot = self.slots[index]
        cam = self.cams.pop(slot.key, None)
        if cam is not None:
            try:
                cam.close()
            except Exception as e:  # 이미 빠진 카메라 등
                log.warning("카메라 닫기 오류 (무시): %s", e)
        slot.cam = None

    def check_lost(self) -> list[int]:
        """스트림이 멈춘(케이블/PoE 끊김) 칸을 찾아 닫고 오류를 기록한다.

        반환:
            새로 끊김 처리한 슬롯 번호 목록.
        """
        lost = []
        for key, err in self.stream_errors().items():
            idx = int(key)
            self.close_slot(idx)
            self.slots[idx].error = err
            lost.append(idx)
        return lost

    # ------------------------------------------------------------------ 칸별 설정
    def _slot_cam(self, index: int):
        """열린 칸의 카메라 객체.

        인자:
            index: 슬롯 번호.

        반환:
            카메라 객체.

        예외:
            CameraError: 번호가 없거나 그 칸 카메라가 열려 있지 않을 때.
        """
        if not 0 <= index < len(self.slots):
            raise CameraError(f"없는 칸 번호입니다: {index + 1}")
        slot = self.slots[index]
        if slot.cam is None:
            raise CameraError(f"{index + 1}번 칸 카메라가 열려 있지 않습니다.")
        return slot.cam

    def set_exposure(self, index: int, us: float) -> None:
        """칸 하나의 노출 시간을 바꾼다 (프로파일 파일은 그대로, 지금 연결에만 적용).

        인자:
            index: 슬롯 번호.
            us: 노출 시간 (µs).
        """
        cam = self._slot_cam(index)
        cam.set_exposure(float(us))
        self.slots[index].profile.acquisition.exposure_us = float(us)

    def set_gain(self, index: int, db: float) -> None:
        """칸 하나의 게인을 바꾼다 (프로파일 파일은 그대로, 지금 연결에만 적용).

        인자:
            index: 슬롯 번호.
            db: 게인 (dB).
        """
        cam = self._slot_cam(index)
        cam.set_gain(float(db))
        self.slots[index].profile.acquisition.gain_db = float(db)

    # ------------------------------------------------------------------ 상태
    def latest_frames(self) -> list[tuple[int, np.ndarray | None]]:
        """칸 순서대로 최신 프레임.

        반환:
            [(프레임 번호, 이미지 또는 None), ...] (칸 수만큼).
        """
        return [slot.latest_frame() for slot in self.slots]

    def info(self) -> dict[str, Any]:
        """칸별 요약 정보.

        반환:
            {count, max_fps, slots: [CameraSlot.summary(), ...]}.
        """
        return {"count": len(self.slots), "max_fps": self.max_fps,
                "slots": [s.summary() for s in self.slots]}
