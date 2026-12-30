"""모노 카메라의 촬영 설정(노출·게인) 조회·시험·저장 (CalibService 에서 떼어 낸 부분).

값의 범위를 확인하고, 연결된 카메라와 메모리의 프로파일에 함께 적용한다. 파일을 고치는 일은 core.config_edit 가 맡는다.
잠금은 CalibService 의 잠금(host._lock)을 같이 쓴다 (영상 처리 스레드와 같은 카메라를 다루므로).

    svc = CalibService(fake=True)
    svc.acquisition.try_values({"exposure_us": 8000})             # svc.try_acquisition(...) 과 같다
    svc.acquisition.save("aca2500-14gm", {"exposure_us": 8000})   # 파일에도 저장
"""
from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING

from core import ACQUISITION_KEYS, FakeCamera, ProfileError, list_profiles, save_acquisition
from core.profile import validate_profile
from .errors import ServiceError

if TYPE_CHECKING:   # 순환 import 없이 타입만 쓴다
    from .service import CalibService

log = logging.getLogger(__name__)


def _check_acquisition_range(values: dict[str, float], limits: dict[str, tuple[float, float]]) -> None:
    """촬영 설정 값이 범위 안인지 확인하고, 벗어나면 화면에 그대로 보여 줄 문구로 알려준다.

    인자:
        values: 확인할 값 (exposure_us, gain_db 중 일부).
        limits: 카메라가 알려 준 범위 {항목: (최소, 최대)}. 없는 항목은 프로파일이 허용하는 범위로 확인한다.

    예외:
        ServiceError: 범위를 벗어난 값이 있을 때.
    """
    rules = {"exposure_us": ("노출 시간", "µs", (10, 10_000_000)), "gain_db": ("게인", "dB", (0, 48))}
    for key, value in values.items():
        name, unit, default = rules[key]
        lo, hi = limits.get(key, default)
        if not lo <= value <= hi:
            raise ServiceError(f"{name}: {lo:,.10g} ~ {hi:,.10g} {unit} 사이로 입력하세요.")


class AcquisitionControl:
    """연결된 모노 카메라의 촬영 설정. CalibService 가 하나 만들어 self.acquisition 으로 쓴다."""

    def __init__(self, host: "CalibService"):
        """설정을 적용할 서비스를 받는다.

        인자:
            host: 카메라·프로파일·잠금을 가진 CalibService.
        """
        self.host = host  # 카메라·프로파일·잠금을 가진 서비스

    def status(self) -> dict:
        """지금 쓰는 촬영 설정 값과 카메라가 받아들이는 범위 (설정 탭용).

        반환:
            {connected, simulated, model, values: {exposure_us, gain_db}, frame_rate, limits: {항목: [최소, 최대]}}.
            frame_rate 는 카메라가 자동으로 정한 속도 (조회만, 연결 전이면 None).
            values 는 저장하지 않고 시험 중인 값일 수 있다 (저장된 값은 CalibService.profiles() 에 있다).
        """
        with self.host._lock:
            cam = self.host.cam
            acq = self.host.profile.acquisition
            return {"connected": cam is not None, "simulated": isinstance(cam, FakeCamera),
                    "model": self.host._cam_info.get("model"),
                    "values": {k: getattr(acq, k) for k in ACQUISITION_KEYS},
                    "frame_rate": round(cam.profile.acquisition.frame_rate, 1) if cam is not None else None,
                    "limits": self._limits()}

    def _limits(self) -> dict[str, tuple[float, float]]:
        """연결된 카메라의 설정 범위. 카메라가 없거나 읽지 못하면 빈 dict.

        반환:
            {항목: (최소, 최대)}.
        """
        try:
            return self.host.cam.setting_limits() if self.host.cam is not None else {}
        except Exception as e:   # 케이블이 막 빠진 경우 등. 화면은 계속 나와야 한다
            log.warning("카메라 설정 범위를 읽지 못함: %s", e)
            return {}

    def try_values(self, values: dict[str, float]) -> dict:
        """촬영 설정을 연결된 카메라에 바로 적용한다 (파일에는 저장하지 않음). 다시 연결하면 저장된 값으로 돌아간다.

        인자:
            values: 바꿀 값 (exposure_us, gain_db 중 일부).

        반환:
            status() 결과.

        예외:
            ServiceError: 카메라가 없거나, 촬영 중이거나, 값이 범위 밖이거나, 카메라가 거절했을 때.
        """
        with self.host._lock:
            if self.host.cam is None:
                raise ServiceError("카메라가 연결되어 있지 않습니다. 저장하면 다음 연결부터 적용됩니다.")
            self._apply(values)
        return self.status()

    def save(self, name: str, values: dict[str, float]) -> dict:
        """촬영 설정을 프로파일 파일에 저장한다. 지금 쓰는 프로파일이면 연결된 카메라에도 적용한다.

        인자:
            name: 프로파일 이름.
            values: 저장할 값 (exposure_us, gain_db 중 일부).

        반환:
            status() 결과.

        예외:
            ServiceError: 없는 프로파일, 촬영 중, 범위 밖의 값, 저장 실패.
        """
        if name not in list_profiles(self.host.config_dir):
            raise ServiceError(f"프로파일이 없습니다: {name}")
        with self.host._lock:
            if name == self.host.profile_name:
                self._apply(values)
            _check_acquisition_range(values, {})
            try:
                save_acquisition(name, values, self.host.config_dir)
            except ProfileError as e:
                raise ServiceError(str(e)) from e
        log.info("촬영 설정 저장: %s %s", name, values)
        return self.status()

    def _apply(self, values: dict[str, float]) -> None:
        """값을 검사한 뒤 카메라와 메모리의 프로파일에 적용한다 (잠금 안에서 부른다).
        메모리의 프로파일도 바꾸므로 자동 재연결 뒤에도 값이 유지되고, 결과 기록에도 실제로 쓴 값이 남는다.

        인자:
            values: 바꿀 값 (exposure_us, gain_db 중 일부).

        예외:
            ServiceError: 촬영 중이거나, 값이 범위 밖이거나, 카메라가 거절했을 때.
        """
        self.host._check_busy("촬영 설정을 바꿀")
        _check_acquisition_range(values, self._limits())
        prof = copy.deepcopy(self.host.profile)
        for key, value in values.items():
            setattr(prof.acquisition, key, float(value))
        try:
            validate_profile(prof)
        except ProfileError as e:
            raise ServiceError(str(e)) from e
        cam = self.host.cam
        if cam is not None:
            try:
                if "exposure_us" in values:
                    cam.set_exposure(prof.acquisition.exposure_us)
                if "gain_db" in values:
                    cam.set_gain(prof.acquisition.gain_db)
                self.host.hub.info = cam.info()
            except Exception as e:   # pylon 예외 종류가 많아 모두 사용자 문구로 바꾼다
                raise ServiceError(f"카메라가 설정을 받아들이지 않았습니다: {e}") from e
        for key in values:
            setattr(self.host.profile.acquisition, key, getattr(prof.acquisition, key))
