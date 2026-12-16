"""카메라 검색 / 선택한 카메라 열기.

목록 = pylon 으로 찾은 실제 카메라 + config/app.yaml 의 placeholder_cameras (임시 항목, 기본은 비어 있음).
임시 항목은 카메라 없이 '선택 -> 연결' 흐름을 시험하기 위한 것으로, 고르면 FakeCamera(합성 영상)로 열린다.
pylon 검색을 끈 연습 모드(--fake)에서 임시 항목이 없으면 기본 연습용 카메라(FAKE-0001) 하나를 보여준다.

    devs = discover_cameras()                    # [{id, source, model, serial, ip, profile, name}]
    cam, prof = open_device(devs[0])             # 열리지 않은 카메라 객체 + 적용할 프로파일
"""
from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

from .camera import Camera, list_devices
from .errors import CameraError, CameraNotFoundError, ProfileError
from .fake import FakeCamera
from .profile import (CONFIG_DIR, CameraProfile, list_profiles, load_app_config, load_board,
                      load_profile)

log = logging.getLogger(__name__)

SOURCE_PYLON = "pylon"
SOURCE_PLACEHOLDER = "placeholder"

# --fake 로 실행했는데 app.yaml 에 임시 카메라가 없을 때 보여줄 기본 연습용 카메라
PRACTICE_CAMERA = {"name": "연습용 가상 카메라", "serial": "FAKE-0001"}


def _device_id(source: str, serial: str) -> str:
    """장치 ID 문자열 ('pylon:<시리얼>' 또는 'placeholder:<시리얼>').

    인자:
        source: 'pylon' 또는 'placeholder'.
        serial: 카메라 시리얼.

    반환:
        '<source>:<serial>' 문자열.
    """
    return f"{source}:{serial}"


def placeholder_devices(config_dir: Path = CONFIG_DIR) -> list[dict[str, Any]]:
    """app.yaml 의 placeholder_cameras (임시 카메라 목록).

    인자:
        config_dir: 설정 폴더 경로 (기본: 프로젝트의 config/). 테스트에서는 복사본 폴더를 넘긴다.

    반환:
        장치 dict 목록 (placeholder=True).

    예외:
        ProfileError: 항목에 serial 이 없을 때.
    """
    items = load_app_config(config_dir).get("placeholder_cameras") or []
    out = []
    for i, it in enumerate(items):
        if not isinstance(it, dict) or not it.get("serial"):
            raise ProfileError(f"app.yaml placeholder_cameras[{i}]: serial 이 필요합니다.")
        serial = str(it["serial"])
        out.append({
            "id": _device_id(SOURCE_PLACEHOLDER, serial), "source": SOURCE_PLACEHOLDER,
            "model": it.get("model"), "serial": serial, "ip": it.get("ip"),
            "name": it.get("name") or serial, "profile": it.get("profile"),
            "placeholder": True,
        })
    return out


def practice_device() -> dict[str, Any]:
    """--fake 모드의 기본 연습용 카메라 항목 (FAKE-0001).

    반환:
        장치 dict (placeholder=True).
    """
    return {
        "id": _device_id(SOURCE_PLACEHOLDER, PRACTICE_CAMERA["serial"]),
        "source": SOURCE_PLACEHOLDER, "model": None, "serial": PRACTICE_CAMERA["serial"],
        "ip": None, "name": PRACTICE_CAMERA["name"], "profile": None, "placeholder": True,
    }


def _guess_profile(model: str | None, config_dir: Path) -> str | None:
    """모델명이 일치하는 카메라 프로파일 이름.

    인자:
        model: 카메라 모델명 (예: 'acA2500-14gm').
        config_dir: 설정 폴더 경로 (기본: 프로젝트의 config/). 테스트에서는 복사본 폴더를 넘긴다.

    반환:
        camera.model 이 모델명에 포함되는 첫 프로파일 이름, 없으면 None.
    """
    if not model:
        return None
    for name in list_profiles(config_dir):
        try:
            p = load_profile(name, config_dir)
        except ProfileError:
            continue
        if p.camera.model and p.camera.model.lower() in model.lower():
            return name
    return None


def discover_cameras(include_placeholders: bool = True, include_pylon: bool = True,
                     config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    """카메라 목록. pylon 검색이 실패해도 임시 목록은 돌려준다.

    인자:
        include_placeholders: True 면 app.yaml 의 임시 항목(+ --fake 연습용 카메라)도 넣는다.
        include_pylon: True 면 pylon 으로 실제 카메라를 찾는다 (--fake 모드는 False).
        config_dir: 설정 폴더 경로 (기본: 프로젝트의 config/). 테스트에서는 복사본 폴더를 넘긴다.

    반환:
        {"devices": [장치 dict ...], "pylon_error": 검색 실패 이유 또는 None}.
    """
    devices: list[dict[str, Any]] = []
    err = None
    try:
        for d in (list_devices() if include_pylon else []):
            serial = str(d.get("serial"))
            devices.append({
                "id": _device_id(SOURCE_PYLON, serial), "source": SOURCE_PYLON,
                "model": d.get("model"), "serial": serial, "ip": d.get("ip"),
                "name": d.get("friendly_name") or d.get("model"),
                "profile": _guess_profile(d.get("model"), config_dir), "placeholder": False,
            })
    except Exception as e:  # pypylon 미설치, 드라이버 문제 등
        err = str(e)
        log.warning("pylon 카메라 검색 실패: %s", e)
    if include_placeholders:
        devices += placeholder_devices(config_dir)
        if not include_pylon and not devices:
            # 카메라 없이 연습하는 모드인데 임시 목록이 비어 있으면 기본 연습용 카메라 하나를 보여준다
            devices.append(practice_device())
    return {"devices": devices, "pylon_error": err}


def find_device(device_id: str, config_dir: Path = CONFIG_DIR,
                include_pylon: bool = True) -> dict[str, Any]:
    """장치 ID 로 목록에서 장치를 찾는다 (없으면 CameraNotFoundError). 연습용 카메라(FAKE-0001)도 찾는다.

    인자:
        device_id: 장치 ID (예: 'placeholder:TEMP-0001', 'pylon:24123456', 'placeholder:FAKE-0001').
        config_dir: 설정 폴더 경로 (기본: 프로젝트의 config/). 테스트에서는 복사본 폴더를 넘긴다.
        include_pylon: False 면 pylon 검색을 하지 않는다 (--fake 모드).

    반환:
        장치 dict.

    예외:
        CameraNotFoundError: 목록에 없을 때.
    """
    if device_id == practice_device()["id"]:
        return practice_device()
    for d in discover_cameras(include_pylon=include_pylon, config_dir=config_dir)["devices"]:
        if d["id"] == device_id:
            return d
    raise CameraNotFoundError(f"목록에 없는 카메라입니다: {device_id}")


def open_device(device: dict[str, Any], profile: CameraProfile | None = None,
                config_dir: Path = CONFIG_DIR, **fake_kwargs) -> tuple[Any, CameraProfile]:
    """선택한 장치의 카메라 객체(아직 open 안 함)와 적용할 프로파일.

    프로파일: 인자로 준 것 > 장치에 지정된 profile > 모델명으로 찾은 것 > app.yaml 의 active_camera.
    시리얼/IP 는 장치 값으로 덮어써서 그 카메라만 열리게 한다.

    인자:
        device: 장치 정보 dict (id, source, model, serial, ip, name, profile).
        profile: 강제로 쓸 프로파일. None 이면 장치의 profile → 모델명 → active_camera 순서로 고른다.
        config_dir: 설정 폴더 경로 (기본: 프로젝트의 config/). 테스트에서는 복사본 폴더를 넘긴다.
        **fake_kwargs: FakeCamera 생성자로 그대로 넘길 인자 (board, image_dir, seed, pose_provider 등).

    반환:
        (아직 열리지 않은 카메라 객체, 적용할 프로파일 복사본).

    예외:
        ProfileError: 장치에 지정된 프로파일이 없을 때. CameraError: 알 수 없는 장치 종류.

    사용 예:
        dev = find_device('placeholder:TEMP-0001')
        cam, prof = open_device(dev)
        with cam: img = cam.grab()
    """
    if profile is None:
        name = device.get("profile")
        if name and name not in list_profiles(config_dir):
            raise ProfileError(f"장치 {device.get('id')} 에 지정된 프로파일이 없습니다: {name}")
        profile = load_profile(name or _guess_profile(device.get("model"), config_dir), config_dir)
    prof = copy.deepcopy(profile)
    prof.camera.serial = device.get("serial")
    if device.get("source") == SOURCE_PLACEHOLDER:
        if "board" not in fake_kwargs and "image_dir" not in fake_kwargs:
            fake_kwargs["board"] = load_board(config_dir=config_dir)
        return FakeCamera(prof, device=device, **fake_kwargs), prof
    if device.get("source") == SOURCE_PYLON:
        prof.camera.ip = None      # 시리얼로 연다 (IP 는 바뀔 수 있음)
        return Camera(prof), prof
    raise CameraError(f"알 수 없는 장치 종류: {device.get('source')}")
