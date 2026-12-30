"""core: 카메라 관련 코드는 모두 이 패키지에 둔다.

    from core import load_profile, open_camera
    prof = load_profile()            # config/app.yaml 의 active_camera
    with open_camera(prof) as cam:   # fake=True 면 카메라 없이 동작
        img = cam.grab()
"""
from .errors import (CameraError, CameraNotFoundError, CameraNotOpenError, GrabError,
                     ProfileError)
from .profile import (CONFIG_DIR, PROJECT_ROOT, BoardSpec, CameraProfile, list_profiles,
                      load_app_config, load_board, load_calibration_config, load_profile)
from .config_edit import ACQUISITION_KEYS, save_acquisition, save_board
from .base import CameraBase, FrameBuffer
from .camera import Camera, list_devices
from .fake import FakeCamera
from .discovery import (DeviceInfo, discover_cameras, find_device, open_device, placeholder_devices,
                        practice_devices)
from .frame_speed import SpeedPlan, plan_speed
from .group import CameraGroup
from .multi import MAX_CAMERAS, TRIGGER_LINES, CameraSlot, MultiCamera, RunSettings
from .run_modes import RUN_MODE_TYPES, RUN_MODES, RunMode, get_mode, register_mode
from .slot_scheduler import RunStatus, SlotScheduler


def open_camera(profile: CameraProfile | None = None, fake: bool = False, **fake_kwargs):
    """프로파일로 카메라 객체를 만든다 (open 은 with 문 또는 .open() 으로).

    인자:
        profile: 카메라 프로파일. None 이면 활성 프로파일.
        fake: True 면 실제 카메라 검색 없이 임시(가짜) 카메라만 쓴다.
        **fake_kwargs: FakeCamera 생성자로 그대로 넘길 인자 (board, image_dir, seed, pose_provider 등).

    반환:
        Camera 또는 FakeCamera (아직 열리지 않음).

    사용 예:
        with open_camera(fake=True) as cam:
            img = cam.grab()
    """
    profile = profile or load_profile()
    if fake:
        if "board" not in fake_kwargs and "image_dir" not in fake_kwargs:
            fake_kwargs["board"] = load_board()
        return FakeCamera(profile, **fake_kwargs)
    return Camera(profile)


__all__ = [
    "CameraBase", "FrameBuffer", "Camera", "FakeCamera", "open_camera", "list_devices",
    "DeviceInfo", "discover_cameras", "find_device", "open_device", "placeholder_devices", "practice_devices",
    "CameraGroup", "MultiCamera", "CameraSlot", "MAX_CAMERAS", "RunSettings", "RUN_MODES", "TRIGGER_LINES",
    "RunMode", "RUN_MODE_TYPES", "get_mode", "register_mode", "RunStatus", "SlotScheduler",
    "CameraProfile", "BoardSpec", "load_profile", "load_board", "list_profiles",
    "SpeedPlan", "plan_speed", "ACQUISITION_KEYS", "save_acquisition", "save_board",
    "load_app_config", "load_calibration_config", "CONFIG_DIR", "PROJECT_ROOT",
    "CameraError", "CameraNotFoundError", "CameraNotOpenError", "GrabError", "ProfileError",
]
