"""스테레오 리그 설정과 카메라 2대 묶음.

- config/rigs/<이름>.yaml : 어떤 카메라(시리얼)가 왼쪽/오른쪽인지, 대략적인 배치, 동기 방식
- StereoRig              : 실제 카메라 2대를 열고, 동기 방식을 설정하고, 짝 맞춘 프레임(FramePair)을 준다

    rig_prof = load_rig()                       # app.yaml 의 active_rig
    with StereoRig(rig_prof) as rig:
        rig.start_stream()
        pair = rig.latest_pair()                 # FramePair 또는 None

카메라를 다루는 코드는 모두 core/ 에 둔다. 가짜 리그는 core/fake_stereo.py.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .errors import CameraError, ProfileError
from .group import CameraGroup
from .profile import CONFIG_DIR, CameraProfile, _read_yaml, _section, load_app_config, load_profile

log = logging.getLogger(__name__)

ROLES = ("left", "right")      # 지금 지원하는 역할 (나중에 'texture' 추가 예정)
SYNC_MODES = ("software", "software_trigger", "action", "hardware")


@dataclass
class FramePair:
    """동시에 찍힌 왼쪽/오른쪽 프레임 한 쌍과 그 시각 정보."""
    pair_id: int                 # 짝 번호 (새 짝마다 +1)
    left: np.ndarray             # 왼쪽 프레임
    right: np.ndarray            # 오른쪽 프레임
    t_left_ns: int = 0           # 왼쪽 프레임 수신 시각 (PC 단조 시계, ns)
    t_right_ns: int = 0          # 오른쪽 프레임 수신 시각
    trigger_id: int | None = None  # 트리거 번호 (software 모드면 None)
    left_frame_id: int | None = None   # 왼쪽 카메라가 받은 프레임 번호 (원본 쌍 기록용)
    right_frame_id: int | None = None  # 오른쪽 카메라가 받은 프레임 번호
    left_cam_ts: int | None = None     # 왼쪽 카메라 자체 타임스탬프 (카메라 시계 tick)
    right_cam_ts: int | None = None    # 오른쪽 카메라 자체 타임스탬프

    @property
    def dt_ms(self) -> float:
        """두 프레임 수신 시각 차이 (ms, 절댓값).

        반환:
            ms.
        """
        return abs(self.t_left_ns - self.t_right_ns) / 1e6


@dataclass
class RigCamera:
    """리그 안 카메라 한 대: 역할, 카메라 프로파일 이름, 시리얼."""
    role: str                    # left / right
    profile: str                 # config/cameras/<profile>.yaml
    serial: str | None = None    # 카메라 시리얼 (실제 리그에서는 꼭 지정)
    ip: str | None = None        # IP 로 지정할 때 (serial 보다 우선)


@dataclass
class SyncSection:
    """리그 [sync]: 동기 방식과 짝짓기 기준."""
    mode: str = "software"       # software / software_trigger / action / hardware
    trigger_hz: float = 5.0      # software 이외의 모드에서 PC가 보내는 트리거 빈도 (Hz)
    max_pair_dt_ms: float = 30.0  # 짝으로 인정하는 최대 수신 시각 차 (ms)
    hardware: dict = field(default_factory=lambda: {
        "master": "left", "master_output_line": "Line2", "slave_input_line": "Line1"})
    action: dict = field(default_factory=lambda: {
        "device_key": 1, "group_key": 1, "group_mask": 0xFFFFFFFF, "broadcast": "255.255.255.255"})


@dataclass
class RigSection:
    """리그 [rig]: 이름, 카메라 목록, 대략적인 배치(가이드 계산용 근사값)."""
    name: str = "rig"
    cameras: list = field(default_factory=list)   # RigCamera dict 목록
    nominal_baseline_mm: float = 100.0   # 두 카메라 간격 (근사값)
    nominal_toe_in_deg: float = 0.0      # 카메라마다 안쪽으로 모은 각도 (근사값)
    working_range_mm: list = field(default_factory=lambda: [800.0, 1200.0])  # 측정 공간 깊이 범위 (가까움, 멂)


@dataclass
class RigProfile:
    """리그 설정 전체 (config/rigs/<이름>.yaml 한 파일)."""
    name: str                    # 파일 이름
    rig: RigSection
    sync: SyncSection
    cameras: dict[str, RigCamera]  # 역할 → 카메라

    @property
    def left(self) -> RigCamera:
        """왼쪽 카메라 (리그 기준 좌표계).

        반환:
            RigCamera.
        """
        return self.cameras["left"]

    @property
    def right(self) -> RigCamera:
        """오른쪽 카메라.

        반환:
            RigCamera.
        """
        return self.cameras["right"]

    def camera_profile(self, role: str, config_dir: Path = CONFIG_DIR) -> CameraProfile:
        """역할의 카메라 프로파일을 읽고, 리그에 적힌 시리얼/IP 를 넣어 돌려준다.

        인자:
            role: 'left' / 'right'.
            config_dir: 설정 폴더.

        반환:
            CameraProfile (camera.serial/ip 가 리그 값으로 채워짐).
        """
        rc = self.cameras[role]
        prof = load_profile(rc.profile, config_dir)
        if rc.serial:
            prof.camera.serial = str(rc.serial)
        if rc.ip:
            prof.camera.ip = str(rc.ip)
        return prof

    def nominal_extrinsics(self) -> tuple[np.ndarray, np.ndarray]:
        """설계값(간격, 모은 각도)으로 만든 근사 외부 파라미터. 가이드 그리기·코너 순서 확인용.

        좌표 정의 (stereoCalibrate 와 같음): X_오른쪽 = R · X_왼쪽 + T.
        왼쪽 카메라는 오른쪽(+x)으로, 오른쪽 카메라는 왼쪽(-x)으로 toe_in 만큼 돌아가 있다고 본다.

        반환:
            (R 3x3, T (3,) mm).
        """
        b = float(self.rig.nominal_baseline_mm)
        th = np.radians(float(self.rig.nominal_toe_in_deg))
        R_l = cv2.Rodrigues(np.array([0.0, th, 0.0]))[0]    # 왼쪽 카메라 → 리그
        R_r = cv2.Rodrigues(np.array([0.0, -th, 0.0]))[0]   # 오른쪽 카메라 → 리그
        C_l = np.array([-b / 2, 0.0, 0.0])
        C_r = np.array([b / 2, 0.0, 0.0])
        R = R_r.T @ R_l
        T = R_r.T @ (C_l - C_r)
        return R, T

    def to_dict(self) -> dict[str, Any]:
        """리그 설정을 dict 로 (결과 파일에 함께 기록).

        반환:
            {name, rig, sync, cameras}.
        """
        return {"name": self.name, "rig": asdict(self.rig), "sync": asdict(self.sync),
                "cameras": {k: asdict(v) for k, v in self.cameras.items()}}


def list_rigs(config_dir: Path = CONFIG_DIR) -> list[str]:
    """config/rigs/ 에 있는 리그 설정 이름 목록.

    인자:
        config_dir: 설정 폴더.

    반환:
        이름 목록 (정렬됨).
    """
    return sorted(p.stem for p in (Path(config_dir) / "rigs").glob("*.yaml"))


def load_rig(name: str | None = None, config_dir: Path = CONFIG_DIR) -> RigProfile:
    """리그 설정을 읽고 검사한다. name 이 없으면 app.yaml 의 active_rig.

    인자:
        name: 리그 이름 (config/rigs/<name>.yaml).
        config_dir: 설정 폴더.

    반환:
        RigProfile.

    예외:
        ProfileError: 파일 없음, 모르는 항목, left/right 누락, 같은 시리얼 중복, 동기 방식 오류.

    사용 예:
        rig = load_rig('mavs_lite')
        print(rig.left.serial, rig.nominal_extrinsics()[1])
    """
    config_dir = Path(config_dir)
    if name is None:
        name = load_app_config(config_dir).get("active_rig")
        if not name:
            raise ProfileError("app.yaml 에 active_rig 가 없습니다.")
    path = config_dir / "rigs" / f"{name}.yaml"
    data = _read_yaml(path)
    where = str(path)
    unknown = set(data) - {"rig", "sync"}
    if unknown:
        raise ProfileError(f"{where}: 알 수 없는 섹션 {sorted(unknown)}")
    rig = _section(RigSection, data.get("rig"), f"{where} [rig]")
    sync_data = dict(data.get("sync") or {})
    sync = _section(SyncSection, sync_data, f"{where} [sync]")
    # 기본값과 합쳐서 일부 항목만 적어도 되게 한다
    sync.hardware = {**SyncSection().hardware, **(sync_data.get("hardware") or {})}
    sync.action = {**SyncSection().action, **(sync_data.get("action") or {})}
    cams: dict[str, RigCamera] = {}
    errs = []
    for i, c in enumerate(rig.cameras or []):
        rc = _section(RigCamera, c, f"{where} [rig.cameras[{i}]]")
        if rc.serial is not None:
            rc.serial = str(rc.serial)
        if rc.role not in ROLES:
            errs.append(f"rig.cameras[{i}].role 은 {ROLES} 중 하나여야 합니다 (지금: {rc.role}).")
            continue
        if rc.role in cams:
            errs.append(f"역할 '{rc.role}' 이 두 번 있습니다.")
        cams[rc.role] = rc
    for role in ROLES:
        if role not in cams:
            errs.append(f"'{role}' 카메라가 없습니다.")
    serials = [c.serial for c in cams.values() if c.serial]
    if len(serials) != len(set(serials)):
        errs.append("왼쪽과 오른쪽 카메라의 시리얼이 같습니다.")
    if sync.mode not in SYNC_MODES:
        errs.append(f"sync.mode 는 {SYNC_MODES} 중 하나여야 합니다.")
    if not (0 < sync.trigger_hz <= 100):
        errs.append("sync.trigger_hz 범위(0~100 Hz)를 벗어났습니다.")
    elif sync.mode == "software_trigger" and sync.max_pair_dt_ms >= 500 / sync.trigger_hz:
        errs.append("software_trigger의 max_pair_dt_ms는 트리거 주기의 절반보다 작아야 합니다.")
    if sync.max_pair_dt_ms <= 0:
        errs.append("sync.max_pair_dt_ms 는 0 보다 커야 합니다.")
    if rig.nominal_baseline_mm <= 0:
        errs.append("rig.nominal_baseline_mm 는 0 보다 커야 합니다.")
    wr = list(rig.working_range_mm or [])
    if len(wr) != 2 or not (0 < wr[0] < wr[1]):
        errs.append("rig.working_range_mm 는 [가까운 거리, 먼 거리] (mm, 가까운 < 먼) 이어야 합니다.")
    if errs:
        raise ProfileError(f"[{name}] 리그 설정 검증 실패:\n  - " + "\n  - ".join(errs))
    return RigProfile(name=name, rig=rig, sync=sync, cameras=cams)


class StereoRig(CameraGroup):
    """실제 카메라 2대 묶음 (CameraGroup 상속). 연결할 때 시리얼을 확인하고(좌우 바뀜 방지), 동기 방식을 설정하고,
    두 스트림에서 짝 맞춘 프레임을 만든다.
    """
    def __init__(self, rig: RigProfile, config_dir: Path = CONFIG_DIR):
        """리그 설정으로 카메라 2대 객체를 만든다 (열기는 open()).

        인자:
            rig: 리그 설정.
            config_dir: 설정 폴더.
        """
        from .camera import Camera
        from .sync import FramePairer
        super().__init__()
        self.rig = rig  # 리그 설정
        self.profiles = {r: rig.camera_profile(r, config_dir) for r in ROLES}  # 역할별 카메라 프로파일
        self.cams.update({r: Camera(self.profiles[r]) for r in ROLES})  # 역할별 Camera
        for cam in self.cams.values():
            cam.link_share = len(self.cams)   # 두 대가 한 포트를 나눠 쓴다고 보고 속도를 정한다
        self.pairer = FramePairer(rig.sync.max_pair_dt_ms)  # 프레임 짝짓기
        self._trigger = None  # 트리거 송신 스레드 (TriggerLoop), 자유 실행 모드에서는 사용하지 않음

    # ------------------------------------------------------------------ 연결
    def open(self) -> None:
        """두 카메라를 열고 시리얼을 확인한 뒤 동기 방식을 설정한다. 실패하면 둘 다 닫는다.

        예외:
            CameraError: 시리얼(또는 IP)이 비어 있거나, 카메라를 못 열었거나, 열린 카메라의 시리얼이 리그 설정과 다를 때.
        """
        from .sync import configure_sync
        self.check_device_ids()
        try:
            for role in ROLES:
                cam = self.cams[role]
                cam.open()
                want = self.rig.cameras[role].serial
                got = str(cam.info().get("serial") or "")
                if want and got and want != got:
                    raise CameraError(f"{role} 카메라 시리얼이 다릅니다 (설정 {want}, 연결 {got}). "
                                      "좌우가 바뀌었거나 다른 카메라입니다.")
            configure_sync(self.cams["left"], self.cams["right"], self.rig.sync)
        except Exception:
            self.close()
            raise

    def check_device_ids(self) -> None:
        """두 카메라 모두 시리얼(또는 IP)이 있고 서로 다른지 확인한다.

        시리얼이 비어 있으면 두 카메라가 모두 '처음 찾은 카메라'를 열려고 해서 좌우가 임의로 정해지거나
        두 번째 카메라가 '사용 중' 오류로 실패한다. 그래서 열기 전에 막는다.

        예외:
            CameraError: 시리얼과 IP 가 모두 없는 카메라가 있거나, 좌우가 같은 시리얼·IP 일 때.
        """
        names = {"left": "왼쪽", "right": "오른쪽"}
        cams = {r: self.profiles[r].camera for r in ROLES}
        missing = [names[r] for r in ROLES if not (cams[r].serial or cams[r].ip)]
        if missing:
            raise CameraError(f"리그 '{self.rig.name}' 의 {' / '.join(missing)} 카메라 시리얼(또는 IP)이 비어 있습니다. "
                              f"`python -m app.cli devices` 로 시리얼을 확인해 config/rigs/{self.rig.name}.yaml 에 적으세요.")
        for field, label in (("serial", "시리얼"), ("ip", "IP")):
            left, right = getattr(cams["left"], field), getattr(cams["right"], field)
            if left and left == right:
                raise CameraError(f"리그 '{self.rig.name}' 의 왼쪽과 오른쪽 카메라 {label} 가 같습니다.")

    # ------------------------------------------------------------------ 취득
    def start_stream(self) -> None:
        """두 카메라 스트림을 시작하고, 자유 실행 모드가 아니면 트리거 송신 스레드도 시작한다."""
        from .sync import TriggerLoop, make_trigger_fn
        super().start_stream()
        fn = make_trigger_fn(self.cams["left"], self.cams["right"], self.rig.sync)
        if fn is not None:
            self._trigger = TriggerLoop(fn, self.rig.sync.trigger_hz)
            self._trigger.start()

    def stop_stream(self) -> None:
        """트리거 송신과 두 스트림을 멈춘다."""
        if self._trigger is not None:
            self._trigger.stop()
            self._trigger = None
        super().stop_stream()

    def latest_pair(self) -> FramePair | None:
        """두 카메라의 최신 프레임으로 새 짝을 만든다. 새 짝이 없거나 시각 차가 기준을 넘으면 None.

        반환:
            FramePair 또는 None.
        """
        for role, err in self.stream_errors().items():
            self.stream_error = f"{role}: {err}"
        return self.pairer.offer(self.cams["left"].latest_frame_meta(),
                                 self.cams["right"].latest_frame_meta())

    def stream_stats(self) -> dict:
        """양쪽 취득 실패 수와 송신 중인 트리거의 오류를 화면에 전달한다.

        반환:
            {incomplete: 역할별 취득 실패 수, trigger_error: 마지막 트리거 오류 또는 None}.
        """
        loop = self._trigger
        return {"incomplete": self.incomplete_counts(),
                "trigger_error": loop.last_error if loop else None}

    def info(self) -> dict[str, Any]:
        """리그와 두 카메라 정보.

        반환:
            {rig, sync_mode, left: {...}, right: {...}}.
        """
        return {"rig": self.rig.name, "sync_mode": self.rig.sync.mode,
                **{r: self.cams[r].info() for r in ROLES}}
