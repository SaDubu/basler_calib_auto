"""멀티 카메라 뷰: 최대 8대 카메라를 동시에 열어 각자 최신 프레임을 받는다.

카메라마다 기존 Camera / FakeCamera 를 그대로 쓰고(스트림 스레드, 프로파일 설정 동일),
CameraGroup 을 상속해서 닫기·스트림·끊김 확인은 스테레오와 같은 코드를 쓴다.
한 대가 열리지 않아도 나머지는 계속 쓸 수 있도록 카메라마다 슬롯(CameraSlot)에 오류를 따로 기록한다.

효율:
    - 각 카메라는 pylon 'LatestImageOnly' 스트림 → 처리 쪽이 느려도 프레임이 쌓이지 않는다.
    - max_fps 를 주면 카메라 프레임 속도를 그 이하로 낮춰서 GigE 대역폭과 PC 의 색 변환(디모자이크) 부담을 줄인다.
      (프로파일 파일은 바꾸지 않고, 멀티 뷰로 연 동안만 적용)

카메라별 실행 제어 (칸마다 따로):
    - 실행 / 정지: 한 칸만 멈춰도 나머지는 계속 찍는다 (멈춘 칸은 대역폭을 쓰지 않는다).
    - 실행 방식(RunSettings.mode): continuous(연속, 칸별 fps) / interval(주기 촬영, N초마다 소프트웨어 트리거)
      / manual(수동, '찍기'를 누를 때 한 장) / hardware(외부 신호 입력선으로 한 장씩).
    - 시작 지연(delay_s): '실행'을 누른 뒤 이 시간이 지나야 그 칸이 찍기 시작한다 → 칸마다 실행 시점을 다르게 할 수 있다.
    주기 촬영과 시작 지연은 묶음 하나의 스케줄러 스레드가 처리한다.

    group = MultiCamera(devices[:4], max_fps=10)
    group.open(); group.start_stream()
    group.configure_slot(1, RunSettings(mode="interval", interval_s=2.0, delay_s=0.5))
    for slot in group.slots:
        fid, img = slot.latest_frame()
    group.close()
"""
from __future__ import annotations

import copy
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .discovery import open_device
from .errors import CameraError
from .group import CameraGroup
from .profile import CONFIG_DIR, CameraProfile, load_profile

log = logging.getLogger(__name__)

MAX_CAMERAS = 8  # 동시에 열 수 있는 최대 카메라 수
RUN_MODES = {"continuous": "연속", "interval": "주기 촬영", "manual": "수동 (한 장씩)", "hardware": "외부 신호"}  # 실행 방식
TRIGGER_LINES = ("Line1", "Line2", "Line3", "Line4")  # 외부 신호 입력선 이름 (카메라 모델마다 쓸 수 있는 선이 다름)
MIN_INTERVAL_S, MAX_INTERVAL_S = 0.05, 3600.0  # 주기 촬영 간격 범위 (초)
MAX_DELAY_S = 3600.0  # 시작 지연 최대 (초)


@dataclass
class RunSettings:
    """칸 하나의 실행 방식 (지금 연결에만 적용, 프로파일 파일은 그대로)."""
    mode: str = "continuous"  # continuous / interval / manual / hardware
    fps: float | None = None  # 연속 모드 프레임 속도 (None = 프로파일 값과 멀티 뷰 상한 중 작은 값)
    interval_s: float = 1.0  # 주기 촬영 간격 (초)
    delay_s: float = 0.0  # '실행' 뒤 첫 촬영(또는 연속 시작)까지 기다릴 시간 (초)
    line: str = "Line1"  # 외부 신호 입력선
    autosave: bool = False  # 트리거로 찍힌 장마다 데이터셋에 저장 (연속 모드에서는 쓸 수 없음)

    def validate(self, max_fps: float | None = None) -> "RunSettings":
        """값을 검사해서 정리한 복사본을 돌려준다.

        인자:
            max_fps: 연속 모드 fps 상한 (None 이면 상한 없음).

        반환:
            검사한 RunSettings.

        예외:
            CameraError: 모르는 방식이거나 값이 범위를 벗어났을 때.
        """
        r = copy.copy(self)
        if r.mode not in RUN_MODES:
            raise CameraError(f"모르는 실행 방식입니다: {r.mode} (가능: {', '.join(RUN_MODES)})")
        if r.fps is not None:
            r.fps = float(r.fps)
            if not 0.1 <= r.fps <= 1000:
                raise CameraError("프레임 속도는 0.1 ~ 1000 fps 사이여야 합니다.")
            if max_fps and r.fps > max_fps:
                raise CameraError(f"프레임 속도는 이 카메라 최대 {max_fps:g} fps 이하로 정하세요.")
        r.interval_s = float(r.interval_s)
        if not MIN_INTERVAL_S <= r.interval_s <= MAX_INTERVAL_S:
            raise CameraError(f"촬영 간격은 {MIN_INTERVAL_S:g} ~ {MAX_INTERVAL_S:g} 초 사이여야 합니다.")
        r.delay_s = float(r.delay_s)
        if not 0 <= r.delay_s <= MAX_DELAY_S:
            raise CameraError(f"시작 지연은 0 ~ {MAX_DELAY_S:g} 초 사이여야 합니다.")
        if r.line not in TRIGGER_LINES:
            raise CameraError(f"외부 신호 입력선은 {', '.join(TRIGGER_LINES)} 중 하나입니다.")
        if r.autosave and r.mode == "continuous":
            raise CameraError("연속 모드에서는 자동 저장을 쓸 수 없습니다 (주기·수동·외부 신호 모드에서 쓰세요).")
        return r

    def to_dict(self) -> dict[str, Any]:
        """화면(JSON)용 dict.

        반환:
            {mode, mode_name, fps, interval_s, delay_s, line, autosave}.
        """
        return {**asdict(self), "mode_name": RUN_MODES[self.mode]}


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
    run: RunSettings = field(default_factory=RunSettings)  # 실행 방식
    running: bool = False  # 사용자가 '실행' 상태로 둔 칸인지 (정지면 False)
    start_at: float | None = None  # 시작 지연 중이면 실제로 시작할 시각 (time.monotonic)
    next_trigger: float | None = None  # 주기 촬영의 다음 트리거 시각 (time.monotonic)
    triggers: int = 0  # 이번 실행에서 보낸 트리거 수
    max_fps: float | None = None  # 이 카메라 프로파일의 원래 프레임 속도 (연속 모드 fps 상한)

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
            {index, device_id, name, serial, model, profile, ok, error, width, height, exposure_us, gain_db, frame_rate,
             max_fps, run, running, state, starts_in_s, next_trigger_in_s, triggers}.
        """
        acq = self.profile.acquisition if self.profile else None
        now = time.monotonic()
        return {
            "index": self.index, "device_id": self.device.get("id"), "name": self.device.get("name"),
            "serial": self.device.get("serial"), "model": self.info.get("model") or self.device.get("model"),
            "placeholder": bool(self.device.get("placeholder")),
            "profile": self.profile.name if self.profile else self.profile_name,
            "ok": self.ok, "error": self.error,
            "width": self.info.get("width"), "height": self.info.get("height"),
            "exposure_us": acq.exposure_us if acq else None, "gain_db": acq.gain_db if acq else None,
            "frame_rate": acq.frame_rate if acq else None, "max_fps": self.max_fps,
            "run": self.run.to_dict(), "running": self.running, "state": self.state(),
            "starts_in_s": round(max(0.0, self.start_at - now), 1) if self.start_at is not None else None,
            "next_trigger_in_s": round(max(0.0, self.next_trigger - now), 1) if self.next_trigger is not None else None,
            "triggers": self.triggers,
        }

    def state(self) -> str:
        """칸 상태 한 단어.

        반환:
            'error' (열기 실패·끊김) / 'stopped' / 'waiting' (시작 지연 중) / 'running'.
        """
        if not self.ok:
            return "error"
        if not self.running:
            return "stopped"
        if self.start_at is not None:
            return "waiting"
        return "running"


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
        self._sched_lock = threading.RLock()  # 칸 실행 상태(running/start_at/next_trigger) 보호
        self._wake = threading.Event()  # 스케줄러를 깨우는 신호 (설정이 바뀌었을 때)
        self._sched_stop = threading.Event()  # 스케줄러 종료 신호
        self._sched: threading.Thread | None = None  # 스케줄러 스레드 (시작 지연, 주기 촬영)
        self.on_trigger: Callable[[int], None] | None = None  # 트리거를 보낸 뒤 부를 함수 (칸 번호), 선택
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
            slot.max_fps = float(prof.acquisition.frame_rate)
            if self.max_fps and prof.acquisition.frame_rate > self.max_fps:
                prof.acquisition.frame_rate = float(self.max_fps)
                cam.set_frame_rate(self.max_fps)
            slot.cam, slot.profile, slot.error = cam, prof, None
            slot.info = cam.info()
            self.cams[slot.key] = cam
            if slot.run.mode != "continuous" or slot.run.fps:
                self._apply_run(slot)
            if self._streaming and slot.running:
                self._begin(slot)
        except Exception as e:
            log.error("멀티 뷰 %d번 카메라 열기 실패 (%s): %s", index + 1, slot.device.get("id"), e)
            if cam is not None:
                try:
                    cam.close()
                except Exception as ce:  # pragma: no cover
                    log.warning("실패한 카메라 닫기 오류: %s", ce)
            slot.cam, slot.error, slot.info = None, str(e), {}
        return slot

    def start_stream(self, indexes: list[int] | None = None) -> None:
        """칸들을 실행 상태로 바꾸고 스트림을 시작한다 (칸마다 시작 지연이 있으면 그만큼 뒤에 시작).
        이후 다시 여는 칸도 실행 상태면 자동으로 시작한다.

        인자:
            indexes: 실행할 칸 번호 (None 이면 모든 칸).
        """
        self._streaming = True
        self._ensure_scheduler()
        for i in (range(len(self.slots)) if indexes is None else indexes):
            self.start_slot(i)

    def stop_stream(self) -> None:
        """모든 칸의 스트림과 스케줄러를 멈춘다 (칸의 '실행' 표시도 끈다)."""
        self._streaming = False
        self._sched_stop.set()
        self._wake.set()
        if self._sched is not None and self._sched is not threading.current_thread():
            self._sched.join(timeout=2)
        self._sched = None
        with self._sched_lock:
            for slot in self.slots:
                slot.running, slot.start_at, slot.next_trigger = False, None, None
        super().stop_stream()

    # ------------------------------------------------------------------ 칸별 실행 제어
    def _ensure_scheduler(self) -> None:
        """스케줄러 스레드가 없으면 시작한다."""
        if self._sched is not None and self._sched.is_alive():
            return
        self._sched_stop.clear()
        self._sched = threading.Thread(target=self._schedule_loop, name="multiview-schedule", daemon=True)
        self._sched.start()

    def _apply_run(self, slot: CameraSlot) -> None:
        """칸의 실행 방식을 카메라에 적용한다 (스트림을 멈춘 상태에서 부른다).

        인자:
            slot: 칸.
        """
        cam, r = slot.cam, slot.run
        if r.mode == "continuous":
            cam.set_free_run()
            fps = r.fps
            if not fps:   # 지정하지 않았으면 프로파일 값과 멀티 뷰 상한 중 작은 값
                caps = [x for x in (slot.max_fps, self.max_fps) if x]
                fps = min(caps) if caps else None
            if fps:
                cam.set_frame_rate(float(fps))
                slot.profile.acquisition.frame_rate = float(fps)
        elif r.mode in ("interval", "manual"):
            cam.set_trigger("Software")
        else:
            cam.set_trigger(r.line)

    def _begin(self, slot: CameraSlot) -> None:
        """칸 시작: 시작 지연이 있으면 예약만, 없으면 바로 스트림 시작.

        인자:
            slot: 칸 (카메라가 열려 있어야 함).
        """
        with self._sched_lock:
            slot.triggers = 0
            slot.next_trigger = None
            if slot.run.delay_s > 0:
                slot.start_at = time.monotonic() + slot.run.delay_s
            else:
                slot.start_at = None
                self._start_now(slot)
        self._wake.set()

    def _start_now(self, slot: CameraSlot) -> None:
        """칸의 스트림을 지금 시작한다 (주기 촬영이면 첫 트리거를 바로 예약).

        인자:
            slot: 칸.
        """
        slot.cam.start_stream()
        if slot.run.mode == "interval":
            slot.next_trigger = time.monotonic()

    def start_slot(self, index: int) -> CameraSlot:
        """칸 하나를 실행한다 (다른 칸은 그대로). 열려 있지 않은 칸은 '실행' 표시만 하고 다시 열 때 시작한다.

        인자:
            index: 슬롯 번호.

        반환:
            그 슬롯.
        """
        slot = self._slot(index)
        self._streaming = True
        self._ensure_scheduler()
        with self._sched_lock:
            if slot.cam is not None:
                slot.cam.stop_stream()
            slot.running = True
            if slot.cam is not None:
                self._begin(slot)
        return slot

    def stop_slot(self, index: int) -> CameraSlot:
        """칸 하나를 멈춘다 (카메라는 열어 둔 채 영상 받기만 멈춤, 다른 칸은 그대로).

        인자:
            index: 슬롯 번호.

        반환:
            그 슬롯.
        """
        slot = self._slot(index)
        with self._sched_lock:
            slot.running, slot.start_at, slot.next_trigger = False, None, None
            if slot.cam is not None:
                slot.cam.stop_stream()
        return slot

    def configure_slot(self, index: int, run: RunSettings) -> CameraSlot:
        """칸 하나의 실행 방식을 바꾼다. 실행 중이면 잠깐 멈췄다가 새 방식으로 다시 시작한다 (시작 지연 포함).

        인자:
            index: 슬롯 번호.
            run: 새 실행 방식.

        반환:
            그 슬롯.

        예외:
            CameraError: 값이 잘못되었거나 카메라가 그 방식을 지원하지 않을 때 (이때는 예전 방식으로 되돌린다).
        """
        slot = self._slot(index)
        new = run.validate(slot.max_fps)
        with self._sched_lock:
            old = slot.run
            was_running = slot.running and slot.cam is not None
            if slot.cam is not None:
                slot.cam.stop_stream()
                slot.start_at = slot.next_trigger = None
                try:
                    slot.run = new
                    self._apply_run(slot)
                except Exception as e:
                    slot.run = old
                    try:
                        self._apply_run(slot)
                    finally:
                        if was_running:
                            self._begin(slot)
                    raise CameraError(f"{index + 1}번 칸에 실행 방식을 적용하지 못했습니다: {e}") from e
            else:
                slot.run = new
            if was_running:
                self._begin(slot)
        return slot

    def trigger_slot(self, index: int) -> CameraSlot:
        """칸 하나에 지금 한 장 찍으라는 신호(소프트웨어 트리거)를 보낸다 (수동·주기 촬영 모드).

        인자:
            index: 슬롯 번호.

        반환:
            그 슬롯.

        예외:
            CameraError: 연속·외부 신호 모드이거나, 실행 중이 아니거나, 시작 지연 중일 때.
        """
        slot = self._slot(index)
        if slot.run.mode not in ("interval", "manual"):
            raise CameraError(f"{index + 1}번 칸은 '{RUN_MODES[slot.run.mode]}' 모드라서 한 장 찍기를 쓸 수 없습니다.")
        with self._sched_lock:
            if slot.cam is None or not slot.running:
                raise CameraError(f"{index + 1}번 칸이 실행 중이 아닙니다. 먼저 '실행'을 누르세요.")
            if slot.start_at is not None:
                raise CameraError(f"{index + 1}번 칸은 시작 지연 중입니다.")
            self._fire(slot)
        return slot

    def _fire(self, slot: CameraSlot) -> None:
        """칸에 소프트웨어 트리거를 보낸다 (실패하면 로그만).

        인자:
            slot: 칸.
        """
        try:
            slot.cam.software_trigger()
            slot.triggers += 1
        except Exception as e:
            log.warning("%d번 칸 트리거 실패: %s", slot.index + 1, e)
            return
        if self.on_trigger is not None:
            try:
                self.on_trigger(slot.index)
            except Exception:  # pragma: no cover
                log.exception("on_trigger 오류")

    def _schedule_loop(self) -> None:
        """스케줄러 스레드: 시작 지연이 끝난 칸을 시작하고, 주기 촬영 칸에 때맞춰 트리거를 보낸다."""
        while not self._sched_stop.is_set():
            now = time.monotonic()
            due: list[float] = []
            with self._sched_lock:
                for slot in self.slots:
                    if not slot.running or slot.cam is None:
                        continue
                    if slot.start_at is not None:
                        if now >= slot.start_at:
                            slot.start_at = None
                            try:
                                self._start_now(slot)
                            except Exception as e:
                                log.error("%d번 칸 시작 실패: %s", slot.index + 1, e)
                                slot.error = str(e)
                                continue
                        else:
                            due.append(slot.start_at)
                            continue
                    if slot.run.mode == "interval" and slot.next_trigger is not None:
                        if now >= slot.next_trigger:
                            self._fire(slot)
                            # 밀린 주기는 건너뛴다 (PC 가 잠깐 멈춰도 한꺼번에 몰아 찍지 않게)
                            nxt = slot.next_trigger + slot.run.interval_s
                            slot.next_trigger = nxt if nxt > now else now + slot.run.interval_s
                        due.append(slot.next_trigger)
            wait = min(due) - time.monotonic() if due else 0.5
            self._wake.wait(max(0.001, min(wait, 0.5)))
            self._wake.clear()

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
    def _slot(self, index: int) -> CameraSlot:
        """번호로 칸을 찾는다.

        인자:
            index: 슬롯 번호.

        반환:
            CameraSlot.

        예외:
            CameraError: 없는 번호일 때.
        """
        if not 0 <= index < len(self.slots):
            raise CameraError(f"없는 칸 번호입니다: {index + 1}")
        return self.slots[index]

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
