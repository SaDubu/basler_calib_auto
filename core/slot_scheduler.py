"""멀티 뷰 칸들의 실행 시점을 맡는 스케줄러.

칸마다 '실행 중인지', '시작 지연이 언제 끝나는지', '다음 자동 트리거가 언제인지', '몇 장 찍었는지'를
이 클래스 안에만 두고, 모두 한 잠금(lock)으로 보호한다. 밖(MultiCamera, 서비스)에서는 메서드로만 바꾸고
status() 가 돌려주는 읽기 전용 RunStatus 로만 읽는다.

언제 트리거를 보낼지는 칸의 실행 방식(core/run_modes.py 의 RunMode)이 정한다.
스레드는 묶음 하나에 하나: 시작 지연이 끝난 칸을 시작하고, 때가 된 칸에 트리거를 보낸다.

    sched = SlotScheduler(on_trigger=lambda i: print(i, "찍음"))
    sched.begin(slot)          # 실행 (시작 지연 포함)
    sched.status(slot).text    # '주기 2초 · 3장'
    sched.shutdown()
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterator

from .errors import CameraError

if TYPE_CHECKING:  # 순환 import 방지 (타입 표시용)
    from .multi import CameraSlot

log = logging.getLogger(__name__)

IDLE_WAIT_S = 0.5  # 할 일이 없을 때 스케줄러가 깨어나는 간격 (초)


@dataclass
class _RunState:
    """칸 하나의 실행 상태 (SlotScheduler 안에서만 바꾼다)."""
    running: bool = False  # 사용자가 '실행' 상태로 둔 칸인지
    start_at: float | None = None  # 시작 지연 중이면 실제로 시작할 시각 (time.monotonic)
    next_trigger: float | None = None  # 다음 자동 트리거 시각 (time.monotonic)
    triggers: int = 0  # 이번 실행에서 보낸 트리거 수
    applied_fps: float | None = None  # 연속 모드에서 실제로 적용한 fps


@dataclass(frozen=True)
class RunStatus:
    """칸 하나의 실행 상태를 한순간 찍어 둔 읽기 전용 값 (화면·자동 저장용)."""
    state: str  # 'error' / 'stopped' / 'waiting' (시작 지연 중) / 'running'
    running: bool  # '실행' 상태인지
    starts_in_s: float | None  # 시작까지 남은 초 (지연 중일 때)
    next_trigger_in_s: float | None  # 다음 자동 트리거까지 남은 초
    triggers: int  # 이번 실행에서 찍은 장 수
    mode: str  # 실행 방식 이름
    can_trigger: bool  # 지금 📸 (한 장 찍기)를 쓸 수 있는 방식인지
    autosave: bool  # 찍힐 때마다 자동 저장하는지
    text: str  # 칸에 보여 줄 짧은 글 ('정지', '시작까지 1.5초', '주기 2초 · 3장' …)

    @property
    def capturing(self) -> bool:
        """지금 실제로 영상을 받는 중인지 (실행 중이고 시작 지연이 끝남).

        반환:
            받는 중이면 True.
        """
        return self.state == "running"

    def to_dict(self) -> dict[str, Any]:
        """화면(JSON)용 dict.

        반환:
            RunStatus 의 모든 항목.
        """
        return asdict(self)


class SlotScheduler:
    """칸별 실행 상태와 시작 지연·자동 트리거를 맡는 스케줄러 (스레드 하나)."""

    def __init__(self, on_trigger: Callable[[int], None] | None = None):
        """스케줄러를 만든다 (스레드는 ensure_started() 에서 시작).

        인자:
            on_trigger: 트리거를 보낸 뒤 부를 함수 (칸 번호), 선택.
        """
        self.on_trigger = on_trigger  # 트리거 뒤 알림 함수
        self._lock = threading.RLock()  # 칸 실행 상태 보호
        self._wake = threading.Event()  # 스레드를 깨우는 신호 (상태가 바뀌었을 때)
        self._stop = threading.Event()  # 스레드 종료 신호
        self._thread: threading.Thread | None = None  # 스케줄러 스레드
        self._slots: dict[int, "CameraSlot"] = {}  # 칸 번호 → 칸 (begin 한 적 있는 칸)
        self._states: dict[int, _RunState] = {}  # 칸 번호 → 실행 상태

    # ------------------------------------------------------------------ 스레드
    @contextmanager
    def locked(self) -> Iterator[None]:
        """칸 상태를 바꾸는 동안 스케줄러가 끼어들지 못하게 잠근다 (카메라 설정을 바꿀 때).

        반환:
            잠근 상태에서 값 없이 한 번 넘긴다 (with 문으로 쓴다). with 블록이 끝나면 잠금을 푼다.
        """
        with self._lock:
            yield

    def ensure_started(self) -> None:
        """스레드가 없으면 시작한다."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="multiview-schedule", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        """스레드를 멈추고 모든 칸을 정지 상태로 만든다 (카메라 스트림은 부른 쪽이 멈춘다)."""
        self._stop.set()
        self._wake.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2)
        self._thread = None
        with self._lock:
            for st in self._states.values():
                st.running, st.start_at, st.next_trigger = False, None, None

    # ------------------------------------------------------------------ 상태 바꾸기
    def _state(self, index: int) -> _RunState:
        """칸 번호의 실행 상태 (없으면 만든다). 잠근 채로 부른다.

        인자:
            index: 칸 번호.

        반환:
            _RunState.
        """
        return self._states.setdefault(index, _RunState())

    def is_running(self, index: int) -> bool:
        """칸이 '실행' 상태인지.

        인자:
            index: 칸 번호.

        반환:
            실행 상태면 True.
        """
        with self._lock:
            return self._state(index).running

    def set_running(self, index: int, running: bool) -> None:
        """칸의 '실행' 표시만 바꾼다 (끄면 예약된 시작·트리거도 지운다). 카메라는 건드리지 않는다.

        인자:
            index: 칸 번호.
            running: 실행 상태로 둘지.
        """
        with self._lock:
            st = self._state(index)
            st.running = running
            if not running:
                st.start_at = st.next_trigger = None
        self._wake.set()

    def pause(self, index: int) -> None:
        """예약된 시작·트리거만 지운다 ('실행' 표시는 그대로, 설정을 바꾸는 동안).

        인자:
            index: 칸 번호.
        """
        with self._lock:
            st = self._state(index)
            st.start_at = st.next_trigger = None

    def set_applied_fps(self, index: int, fps: float | None) -> None:
        """연속 모드에서 실제로 적용한 fps 를 기록한다 (화면 글에 씀).

        인자:
            index: 칸 번호.
            fps: 적용한 fps (None 이면 모름).
        """
        with self._lock:
            self._state(index).applied_fps = fps

    def begin(self, slot: "CameraSlot") -> None:
        """칸 시작: 시작 지연이 있으면 예약만, 없으면 바로 스트림 시작.

        인자:
            slot: 칸 (카메라가 열려 있어야 함).
        """
        with self._lock:
            self._slots[slot.index] = slot
            st = self._state(slot.index)
            st.running, st.triggers, st.next_trigger = True, 0, None
            if slot.run.delay_s > 0:
                st.start_at = time.monotonic() + slot.run.delay_s
            else:
                st.start_at = None
                self._start_now(slot, st)
        self.ensure_started()
        self._wake.set()

    def _start_now(self, slot: "CameraSlot", st: _RunState) -> None:
        """칸의 스트림을 지금 시작하고 첫 자동 트리거를 예약한다 (잠근 채로 부른다).

        인자:
            slot: 칸.
            st: 그 칸의 실행 상태.
        """
        slot.cam.start_stream()
        st.next_trigger = slot.run.mode_obj.first_trigger(time.monotonic(), slot.run)

    def trigger(self, slot: "CameraSlot") -> None:
        """사람이 누른 한 장 찍기 (📸).

        인자:
            slot: 칸.

        예외:
            CameraError: 한 장 찍기를 쓸 수 없는 방식이거나, 실행 중이 아니거나, 시작 지연 중일 때.
        """
        mode = slot.run.mode_obj
        if not mode.can_trigger:
            raise CameraError(f"{slot.index + 1}번 칸은 '{mode.label}' 모드라서 한 장 찍기를 쓸 수 없습니다.")
        with self._lock:
            st = self._state(slot.index)
            if slot.cam is None or not st.running:
                raise CameraError(f"{slot.index + 1}번 칸이 실행 중이 아닙니다. 먼저 '실행'을 누르세요.")
            if st.start_at is not None:
                raise CameraError(f"{slot.index + 1}번 칸은 시작 지연 중입니다.")
            self._fire(slot, st)

    def _fire(self, slot: "CameraSlot", st: _RunState) -> None:
        """칸에 소프트웨어 트리거를 보낸다 (실패하면 로그만). 잠근 채로 부른다.

        인자:
            slot: 칸.
            st: 그 칸의 실행 상태.
        """
        try:
            slot.cam.software_trigger()
            st.triggers += 1
        except Exception as e:
            log.warning("%d번 칸 트리거 실패: %s", slot.index + 1, e)
            return
        if self.on_trigger is not None:
            try:
                self.on_trigger(slot.index)
            except Exception:  # pragma: no cover
                log.exception("on_trigger 오류")

    # ------------------------------------------------------------------ 읽기
    def status(self, slot: "CameraSlot") -> RunStatus:
        """칸의 지금 실행 상태 (읽기 전용 복사본).

        인자:
            slot: 칸.

        반환:
            RunStatus.
        """
        mode = slot.run.mode_obj
        now = time.monotonic()
        with self._lock:
            st = self._state(slot.index)
            running, start_at, nxt, triggers, fps = (st.running, st.start_at, st.next_trigger, st.triggers,
                                                     st.applied_fps)
        if not slot.ok:
            state, text = "error", "오류"
        elif not running:
            state, text = "stopped", "정지 · " + mode.label
        elif start_at is not None:
            state, text = "waiting", f"시작까지 {max(0.0, start_at - now):.1f}초 · {mode.label}"
        else:
            state, text = "running", mode.describe(slot.run, fps, triggers)
        return RunStatus(
            state=state, running=running,
            starts_in_s=round(max(0.0, start_at - now), 1) if start_at is not None else None,
            next_trigger_in_s=round(max(0.0, nxt - now), 1) if nxt is not None else None,
            triggers=triggers, mode=mode.key, can_trigger=mode.can_trigger,
            autosave=bool(slot.run.autosave and mode.allows_autosave), text=text)

    # ------------------------------------------------------------------ 스레드 본체
    def _loop(self) -> None:
        """스케줄러 스레드: 시작 지연이 끝난 칸을 시작하고, 때가 된 칸에 자동 트리거를 보낸다."""
        while not self._stop.is_set():
            now = time.monotonic()
            due: list[float] = []
            with self._lock:
                for index, slot in self._slots.items():
                    st = self._state(index)
                    if not st.running or slot.cam is None:
                        continue
                    if st.start_at is not None:
                        if now < st.start_at:
                            due.append(st.start_at)
                            continue
                        st.start_at = None
                        try:
                            self._start_now(slot, st)
                        except Exception as e:
                            log.error("%d번 칸 시작 실패: %s", index + 1, e)
                            slot.error = str(e)
                            continue
                    if st.next_trigger is not None:
                        if now >= st.next_trigger:
                            self._fire(slot, st)
                            st.next_trigger = slot.run.mode_obj.next_trigger(st.next_trigger, now, slot.run)
                        if st.next_trigger is not None:
                            due.append(st.next_trigger)
            wait = min(due) - time.monotonic() if due else IDLE_WAIT_S
            self._wake.wait(max(0.001, min(wait, IDLE_WAIT_S)))
            self._wake.clear()
