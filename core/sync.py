"""스테레오 카메라 동기화: 트리거 설정, 트리거 송신 스레드, 프레임 짝짓기.

동기 방식 (config/rigs/<이름>.yaml 의 sync.mode):
- software : 두 카메라가 각자 찍고, PC 수신 시각이 가까운 프레임끼리 짝 (배선 없음, 정지 물체용)
- software_trigger : PC가 매 주기 왼쪽, 오른쪽에 한 장씩 촬영 명령을 보냄 (정지 물체용)
- hardware : PC 가 주 카메라에 소프트웨어 트리거 → 주 카메라 출력선(노출 중 신호) → 보조 카메라 입력선 (배선 1개)
- action   : PC 가 이더넷 액션 커맨드 한 번으로 두 카메라를 동시에 트리거 (배선 없음, 카메라 지원 필요)

카메라를 다루는 코드는 모두 core/ 에 둔다.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import numpy as np

from .errors import CameraError

log = logging.getLogger(__name__)


class FramePairer:
    """두 카메라의 '최신 프레임' 정보로 짝을 만든다. 같은 프레임을 두 번 쓰지 않고,
    수신 시각 차가 기준을 넘으면 오래된 쪽을 버리고 다음 프레임을 기다린다.
    """
    def __init__(self, max_dt_ms: float):
        """짝짓기 기준을 정한다.

        인자:
            max_dt_ms: 짝으로 인정하는 최대 수신 시각 차 (ms).
        """
        self.max_dt_ms = float(max_dt_ms)  # 짝 기준 (ms)
        self._used = {"left": 0, "right": 0}  # 이미 짝에 쓴(또는 버린) 프레임 번호
        self.n_pairs = 0  # 만든 짝 수
        self.last_rejected_dt_ms: float | None = None
        self.n_rejected = 0  # 시각 차가 커서 버린 프레임 수

    def offer(self, left_meta: tuple, right_meta: tuple):
        """두 카메라의 최신 프레임 정보를 받아, 새 짝이 되면 FramePair 를 돌려준다.

        인자:
            left_meta: (프레임 번호, 이미지, 수신 시각 ns, 카메라 타임스탬프) — Camera.latest_frame_meta().
            right_meta: 오른쪽 카메라의 같은 형식.

        반환:
            FramePair 또는 None (새 프레임이 한쪽에 없거나 시각 차가 큼).

        사용 예:
            pairer = FramePairer(30)
            pair = pairer.offer(cam_l.latest_frame_meta(), cam_r.latest_frame_meta())
        """
        from .rig import FramePair
        lid, limg, lt = left_meta[0], left_meta[1], left_meta[2]
        rid, rimg, rt = right_meta[0], right_meta[1], right_meta[2]
        if limg is None or rimg is None:
            return None
        if lid <= self._used["left"] or rid <= self._used["right"]:
            return None
        dt_ms = abs(lt - rt) / 1e6
        if dt_ms > self.max_dt_ms:
            # 오래된 쪽을 버리고 다음 프레임을 기다린다
            self.last_rejected_dt_ms = dt_ms
            self.n_rejected += 1
            if lt < rt:
                self._used["left"] = lid
            else:
                self._used["right"] = rid
            return None
        self._used["left"], self._used["right"] = lid, rid
        self.n_pairs += 1
        return FramePair(pair_id=self.n_pairs, left=limg, right=rimg, t_left_ns=lt, t_right_ns=rt,
                         left_frame_id=int(lid), right_frame_id=int(rid),
                         left_cam_ts=left_meta[3] if len(left_meta) > 3 else None,
                         right_cam_ts=right_meta[3] if len(right_meta) > 3 else None)

    def stats(self) -> dict:
        """짝짓기 통계 (화면 표시용).

        반환:
            {pairs, rejected, max_dt_ms}.
        """
        return {"pairs": self.n_pairs, "rejected": self.n_rejected, "max_dt_ms": self.max_dt_ms}


class TriggerLoop:
    """일정 주기로 트리거 함수를 부르는 스레드 (자유 실행 모드 제외)."""
    def __init__(self, fn: Callable[[], None], hz: float):
        """트리거 함수와 주기를 받는다.

        인자:
            fn: 한 번 트리거하는 함수 (인자 없음).
            hz: 주기 (Hz).
        """
        self.fn = fn  # 트리거 함수
        self.period = 1.0 / max(float(hz), 0.1)  # 주기 (초)
        self.count = 0  # 보낸 트리거 수
        self.last_error: str | None = None  # 마지막 트리거 오류
        self._stop = threading.Event()  # 종료 신호
        self._thread: threading.Thread | None = None  # 송신 스레드

    def start(self) -> None:
        """송신 스레드를 시작한다."""
        if self._thread is not None:
            return
        self._stop.clear()

        def run():
            """송신 스레드 본체: 주기마다 fn() 을 부른다. 오류는 기록만 하고 계속한다."""
            nxt = time.perf_counter()
            while not self._stop.is_set():
                try:
                    self.fn()
                    self.count += 1
                    self.last_error = None
                except Exception as e:
                    if self.last_error is None:
                        log.error("트리거 오류: %s", e)
                    self.last_error = str(e)
                # 전송이 늦어진 경우 밀린 명령을 몰아서 보내지 않는다.
                nxt += self.period
                now = time.perf_counter()
                if nxt <= now:
                    nxt = now + self.period
                self._stop.wait(nxt - now)

        self._thread = threading.Thread(target=run, name="stereo-trigger", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """송신 스레드를 멈춘다."""
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=2)
        self._thread = None


def configure_sync(left, right, sync) -> None:
    """동기 방식에 맞게 두 카메라의 트리거를 설정한다.

    인자:
        left: 왼쪽 Camera.
        right: 오른쪽 Camera.
        sync: 리그 설정의 SyncSection.

    예외:
        CameraError: 모르는 동기 방식.
    """
    cams = {"left": left, "right": right}
    if sync.mode == "software":
        for cam in cams.values():
            cam.set_free_run()
    elif sync.mode == "software_trigger":
        for role, cam in cams.items():
            cam.set_trigger("Software")
            # 일부 카메라는 쓰기 불가 노드를 건너뛰므로 자유 실행 상태로 남지 않았는지 읽어 본다.
            for name, expected in (("TriggerSelector", "FrameStart"), ("TriggerMode", "On"),
                                   ("TriggerSource", "Software")):
                if cam.get(name) != expected:
                    raise CameraError(f"{role} 카메라에 {name}={expected} 설정이 적용되지 않았습니다.")
    elif sync.mode == "hardware":
        hw = sync.hardware
        master_role = hw.get("master", "left")
        slave_role = "right" if master_role == "left" else "left"
        master, slave = cams[master_role], cams[slave_role]
        master.set_trigger("Software")
        master.set_output_line(hw.get("master_output_line", "Line2"), "ExposureActive")
        slave.set_trigger(hw.get("slave_input_line", "Line1"), hw.get("activation", "RisingEdge"))
    elif sync.mode == "action":
        a = sync.action
        for cam in cams.values():
            cam.set_action_keys(a["device_key"], a["group_key"], a["group_mask"])
            cam.set_trigger("Action1")
    else:
        raise CameraError(f"모르는 동기 방식: {sync.mode}")


def issue_action_command(device_key: int, group_key: int, group_mask: int,
                         broadcast: str = "255.255.255.255") -> None:
    """GigE 액션 커맨드를 보낸다 (같은 키를 가진 카메라들이 동시에 한 장 찍는다).

    인자:
        device_key: 장치 키.
        group_key: 그룹 키.
        group_mask: 그룹 마스크.
        broadcast: 보낼 브로드캐스트 주소 (카메라 서브넷의 브로드캐스트, 예: '192.168.10.255').

    예외:
        CameraError: pylon GigE 전송 계층을 쓸 수 없을 때.
    """
    from .camera import _pylon
    pylon, _ = _pylon()
    try:
        tl = pylon.TlFactory.GetInstance().CreateTl("BaslerGigE")
        tl.IssueActionCommandNoWait(int(device_key), int(group_key), int(group_mask), str(broadcast))
    except Exception as e:
        raise CameraError(f"액션 커맨드를 보낼 수 없습니다: {e}") from e


def make_trigger_fn(left, right, sync) -> Callable[[], None] | None:
    """동기 방식에 맞는 '한 번 트리거' 함수를 만든다 (software 모드는 트리거가 없으므로 None).

    인자:
        left: 왼쪽 Camera.
        right: 오른쪽 Camera.
        sync: SyncSection.

    반환:
        인자 없는 함수 또는 None.
    """
    if sync.mode == "software_trigger":
        def trigger_pair() -> None:
            """같은 주기에 두 명령을 연달아 보낸다. 실제 동시 노출은 보장하지 않는다."""
            left.software_trigger()
            right.software_trigger()
        return trigger_pair
    if sync.mode == "hardware":
        master = left if sync.hardware.get("master", "left") == "left" else right
        return master.software_trigger
    if sync.mode == "action":
        a = sync.action
        return lambda: issue_action_command(a["device_key"], a["group_key"], a["group_mask"],
                                            a.get("broadcast", "255.255.255.255"))
    return None


def frame_time_offsets_ms(pairs_dt_ms: list[float]) -> dict:
    """짝 시간 차 목록의 요약 (리포트용).

    인자:
        pairs_dt_ms: 짝별 수신 시각 차 (ms).

    반환:
        {n, mean, max} (비어 있으면 n=0).
    """
    if not pairs_dt_ms:
        return {"n": 0}
    a = np.asarray(pairs_dt_ms, float)
    return {"n": int(a.size), "mean": round(float(a.mean()), 3), "max": round(float(a.max()), 3)}
