"""멀티 뷰 자동 저장: '자동 저장'을 켠 칸에 새 프레임이 찍히면 데이터셋에 한 장씩 저장한다.

MultiViewService 에서 떼어 낸 부분. 칸 상태는 MultiCamera.run_status() 로만 읽고(직접 필드를 만지지 않음),
실제 저장(촬영 정보 만들기 + 데이터셋 쓰기)은 서비스가 넘긴 save 함수가 한다.

    saver = AutoSaver(lock, get_group=lambda: svc.group, save=svc._save_frame)
    saver.start()
    saver.stats(1)   # {'saved': 3, 'skipped': 0, 'error': None}
    saver.stop()
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

if TYPE_CHECKING:
    from core import CameraSlot, MultiCamera

log = logging.getLogger(__name__)

POLL_S = 0.02  # 새 프레임 확인 간격 (초)

SaveFn = Callable[["CameraSlot", int, np.ndarray, int, int], None]  # (칸, 프레임 번호, 사진, 받은 시각 ns, 카메라 tick)


@dataclass
class _SlotStats:
    """칸 하나의 자동 저장 현황."""
    last_fid: int  # 마지막으로 본 프레임 번호
    saved: int = 0  # 저장한 장 수
    skipped: int = 0  # 저장하는 동안 지나가 버린 장 수
    error: str | None = None  # 마지막 저장 오류 (성공하면 None)


class AutoSaver:
    """자동 저장 스레드 하나와 칸별 저장 현황."""

    def __init__(self, lock: threading.RLock, get_group: Callable[[], "MultiCamera | None"], save: SaveFn):
        """자동 저장기를 만든다 (스레드는 start()).

        인자:
            lock: 카메라 묶음을 보호하는 잠금 (서비스의 잠금, 묶음이 닫히는 중에 읽지 않게).
            get_group: 지금 열린 묶음을 돌려주는 함수 (없거나 저장할 수 없으면 None).
            save: 한 장 저장 함수 (실패하면 예외).
        """
        self._lock = lock  # 묶음 보호 잠금 (서비스 것)
        self._get_group = get_group  # 묶음 찾기
        self._save = save  # 한 장 저장
        self._stats: dict[int, _SlotStats] = {}  # 칸 → 저장 현황
        self._stats_lock = threading.Lock()  # _stats 보호
        self._stop = threading.Event()  # 종료 신호
        self._thread: threading.Thread | None = None  # 자동 저장 스레드

    def start(self) -> None:
        """스레드를 시작한다 (이미 돌고 있으면 그대로)."""
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="multiview-autosave", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """스레드를 멈춘다."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None

    def reset(self, index: int | None = None) -> None:
        """저장 현황을 지운다 (칸 설정을 바꾸거나 묶음을 닫을 때).

        인자:
            index: 칸 번호 (None 이면 모든 칸).
        """
        with self._stats_lock:
            if index is None:
                self._stats.clear()
            else:
                self._stats.pop(index, None)

    def stats(self, index: int) -> dict[str, Any]:
        """칸 하나의 저장 현황.

        인자:
            index: 칸 번호.

        반환:
            {saved, skipped, error}.
        """
        with self._stats_lock:
            st = self._stats.get(index)
            return {"saved": st.saved, "skipped": st.skipped, "error": st.error} if st else \
                {"saved": 0, "skipped": 0, "error": None}

    def _collect(self) -> list[tuple["CameraSlot", _SlotStats, int, np.ndarray, int, int]]:
        """새로 찍힌 프레임이 있는 자동 저장 칸을 모은다 (묶음 잠금 안에서 짧게).

        반환:
            [(칸, 현황, 프레임 번호, 사진, 받은 시각 ns, 카메라 tick)].
        """
        todo = []
        with self._lock:
            group = self._get_group()
            if group is None:
                return todo
            for slot in group.slots:
                run = group.run_status(slot.index)
                if not (slot.ok and run.running and run.autosave):
                    continue
                fid, img, recv_ns, cam_ts = slot.latest_frame_meta()
                with self._stats_lock:
                    st = self._stats.setdefault(slot.index, _SlotStats(last_fid=fid))
                    if img is None or fid <= st.last_fid:
                        continue
                    st.skipped += max(0, fid - st.last_fid - 1)
                    st.last_fid = fid
                todo.append((slot, st, fid, img, recv_ns, cam_ts))
        return todo

    def _loop(self) -> None:
        """스레드 본체: 새 프레임을 모아 잠금 밖에서 저장한다.
        저장(PNG 쓰기)하는 동안 온 프레임은 건너뛰고 skipped 로 센다 (프레임이 쌓여 메모리가 늘지 않게).
        """
        while not self._stop.is_set():
            try:
                todo = self._collect()
            except Exception:  # pragma: no cover
                log.exception("자동 저장 확인 오류")
                todo = []
            for slot, st, fid, img, recv_ns, cam_ts in todo:
                try:
                    self._save(slot, fid, img, recv_ns, cam_ts)
                    err = None
                except Exception as e:
                    err = str(e)
                    log.error("%d번 칸 자동 저장 실패: %s", slot.index + 1, e)
                with self._stats_lock:
                    if err is None:
                        st.saved += 1
                    st.error = err
            self._stop.wait(POLL_S)
