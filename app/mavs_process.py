"""MAVS 모델링 프로세스(`python -m mavs worker`)를 켜고 요청을 주고받는다.

MAVS 는 CUDA 용 OpenCV·CuPy 가 든 자기 가상환경을 쓰므로 코드를 불러오지 않고 프로세스로 연결한다.
표준 입출력에 한 줄에 JSON 하나씩 주고받는다 (규약은 MAVS 의 mavs/worker.py).

    process = MavsProcess("../MAVS", ".venv/Scripts/python.exe")
    info = process.start()                                          # ready 이벤트 (backend, presets, stages ...)
    result = process.request("model", 300, print, scene=..., out=...)
    process.stop()
"""
from __future__ import annotations

import json
import logging
import queue
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger(__name__)

READY_TIMEOUT_S = 60   # 프로세스를 켠 뒤 ready 이벤트까지
STOP_TIMEOUT_S = 3     # 입력을 닫은 뒤 스스로 끝나기를 기다리는 시간
LOG_LINES = 20         # 비정상 종료 때 기록할 마지막 로그 줄 수


class MavsJobError(RuntimeError):
    """요청 하나가 실패했다. 프로세스는 살아 있어 다음 요청을 받을 수 있다."""


class MavsProcessError(RuntimeError):
    """프로세스를 켜지 못했거나 도중에 끝났거나 응답이 없다. 다시 켜야 한다."""


class MavsProcess:
    """프로세스 하나. request() 는 한 스레드에서만 부르고 stop() 은 어디서나 부를 수 있다."""

    def __init__(self, mavs_dir: str | Path, python: str | Path):
        """실행할 위치를 정한다 (아직 켜지 않는다).

        인자:
            mavs_dir: MAVS 폴더.
            python: MAVS 가상환경의 파이썬 (mavs_dir 기준 상대 경로 또는 절대 경로).
        """
        self.mavs_dir = Path(mavs_dir).resolve()  # MAVS 폴더 (작업 폴더로도 쓴다)
        self.python = self.mavs_dir / python  # 실행할 파이썬
        self._proc: subprocess.Popen | None = None  # 켜 둔 프로세스
        self._events: queue.Queue[dict | None] = queue.Queue()  # 받은 이벤트 (None = 출력이 닫힘)
        self._log: deque[str] = deque(maxlen=LOG_LINES)  # 마지막 로그
        self._serial = 0  # 요청 번호

    @property
    def alive(self) -> bool:
        """프로세스가 돌고 있는지.

        반환:
            돌고 있으면 True.
        """
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> dict[str, Any]:
        """프로세스를 켜고 준비될 때까지 기다린다.

        반환:
            ready 이벤트 (backend, presets, stages, formats).

        예외:
            MavsProcessError: 파이썬이나 MAVS 가 없거나 시간 안에 준비되지 않았을 때.
        """
        if not self.python.is_file():
            raise MavsProcessError(f"MAVS 가상환경의 파이썬이 없습니다: {self.python}")
        self._events = queue.Queue()
        self._log.clear()
        # 새 콘솔로 떼어 놓아 서버 창의 Ctrl+C 가 직접 전달되지 않게 한다. 종료는 stop() 이 맡는다
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._proc = subprocess.Popen([str(self.python), "-m", "mavs", "worker"], cwd=self.mavs_dir,
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                          creationflags=flags)
        except OSError as e:
            raise MavsProcessError(f"MAVS 프로세스를 켜지 못했습니다: {e}") from e
        for target, stream in ((self._read_events, self._proc.stdout), (self._read_log, self._proc.stderr)):
            threading.Thread(target=target, args=(stream, self._events), name="mavs-io", daemon=True).start()
        event = self._next(time.monotonic() + READY_TIMEOUT_S)
        if event.get("event") != "ready":
            self._abort("MAVS 프로세스의 첫 응답이 올바르지 않습니다.")
        return event

    def request(self, command: str, timeout: float, on_stage: Callable[[str], None] = lambda stage: None,
                **fields: Any) -> dict[str, Any]:
        """요청 하나를 보내고 끝날 때까지 기다린다.

        인자:
            command: 'model' 또는 'warmup'.
            timeout: 전체 제한 시간 (초). 넘으면 프로세스를 끝낸다.
            on_stage: 단계 이름을 받을 함수.
            **fields: 요청에 넣을 값 (scene, out, preset ...).

        반환:
            done 이벤트의 result.

        예외:
            MavsJobError: MAVS 가 이 요청을 처리하지 못했을 때.
            MavsProcessError: 프로세스가 끝났거나 시간을 넘겼을 때.
        """
        self._serial += 1
        key = str(self._serial)
        proc = self._proc
        try:
            proc.stdin.write(json.dumps({"id": key, "cmd": command, **fields}).encode("ascii") + b"\n")
            proc.stdin.flush()
        except (AttributeError, OSError, ValueError) as e:  # 켜지 않았거나 이미 닫힌 입력
            raise MavsProcessError("MAVS 프로세스가 꺼져 있습니다.") from e
        deadline = time.monotonic() + timeout
        while True:
            event = self._next(deadline)
            if event.get("id") != key:
                continue
            if event["event"] == "progress":
                on_stage(event["stage"])
            elif event["event"] == "done":
                return event["result"]
            elif event["event"] == "failed":
                raise MavsJobError(event["error"])

    def stop(self) -> None:
        """입력을 닫아 스스로 끝나게 하고, 계산 중이라 끝나지 않으면 강제로 끝낸다."""
        proc = self._proc
        if proc is None:
            return
        try:
            proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def _next(self, deadline: float) -> dict[str, Any]:
        """다음 이벤트를 기다린다.

        인자:
            deadline: 기다릴 마지막 시각 (time.monotonic).

        반환:
            이벤트 dict. 프로세스가 끝났거나 시간을 넘기면 MavsProcessError.
        """
        try:
            event = self._events.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            self._abort("MAVS 가 제한 시간 안에 응답하지 않았습니다.")
        if event is None:
            self._abort("MAVS 프로세스가 끝났습니다.")
        return event

    def _abort(self, reason: str) -> None:
        """프로세스를 끝내고 마지막 로그를 남긴 뒤 예외를 낸다.

        인자:
            reason: 화면에 보여 줄 이유.
        """
        self._proc.kill()
        self._proc.wait()
        log.error("%s\n%s", reason, "\n".join(self._log))
        raise MavsProcessError(reason)

    @staticmethod
    def _read_events(stream, events: queue.Queue) -> None:
        """표준 출력을 이벤트로 바꿔 넣는다 (전용 스레드).

        인자:
            stream: 프로세스의 표준 출력.
            events: 이벤트를 넣을 큐. 출력이 닫히면 None 을 넣는다.
        """
        for line in stream:
            try:
                events.put(json.loads(line))
            except ValueError:
                log.warning("MAVS 의 알 수 없는 출력: %r", line[:200])
        events.put(None)

    def _read_log(self, stream, _events: queue.Queue) -> None:
        """표준 오류를 계속 비우며 마지막 줄들을 보관한다 (전용 스레드).

        인자:
            stream: 프로세스의 표준 오류.
            _events: 쓰지 않음 (두 스레드의 인자를 맞춘 것).
        """
        for line in stream:
            text = line.decode("utf-8", "replace").rstrip()
            self._log.append(text)
            log.debug("MAVS: %s", text)
