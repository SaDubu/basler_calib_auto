"""카메라 점유 모드(모노 / 스테레오 / 멀티 뷰) 전환을 한 곳에서 관리한다.

카메라는 한 번에 한 곳에서만 열 수 있다. 어떤 모드가 카메라를 열기 전에 다른 모드가 쥐고 있으면
확인(409)을 받은 뒤 그쪽 연결을 끊는다. 새 모드(예: 라벨링용 촬영 모드)를 추가할 때는
register() 로 등록만 하면 기존 모드들과의 전환이 자동으로 된다.

    arbiter = ModeArbiter()
    arbiter.register("mono", "모노 카메라", svc.owns_camera, svc.disconnect)
    arbiter.register("multi", "멀티 뷰", multi.owns_devices, multi.disconnect)
    with arbiter.lock:
        arbiter.release_others("multi", force)   # 모노가 쥐고 있으면 409 또는 끊기
        multi.connect(...)
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Callable

from .service import ConfirmRequired


@dataclass
class DeviceOwner:
    """카메라를 쥘 수 있는 모드 하나."""
    name: str  # 모드 이름 ('mono', 'stereo', 'multi' ...)
    label: str  # 화면에 보여줄 이름 ('모노 카메라' 등)
    owns: Callable[[], bool]  # 지금 카메라를 쥐고 있는지 (자동 재연결 대기 포함)
    release: Callable[..., object]  # 연결을 끊는 함수 (force=True 로 부른다)


class ModeArbiter:
    """모드 사이의 카메라 점유 전환을 직렬화하고, 다른 모드가 쥐고 있으면 확인 후 놓게 한다."""

    def __init__(self):
        """빈 등록부와 전환 잠금을 만든다."""
        self.lock = threading.RLock()  # 연결 전환을 한 번에 하나씩 (모든 모드가 공유)
        self._owners: dict[str, DeviceOwner] = {}  # 이름 → 모드

    def register(self, name: str, label: str, owns: Callable[[], bool], release: Callable[..., object]) -> None:
        """모드를 등록한다.

        인자:
            name: 모드 이름.
            label: 화면용 이름 (확인 문구에 쓴다).
            owns: 카메라를 쥐고 있는지 알려주는 함수.
            release: 연결을 끊는 함수 (force 키워드 인자를 받아야 한다).
        """
        self._owners[name] = DeviceOwner(name, label, owns, release)

    def holders(self, except_name: str | None = None) -> list[DeviceOwner]:
        """지금 카메라를 쥐고 있는 모드 목록.

        인자:
            except_name: 빼고 볼 모드 이름 (보통 연결하려는 자기 자신).

        반환:
            DeviceOwner 목록.
        """
        return [o for n, o in self._owners.items() if n != except_name and o.owns()]

    def release_others(self, name: str, force: bool) -> None:
        """name 모드가 카메라를 열기 전에 다른 모드의 연결을 끊는다.

        인자:
            name: 연결하려는 모드 이름.
            force: True 면 묻지 않고 끊는다. False 면 다른 모드가 쥐고 있을 때 ConfirmRequired.

        예외:
            ConfirmRequired: force=False 인데 다른 모드가 카메라를 쥐고 있을 때 (웹은 409 → 확인 창).
        """
        holders = self.holders(except_name=name)
        if not holders:
            return
        me = self._owners[name].label if name in self._owners else name
        if not force:
            names = ", ".join(o.label for o in holders)
            raise ConfirmRequired(f"{names} 연결을 끊고 {me} 연결로 바꿀까요?")
        for o in holders:
            o.release(force=True)
