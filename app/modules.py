"""서버가 거느리는 기능 모듈의 수명 관리. 서버(app/server.py)가 주인이고, 모듈은 등록만 하면 함께 켜지고 꺼진다.

    modules = ServerModules()
    modules.register("mono", calib_service)      # start() / stop() 을 가진 객체
    modules.register("mavs", modeling_service)
    modules.start_all()                          # 등록 순서대로
    modules.stop_all()                           # 반대 순서로, 하나가 실패해도 나머지는 끝까지 정리
"""
from __future__ import annotations

import logging
from typing import Protocol

log = logging.getLogger(__name__)


class ServerModule(Protocol):
    """서버에 등록할 수 있는 모듈의 약속. 오래 걸리는 준비는 start() 안에서 기다리지 말고 자기 스레드에서 한다."""

    def start(self) -> object:
        """모듈을 켠다."""

    def stop(self) -> object:
        """모듈을 끄고 자원을 놓는다 (켜지지 않았어도 불릴 수 있다)."""


class ServerModules:
    """이름을 붙인 모듈 목록과 시작·종료 순서."""

    def __init__(self):
        """빈 목록을 만든다."""
        self._modules: dict[str, ServerModule] = {}  # 이름 → 모듈 (등록 순서 유지)

    @property
    def names(self) -> list[str]:
        """등록한 모듈 이름.

        반환:
            등록 순서의 이름 목록.
        """
        return list(self._modules)

    def register(self, name: str, module: ServerModule) -> None:
        """모듈을 등록한다.

        인자:
            name: 모듈 이름 (겹치면 ValueError).
            module: start() 와 stop() 을 가진 객체.
        """
        if name in self._modules:
            raise ValueError(f"이미 등록한 모듈입니다: {name}")
        self._modules[name] = module

    def start_all(self) -> None:
        """등록한 순서대로 켠다. 하나가 실패하면 예외를 그대로 낸다 (정리는 stop_all)."""
        for module in self._modules.values():
            module.start()

    def stop_all(self) -> None:
        """반대 순서로 끈다. 실패한 모듈은 기록만 남기고 나머지를 계속 끈다."""
        for name, module in reversed(self._modules.items()):
            try:
                module.stop()
            except Exception:
                log.exception("%s 모듈을 끄지 못했습니다", name)
