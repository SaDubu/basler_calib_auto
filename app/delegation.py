"""속성·메서드를 안쪽 객체에 그대로 맡기는 선언 (서비스가 커지지 않게 전달용 코드를 한 줄로 줄인다)."""
from __future__ import annotations

from typing import Any


class Delegated:
    """안쪽 객체의 속성이나 메서드를 바깥 객체의 이름으로 쓰게 하는 디스크립터. 읽기와 쓰기를 모두 넘긴다.

        class Service:
            session = Delegated("sessions")               # self.sessions.session
            results = Delegated("result_view", "rows")    # self.result_view.rows (메서드도 같다)
    """

    def __init__(self, owner: str, name: str | None = None):
        """맡길 곳을 정한다.

        인자:
            owner: 안쪽 객체를 담은 속성 이름.
            name: 안쪽 객체에서의 이름. None 이면 바깥 이름과 같다.
        """
        self.owner = owner  # 안쪽 객체를 담은 속성 이름
        self.name = name  # 안쪽 객체에서의 이름

    def __set_name__(self, cls: type, name: str) -> None:
        """클래스에 붙을 때 파이썬이 부른다. 이름을 따로 주지 않았으면 바깥 이름을 쓴다.

        인자:
            cls: 바깥 클래스.
            name: 바깥 클래스에서의 이름.
        """
        self.name = self.name or name

    def __get__(self, obj: Any, cls: type | None = None) -> Any:
        """값(또는 메서드)을 안쪽 객체에서 꺼낸다.

        인자:
            obj: 바깥 객체. 클래스에서 직접 부르면 None.
            cls: 바깥 클래스.

        반환:
            안쪽 객체의 값. obj 가 None 이면 이 디스크립터.
        """
        return self if obj is None else getattr(getattr(obj, self.owner), self.name)

    def __set__(self, obj: Any, value: Any) -> None:
        """값을 안쪽 객체에 쓴다.

        인자:
            obj: 바깥 객체.
            value: 새 값.
        """
        setattr(getattr(obj, self.owner), self.name, value)
