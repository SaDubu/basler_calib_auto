"""멀티 뷰 칸의 실행 방식 (전략 패턴).

실행 방식마다 클래스 하나가 '카메라에 어떻게 적용하는지', '사람이 📸 로 찍을 수 있는지',
'주기적으로 트리거를 보내는지', '자동 저장을 쓸 수 있는지', '화면에 어떤 입력 칸이 필요한지'를 모두 정한다.
새 방식을 추가할 때는 RunMode 를 상속한 클래스를 만들고 @register_mode 만 붙이면 된다
(core/multi.py, 서비스, 웹 화면은 고칠 필요 없음).

    mode = get_mode("interval")
    mode.apply(cam, settings, fps_caps=[10])
    nxt = mode.first_trigger(now, settings)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from .errors import CameraError

if TYPE_CHECKING:  # 순환 import 방지 (타입 표시용)
    from .multi import RunSettings

RUN_MODE_TYPES: dict[str, "RunMode"] = {}  # 방식 이름 → 방식 객체 (등록 순서 = 화면 순서)


def register_mode(cls: type["RunMode"]) -> type["RunMode"]:
    """실행 방식 클래스를 등록한다 (클래스 장식자).

    인자:
        cls: RunMode 를 상속한 클래스.

    반환:
        같은 클래스.
    """
    RUN_MODE_TYPES[cls.key] = cls()
    return cls


def get_mode(key: str) -> "RunMode":
    """이름으로 실행 방식을 찾는다.

    인자:
        key: 방식 이름 (continuous / interval / manual / hardware).

    반환:
        RunMode 객체.

    예외:
        CameraError: 모르는 방식일 때.
    """
    try:
        return RUN_MODE_TYPES[key]
    except KeyError:
        raise CameraError(f"모르는 실행 방식입니다: {key} (가능: {', '.join(RUN_MODE_TYPES)})") from None


class RunMode(ABC):
    """실행 방식 하나 (상태가 없는 객체, 방식마다 하나만 만든다)."""
    key: str = ""  # 방식 이름 (저장·API 용)
    label: str = ""  # 화면 이름
    fields: tuple[str, ...] = ()  # 이 방식에 필요한 입력 칸 (RunSettings 항목 이름)
    can_trigger: bool = False  # 사람이 📸 로 한 장 찍을 수 있는지 (소프트웨어 트리거)
    allows_autosave: bool = True  # 찍힐 때마다 자동 저장을 쓸 수 있는지

    @abstractmethod
    def apply(self, cam, settings: "RunSettings", fps_caps: list[float]) -> float | None:
        """카메라에 이 방식을 적용한다 (스트림을 멈춘 상태에서 부른다).

        인자:
            cam: 카메라 (CameraBase).
            settings: 칸의 실행 설정.
            fps_caps: 연속 모드 fps 상한 후보 (프로파일 값, 멀티 뷰 상한).

        반환:
            적용한 프레임 속도 (연속 모드) 또는 None.
        """

    def first_trigger(self, now: float, settings: "RunSettings") -> float | None:  # noqa: ARG002
        """스트림을 시작한 직후 첫 자동 트리거 시각 (자동으로 찍지 않는 방식은 None).

        인자:
            now: 지금 시각 (time.monotonic).
            settings: 칸의 실행 설정.

        반환:
            시각 또는 None.
        """
        return None

    def next_trigger(self, last_due: float, now: float, settings: "RunSettings") -> float | None:  # noqa: ARG002
        """방금 트리거를 보낸 뒤 다음 자동 트리거 시각.

        인자:
            last_due: 방금 보낸 트리거의 예정 시각.
            now: 지금 시각.
            settings: 칸의 실행 설정.

        반환:
            시각 또는 None.
        """
        return None

    def describe(self, settings: "RunSettings", applied_fps: float | None, triggers: int) -> str:  # noqa: ARG002
        """실행 중일 때 칸에 보여 줄 짧은 글.

        인자:
            settings: 칸의 실행 설정.
            applied_fps: 적용한 프레임 속도 (연속 모드).
            triggers: 이번 실행에서 찍은 장 수.

        반환:
            문자열.
        """
        return f"{self.label} · {triggers}장"

    def to_dict(self) -> dict[str, Any]:
        """화면(JSON)용 dict (웹이 입력 칸·버튼을 방식 이름 대신 이 값으로 정한다).

        반환:
            {label, fields, can_trigger, allows_autosave}.
        """
        return {"label": self.label, "fields": list(self.fields), "can_trigger": self.can_trigger,
                "allows_autosave": self.allows_autosave}


@register_mode
class ContinuousMode(RunMode):
    """연속: 트리거 없이 정한 fps 로 계속 찍는다."""
    key, label, fields = "continuous", "연속", ("fps",)
    allows_autosave = False  # 계속 찍히므로 자동 저장하면 디스크가 넘친다

    def apply(self, cam, settings: "RunSettings", fps_caps: list[float]) -> float | None:
        """트리거를 끄고 fps 를 정한다 (지정하지 않았으면 상한 후보 중 가장 작은 값).

        인자:
            cam: 카메라.
            settings: 칸의 실행 설정.
            fps_caps: fps 상한 후보.

        반환:
            적용한 fps (정할 값이 없으면 None).
        """
        cam.set_free_run()
        caps = [c for c in fps_caps if c]
        fps = settings.fps or (min(caps) if caps else None)
        if fps:
            cam.set_frame_rate(float(fps))
        return fps

    def describe(self, settings: "RunSettings", applied_fps: float | None, triggers: int) -> str:  # noqa: ARG002
        """'연속 10 fps'.

        인자:
            settings: 칸의 실행 설정.
            applied_fps: 적용한 fps.
            triggers: 쓰지 않음.

        반환:
            문자열.
        """
        return f"연속 {applied_fps:g} fps" if applied_fps else "연속"


@register_mode
class IntervalMode(RunMode):
    """주기 촬영: 정한 간격마다 PC 가 소프트웨어 트리거를 보낸다."""
    key, label, fields = "interval", "주기 촬영", ("interval_s",)
    can_trigger = True

    def apply(self, cam, settings: "RunSettings", fps_caps: list[float]) -> float | None:  # noqa: ARG002
        """소프트웨어 트리거 모드로 바꾼다.

        인자:
            cam: 카메라.
            settings: 쓰지 않음.
            fps_caps: 쓰지 않음.

        반환:
            None.
        """
        cam.set_trigger("Software")
        return None

    def first_trigger(self, now: float, settings: "RunSettings") -> float | None:  # noqa: ARG002
        """시작하자마자 첫 장.

        인자:
            now: 지금 시각.
            settings: 쓰지 않음.

        반환:
            now.
        """
        return now

    def next_trigger(self, last_due: float, now: float, settings: "RunSettings") -> float | None:
        """간격만큼 뒤. 밀린 주기는 건너뛴다 (PC 가 잠깐 멈춰도 한꺼번에 몰아 찍지 않게).

        인자:
            last_due: 방금 보낸 트리거의 예정 시각.
            now: 지금 시각.
            settings: 칸의 실행 설정.

        반환:
            다음 시각.
        """
        nxt = last_due + settings.interval_s
        return nxt if nxt > now else now + settings.interval_s

    def describe(self, settings: "RunSettings", applied_fps: float | None, triggers: int) -> str:  # noqa: ARG002
        """'주기 2초 · 5장'.

        인자:
            settings: 칸의 실행 설정.
            applied_fps: 쓰지 않음.
            triggers: 찍은 장 수.

        반환:
            문자열.
        """
        return f"주기 {settings.interval_s:g}초 · {triggers}장"


@register_mode
class ManualMode(RunMode):
    """수동: 사람이 📸 를 누를 때만 한 장."""
    key, label, fields = "manual", "수동 (한 장씩)", ()
    can_trigger = True

    def apply(self, cam, settings: "RunSettings", fps_caps: list[float]) -> float | None:  # noqa: ARG002
        """소프트웨어 트리거 모드로 바꾼다.

        인자:
            cam: 카메라.
            settings: 쓰지 않음.
            fps_caps: 쓰지 않음.

        반환:
            None.
        """
        cam.set_trigger("Software")
        return None

    def describe(self, settings: "RunSettings", applied_fps: float | None, triggers: int) -> str:  # noqa: ARG002
        """'수동 · 3장'.

        인자:
            settings: 쓰지 않음.
            applied_fps: 쓰지 않음.
            triggers: 찍은 장 수.

        반환:
            문자열.
        """
        return f"수동 · {triggers}장"


@register_mode
class HardwareMode(RunMode):
    """외부 신호: 고른 입력선에 신호가 올 때 한 장 (배선 필요)."""
    key, label, fields = "hardware", "외부 신호", ("line",)

    def apply(self, cam, settings: "RunSettings", fps_caps: list[float]) -> float | None:  # noqa: ARG002
        """입력선 트리거 모드로 바꾼다.

        인자:
            cam: 카메라.
            settings: 칸의 실행 설정 (line).
            fps_caps: 쓰지 않음.

        반환:
            None.
        """
        cam.set_trigger(settings.line)
        return None

    def describe(self, settings: "RunSettings", applied_fps: float | None, triggers: int) -> str:  # noqa: ARG002
        """'외부 신호 Line1'.

        인자:
            settings: 칸의 실행 설정.
            applied_fps: 쓰지 않음.
            triggers: 쓰지 않음 (외부 신호는 PC 가 세지 않음).

        반환:
            문자열.
        """
        return f"외부 신호 {settings.line}"


RUN_MODES: dict[str, str] = {k: m.label for k, m in RUN_MODE_TYPES.items()}  # 방식 이름 → 화면 이름 (예전 이름 호환)
