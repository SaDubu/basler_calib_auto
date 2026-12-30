"""실제 카메라(a2A2048)로 확인한 규칙을 카메라 없이 지키는지 검증: 센서 오프셋 0, 액션 커맨드 호출."""
import types

from core import load_profile
from core.camera import Camera
from core.sync import issue_action_command


def test_profile_starts_image_at_sensor_origin(monkeypatch):
    """프로파일을 적용하면 영상 크기를 프로파일 값으로, 오프셋을 0 으로 맞춘다 (ace 2 기본값은 8, 8).

    인자:
        monkeypatch: pytest 의 임시 교체 도구.
    """
    nodes = {"OffsetX": 8, "OffsetY": 8}
    cam = Camera(load_profile("a2a2048-37gmbas"))
    monkeypatch.setattr(cam, "_set_first", lambda names, value: nodes.update({names[0]: value}))
    monkeypatch.setattr(cam, "set_gain", lambda db: None)
    cam.apply_profile()
    assert [nodes[n] for n in ("OffsetX", "OffsetY", "Width", "Height")] == [0, 0, 2048, 1536]


def test_action_command_uses_existing_pylon_method(monkeypatch):
    """액션 커맨드는 pypylon 에 있는 NoWait 함수로 보낸다.

    인자:
        monkeypatch: pytest 의 임시 교체 도구.
    """
    sent = []
    layer = types.SimpleNamespace(IssueActionCommandNoWait=lambda *args: sent.append(args))
    factory = types.SimpleNamespace(CreateTl=lambda name: layer)
    pylon = types.SimpleNamespace(TlFactory=types.SimpleNamespace(GetInstance=lambda: factory))
    monkeypatch.setattr("core.camera._pylon", lambda: (pylon, None))
    issue_action_command(1, 2, 3, "192.168.10.255")
    assert sent == [(1, 2, 3, "192.168.10.255")]
