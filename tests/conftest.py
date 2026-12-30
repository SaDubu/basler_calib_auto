import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def no_real_mavs(monkeypatch):
    """서버를 만드는 테스트가 실제 MAVS 프로세스(GPU)를 켜지 않게 app.yaml 의 modeling 을 끈 것으로 본다.

    인자:
        monkeypatch: pytest 의 바꿔치기 도구.
    """
    from app import server
    original = server.modeling_from_config
    monkeypatch.setattr(server, "modeling_from_config", lambda cfg, *args: original({**cfg, "enabled": False}, *args))
