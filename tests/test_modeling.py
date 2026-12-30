"""MAVS 모델링 실행 검증: 가짜 MAVS 프로세스로 예열·실행·실패·비정상 종료·재시작, 장면 목록, 웹 API, 모듈 수명."""
import json
import sys
import time

import pytest
from fastapi.testclient import TestClient

from app.auth import Auth, UserStore
from app.errors import ServiceError
from app.mavs_process import MavsProcess
from app.model_repository import ModelRepository
from app.modeling_service import ORIGIN_FILE, ModelingService, SceneCatalog, SceneFolder, modeling_from_config
from app.modules import ServerModules
from app.server import WEB_DIR, create_app
from app.service import CalibService

# 실제 MAVS 와 같은 규약으로 답하는 프로세스. 장면 폴더 이름에 따라 실패하거나 스스로 죽거나 오래 걸린다
FAKE_WORKER = '''
import json, os, sys, time
from pathlib import Path
def send(**event):
    sys.stdout.write(json.dumps(event) + "\\n"); sys.stdout.flush()
Path("started.txt").open("a").write("x")
print("log line", file=sys.stderr)
send(event="ready", backend="cuda", stages={"depth": "깊이"}, formats=["glb"],
     presets=[{"name": "auto", "label": "자동", "note": ""}])
for line in sys.stdin:
    r = json.loads(line); name = Path(r["scene"]).name
    if r["cmd"] == "warmup":
        Path("warmed.txt").write_text(name); send(event="done", id=r["id"], result={}); continue
    send(event="progress", id=r["id"], stage="depth")
    out = Path(r["out"]); out.mkdir(parents=True)
    if name == "crash": os._exit(3)
    if name == "slow": time.sleep(60)
    if name == "bad":
        out.rmdir(); send(event="failed", id=r["id"], error="입력 검증 실패"); continue
    (out / "scene.json").write_text(json.dumps({"schema": 1, "files": {}, "objects": [], "source": name}))
    send(event="done", id=r["id"], result={"n_objects": 2, "total_ms": 10.0})
'''


def wait_for(check, seconds=15):
    """조건이 참이 될 때까지 기다린다.

    인자:
        check: 확인 함수.
        seconds: 최대 시간.

    반환:
        check() 의 참인 값. 시간을 넘기면 AssertionError.
    """
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if value := check():
            return value
        time.sleep(0.02)
    raise AssertionError("시간 초과")


def finished(service, job):
    """작업이 끝날 때까지 기다린다.

    인자:
        service: ModelingService.
        job: submit() 이 준 작업.

    반환:
        끝난 작업 dict.
    """
    return wait_for(lambda: next((j for j in service.status()["jobs"]
                                  if j["id"] == job["id"] and j["state"] in ("done", "failed")), None))


@pytest.fixture
def mavs(tmp_path):
    """가짜 MAVS 폴더 (장면 5개와 장면이 아닌 폴더들).

    인자:
        tmp_path: pytest 임시 폴더.

    반환:
        MAVS 폴더 경로.
    """
    root = tmp_path / "MAVS"
    (root / "mavs").mkdir(parents=True)
    (root / "mavs" / "__init__.py").write_text("")
    (root / "mavs" / "__main__.py").write_text(FAKE_WORKER, encoding="utf-8")
    for name in ("good", "bad", "crash", "slow", "묶음/안쪽 장면", "outputs/old", ".venv/x", "a/b/deep"):
        (root / name).mkdir(parents=True)
        (root / name / "capture.yaml").write_text("{}")
    return root


@pytest.fixture
def service(mavs):
    """가짜 MAVS 에 연결한 서비스. 테스트가 끝나면 멈춘다.

    인자:
        mavs: 가짜 MAVS 폴더.

    반환:
        시작한 ModelingService (yield).
    """
    svc = ModelingService(MavsProcess(mavs, sys.executable), SceneCatalog([SceneFolder("mavs", "MAVS 폴더", mavs)]),
                          mavs / "outputs", mavs / "good")
    svc.start()
    yield svc
    svc.stop()


def test_catalog_lists_only_scenes(mavs):
    """장면 폴더만 나오고, 결과·숨김·너무 깊은 폴더와 목록에 없는 경로는 쓸 수 없다.

    인자:
        mavs: 가짜 MAVS 폴더.
    """
    catalog = SceneCatalog([SceneFolder("capture", "촬영", mavs / "없음"), SceneFolder("mavs", "MAVS 폴더", mavs)])
    assert {s["id"] for s in catalog.list()} == {"mavs/good", "mavs/bad", "mavs/crash", "mavs/slow", "mavs/묶음/안쪽 장면"}
    assert catalog.path("mavs/good") == mavs / "good"
    for scene_id in ("mavs/outputs/old", "mavs/../MAVS/good", str(mavs / "good"), ""):
        with pytest.raises(FileNotFoundError):
            catalog.path(scene_id)


def test_warms_up_then_models_into_new_folder(service, mavs):
    """켜지면 바로 예열하고, 결과는 매번 새 폴더에 생겨 3D 모델 목록에 나온다.

    인자:
        service: 시작한 서비스.
        mavs: 가짜 MAVS 폴더.
    """
    wait_for(lambda: service.status()["state"] == "ready")
    assert (mavs / "warmed.txt").read_text() == "good" and service.status()["warmup_ms"] > 0
    jobs = [finished(service, service.submit("mavs/묶음/안쪽 장면")) for _ in range(2)]
    ids = {j["model_id"] for j in jobs}
    assert len(ids) == 2 and all(i.startswith("web/묶음_안쪽_장면_") for i in ids)
    assert ids <= {row["id"] for row in ModelRepository(mavs / "outputs").list()}
    assert {json.loads((mavs / "outputs" / i / ORIGIN_FILE).read_text(encoding="utf-8"))["scene"] for i in ids} == {"mavs/묶음/안쪽 장면"}
    assert (mavs / "started.txt").read_text() == "x"    # 같은 프로세스를 계속 쓴다


def test_failure_keeps_process_and_crash_restarts(service, mavs):
    """장면 하나의 실패는 프로세스를 유지하고, 프로세스가 죽으면 다음 요청 때 다시 켠다.

    인자:
        service: 시작한 서비스.
        mavs: 가짜 MAVS 폴더.
    """
    bad = finished(service, service.submit("mavs/bad"))
    assert bad["error"] == "입력 검증 실패" and service.status()["state"] == "ready"
    crash = finished(service, service.submit("mavs/crash"))
    assert "끝났습니다" in crash["error"]
    wait_for(lambda: service.status()["state"] == "error")
    assert not list((mavs / "outputs").glob("web/crash*"))
    assert finished(service, service.submit("mavs/good"))["state"] == "done"
    assert (mavs / "started.txt").read_text() == "xx"


def test_stop_ends_running_job(service, mavs):
    """계산 중에 서버를 꺼도 오래 기다리지 않고, 만들다 만 폴더와 프로세스를 남기지 않는다.

    인자:
        service: 시작한 서비스.
        mavs: 가짜 MAVS 폴더.
    """
    service.submit("mavs/slow")
    wait_for(lambda: list((mavs / "outputs").glob("web/slow*")))
    started = time.monotonic()
    service.stop()
    assert time.monotonic() - started < 10 and not service.process.alive
    assert service.status()["state"] == "off" and not list((mavs / "outputs").glob("web/slow*"))
    with pytest.raises(ServiceError):
        service.submit("mavs/good")


def test_missing_mavs_does_not_block_server(tmp_path):
    """MAVS 가 없는 PC 에서도 start() 는 바로 돌아오고 이유가 상태에 남는다. 설정이 없으면 꺼진 상태다.

    인자:
        tmp_path: pytest 임시 폴더.
    """
    svc = modeling_from_config({"enabled": True, "mavs_dir": "없음"}, tmp_path, tmp_path / "s", tmp_path / "out")
    svc.start()
    try:
        assert "파이썬이 없습니다" in wait_for(lambda: svc.status()["message"])
        assert svc.status()["state"] == "error"
    finally:
        svc.stop()
    off = modeling_from_config({}, tmp_path, tmp_path / "s", tmp_path / "out")
    off.start()
    assert off.status()["state"] == "off"


def test_api_runs_modeling_with_server_lifecycle(mavs, tmp_path):
    """서버를 켜면 예열되고, 웹 API 로 실행한 결과를 모델 API 로 읽으며, 서버를 끄면 프로세스도 끝난다.

    인자:
        mavs: 가짜 MAVS 폴더.
        tmp_path: pytest 임시 폴더.
    """
    svc = ModelingService(MavsProcess(mavs, sys.executable), SceneCatalog([SceneFolder("mavs", "MAVS 폴더", mavs)]),
                          mavs / "outputs", mavs / "good")
    app = create_app(service=CalibService(fake=True, data_root=tmp_path / "data", auto_connect=False),
                     model_repository=ModelRepository(mavs / "outputs"), modeling_service=svc)
    assert app.state.modules.names == ["mono", "stereo", "multi", "mavs"]
    with TestClient(app) as client:
        wait_for(lambda: client.get("/api/modeling").json()["state"] == "ready")
        assert {"id": "mavs/good", "name": "good", "group": "MAVS 폴더"} in client.get("/api/modeling/scenes").json()["items"]
        job = client.post("/api/modeling/jobs", json={"scene": "mavs/good"}).json()
        done = finished(svc, job)
        assert client.get("/api/models/" + done["model_id"]).json()["source"] == "good"
        assert client.post("/api/modeling/jobs", json={"scene": "mavs/../x"}).status_code == 404
        assert client.post("/api/modeling/jobs", json={"scene": "mavs/good", "preset": "zzz"}).status_code == 400
    assert not svc.process.alive


def test_api_needs_login_when_enabled(tmp_path):
    """로그인을 켜면 모델링 실행도 로그인해야 한다.

    인자:
        tmp_path: pytest 임시 폴더.
    """
    auth = Auth(UserStore(tmp_path / "users.json"), tmp_path / ".secret", enabled=True)
    app = create_app(service=CalibService(fake=True, data_root=tmp_path / "data", auto_connect=False),
                     manage_service=False, auth=auth)
    client = TestClient(app)
    assert client.get("/api/modeling").status_code == 401
    assert client.post("/api/modeling/jobs", json={"scene": "mavs/good"}).status_code == 401


def test_modules_stop_in_reverse_even_after_error():
    """등록 순서대로 켜고 반대로 끄며, 하나가 실패해도 나머지를 끈다."""
    calls = []

    class Module:
        """켜고 끈 순서를 적는 모듈."""

        def __init__(self, name, broken=False):
            """이름과 종료 실패 여부를 정한다.

            인자:
                name: 이름.
                broken: True 면 stop() 이 실패한다.
            """
            self.name, self.broken = name, broken

        def start(self):
            """시작을 적는다."""
            calls.append("+" + self.name)

        def stop(self):
            """종료를 적는다."""
            calls.append("-" + self.name)
            if self.broken:
                raise RuntimeError("종료 실패")

    modules = ServerModules()
    modules.register("a", Module("a"))
    modules.register("b", Module("b", broken=True))
    with pytest.raises(ValueError):
        modules.register("a", Module("a"))
    modules.start_all()
    modules.stop_all()
    assert calls == ["+a", "+b", "-b", "-a"]


def test_page_has_modeling_controls():
    """화면 파일이 모델링 카드와 스크립트를 연결한다."""
    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    script = (WEB_DIR / "modeling.js").read_text(encoding="utf-8")
    for name in ("mavsScene", "mavsPreset", "mavsRun", "mavsScan", "mavsState", "mavsMessage", "mavsJobs"):
        assert f'id="{name}"' in page and f"#{name}" in script
    assert "/static/modeling.js" in (WEB_DIR / "models3d.js").read_text(encoding="utf-8")
