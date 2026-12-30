"""웹에서 MAVS 모델링을 실행하는 서비스 ('3D 모델' 탭의 모델링 실행).

서버가 켜질 때 MAVS 프로세스를 함께 켜고 한 장면으로 예열해 둔다. 예열은 자기 스레드에서 하므로 다른 기능은
기다리지 않는다. 모델링 요청은 차례로 하나씩 처리하고, 결과는 3D 모델 폴더에 새 폴더로 남긴다 (덮어쓰지 않음).

    service = ModelingService(MavsProcess(...), SceneCatalog([...]), "../MAVS/outputs", warmup_scene=...)
    service.start()
    job = service.submit("mavs/MAVS_tset_data", "auto")
    service.status()["jobs"][0]["state"]     # queued → running → done / failed
    service.stop()
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import queue
import re
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from .errors import ServiceError
from .mavs_process import MavsJobError, MavsProcess, MavsProcessError

log = logging.getLogger(__name__)

CAPTURE_FILE = "capture.yaml"  # 이 파일이 있는 폴더가 장면 하나
ORIGIN_FILE = "origin.json"    # 결과 폴더에 남기는 원본 장면 기록 (원본 사진 보기가 읽는다)
SCENE_DEPTH = 2                # 장면 폴더를 찾아볼 단계 수
SKIP_DIRS = {"outputs", "backup", "docs", "dist"}  # 장면이 아닌 폴더 (숨김 폴더도 건너뛴다)
OUTPUT_DIR = "web"             # 3D 모델 폴더 아래, 웹에서 만든 결과를 모으는 폴더
WARMUP_TIMEOUT_S = 180         # 예열 제한 시간 (처음 설치한 PC 는 커널 컴파일이 더 걸린다)
JOB_TIMEOUT_S = 300            # 모델링 한 번의 제한 시간
MAX_WAITING = 5                # 기다리는 요청 수 상한
KEEP_JOBS = 20                 # 화면에 보여 줄 지난 작업 수

OFF, STARTING, WARMING, READY, BUSY, ERROR = "off", "starting", "warming", "ready", "busy", "error"


@dataclass(frozen=True)
class SceneFolder:
    """장면을 찾을 폴더 하나."""
    key: str     # 장면 ID 앞부분
    label: str   # 화면에 보여 줄 묶음 이름
    root: Path   # 찾을 폴더


class SceneCatalog:
    """모델링할 수 있는 원본 장면 목록. 목록에 있는 ID 만 폴더로 바꿔 준다."""

    def __init__(self, folders: Iterable[SceneFolder]):
        """찾을 폴더들을 정한다 (없는 폴더는 건너뛴다).

        인자:
            folders: SceneFolder 목록 (앞에 둔 것이 화면에서도 먼저 나온다).
        """
        self.folders = list(folders)  # 찾을 폴더

    def list(self) -> list[dict[str, Any]]:
        """장면 목록. 묶음 안에서는 최근에 찍은 순서.

        반환:
            [{id, name, group}].
        """
        return [{"id": scene_id, "name": scene_id.split("/", 1)[1], "group": folder.label}
                for scene_id, (folder, _) in self._find().items()]

    def path(self, scene_id: str) -> Path:
        """장면 ID 를 폴더로 바꾼다.

        인자:
            scene_id: list() 의 id.

        반환:
            장면 폴더. 목록에 없으면 FileNotFoundError.
        """
        found = self._find().get(scene_id)
        if found is None:
            raise FileNotFoundError(scene_id)
        return found[1]

    def _find(self) -> dict[str, tuple[SceneFolder, Path]]:
        """폴더들을 훑어 장면을 찾는다.

        반환:
            장면 ID → (찾은 묶음, 장면 폴더).
        """
        scenes = {}
        for folder in self.folders:
            found = list(self._walk(folder.root, SCENE_DEPTH))
            found.sort(key=lambda p: (p / CAPTURE_FILE).stat().st_mtime, reverse=True)
            for path in found:
                scenes[f"{folder.key}/{path.relative_to(folder.root).as_posix()}"] = (folder, path)
        return scenes

    @classmethod
    def _walk(cls, root: Path, depth: int):
        """capture.yaml 이 있는 하위 폴더를 찾는다 (장면 안쪽과 링크는 더 보지 않는다).

        인자:
            root: 시작 폴더.
            depth: 더 내려갈 단계 수.

        반환:
            장면 폴더를 하나씩 내놓는 생성기.
        """
        if depth == 0 or not root.is_dir():
            return
        for path in root.iterdir():
            if path.name.startswith(".") or path.name in SKIP_DIRS or path.is_symlink() or not path.is_dir():
                continue
            if (path / CAPTURE_FILE).is_file():
                yield path
            else:
                yield from cls._walk(path, depth - 1)


@dataclass
class ModelingJob:
    """모델링 요청 하나와 진행 상황."""
    id: int                       # 작업 번호
    scene: str                    # 장면 ID
    preset: str                   # 고른 설정 이름
    state: str = "queued"         # queued / running / done / failed
    stage: str | None = None      # 진행 중인 단계 이름
    model_id: str | None = None   # 끝난 뒤 3D 모델 ID
    error: str | None = None      # 실패 이유
    result: dict | None = None    # MAVS 가 준 요약 (물체 수, 단계별 시간)


class ModelingService:
    """MAVS 프로세스 하나, 작업 스레드 하나, 요청 큐."""

    def __init__(self, process: MavsProcess | None, scenes: SceneCatalog, output_root: str | Path,
                 warmup_scene: str | Path | None = None):
        """서비스를 만든다 (프로세스는 start() 에서 켠다).

        인자:
            process: MAVS 프로세스. None 이면 기능을 끈 상태로 둔다.
            scenes: 장면 목록.
            output_root: 3D 모델 폴더 (ModelRepository 와 같은 폴더).
            warmup_scene: 예열에 쓸 장면 폴더. None 이면 예열하지 않는다.
        """
        self.process = process  # MAVS 프로세스
        self.scenes = scenes  # 장면 목록
        self.output_root = Path(output_root)  # 결과 최상위 폴더
        self.warmup_scene = Path(warmup_scene) if warmup_scene else None  # 예열 장면
        self._lock = threading.Lock()  # 아래 상태 보호
        self._state = OFF  # 프로세스 상태
        self._message = ""  # 상태 설명 (오류·예열 결과)
        self._info: dict[str, Any] = {}  # ready 이벤트 (backend, presets, stages)
        self._warmup_ms: float | None = None  # 켜기부터 예열 끝까지 걸린 시간
        self._jobs: list[ModelingJob] = []  # 최근 작업 (오래된 것부터)
        self._serial = 0  # 작업 번호
        self._queue: queue.Queue[ModelingJob | None] = queue.Queue()  # 기다리는 작업 (None = 종료)
        self._stopping = threading.Event()  # 종료 신호
        self._thread: threading.Thread | None = None  # 작업 스레드

    # ------------------------------------------------------------------ 수명
    def start(self) -> None:
        """작업 스레드를 켠다. MAVS 켜기와 예열은 그 스레드에서 하므로 바로 돌아온다."""
        if self.process is None or self._thread is not None:
            return
        self._stopping.clear()
        self._queue = queue.Queue()
        self._set(STARTING)
        self._thread = threading.Thread(target=self._run, name="mavs-modeling", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """기다리던 작업을 버리고 프로세스와 스레드를 끝낸다."""
        if self._thread is None:
            return
        self._stopping.set()
        self._queue.put(None)
        # 스레드가 프로세스를 막 켜는 중이면 첫 stop() 이 놓칠 수 있어 스레드가 끝날 때까지 되풀이한다
        while self._thread.is_alive():
            self.process.stop()
            self._thread.join(0.5)
        self.process.stop()
        self._thread = None
        self._set(OFF)

    # ------------------------------------------------------------------ 웹 API
    def status(self) -> dict[str, Any]:
        """프로세스 상태와 최근 작업.

        반환:
            {state, message, backend, warmup_ms, presets, stages, jobs(최근 것부터)}.
        """
        with self._lock:
            return {"state": self._state, "message": self._message, "backend": self._info.get("backend"),
                    "warmup_ms": self._warmup_ms, "presets": self._info.get("presets", []),
                    "stages": self._info.get("stages", {}), "jobs": [asdict(j) for j in reversed(self._jobs)]}

    def submit(self, scene_id: str, preset: str = "auto") -> dict[str, Any]:
        """모델링을 요청한다. 예열 중이면 끝난 뒤 시작한다.

        인자:
            scene_id: 장면 ID.
            preset: 설정 이름 (status() 의 presets).

        반환:
            작업 dict.

        예외:
            ServiceError: 기능이 꺼져 있거나 설정 이름이 틀렸거나 기다리는 작업이 너무 많을 때.
            FileNotFoundError: 없는 장면일 때.
        """
        if self._thread is None or self._stopping.is_set():
            raise ServiceError("MAVS 모델링이 꺼져 있습니다. config/app.yaml 의 modeling 을 확인하세요.")
        self.scenes.path(scene_id)
        with self._lock:
            names = [p["name"] for p in self._info.get("presets", [])]
            if names and preset not in names:
                raise ServiceError(f"알 수 없는 모델링 설정입니다: {preset}")
            if sum(j.state == "queued" for j in self._jobs) >= MAX_WAITING:
                raise ServiceError(f"기다리는 작업이 {MAX_WAITING}개입니다. 끝난 뒤 다시 실행하세요.")
            self._serial += 1
            job = ModelingJob(self._serial, scene_id, preset)
            self._jobs = [*self._jobs, job][-KEEP_JOBS:]
            data = asdict(job)
        self._queue.put(job)
        return data

    # ------------------------------------------------------------------ 작업 스레드
    def _run(self) -> None:
        """프로세스를 켜고 예열한 뒤 요청을 차례로 처리한다. 프로세스가 끝났으면 다음 요청 때 다시 켠다."""
        self._boot()
        while (job := self._queue.get()) is not None and not self._stopping.is_set():
            if not self.process.alive:
                self._boot()
            if self.process.alive:
                self._execute(job)
            else:
                self._update(job, state="failed", error=self._message)

    def _boot(self) -> None:
        """프로세스를 켜고 예열한다. 실패하면 이유를 상태에 남긴다 (서버의 다른 기능은 계속 동작)."""
        started = time.monotonic()
        self._set(STARTING)
        try:
            info = self.process.start()
            with self._lock:
                self._info = info
            message = self._warm_up()
        except MavsProcessError as e:
            if not self._stopping.is_set():
                log.error("MAVS 를 켜지 못했습니다: %s", e)
            self._set(ERROR, str(e))
            return
        with self._lock:
            self._warmup_ms = None if message else round((time.monotonic() - started) * 1000)
        self._set(READY, message)
        log.info("MAVS 준비 완료 (%s, %.1f초) %s", info.get("backend"), time.monotonic() - started, message)

    def _warm_up(self) -> str:
        """예열 장면으로 한 번 실행한다. 예열이 실패해도 모델링은 할 수 있다.

        반환:
            예열하지 못한 이유 (예열했으면 빈 글자).
        """
        if self.warmup_scene is None:
            return "예열 장면이 없어 첫 실행이 느릴 수 있습니다."
        self._set(WARMING)
        try:
            self.process.request("warmup", WARMUP_TIMEOUT_S, scene=str(self.warmup_scene))
        except MavsJobError as e:
            log.warning("MAVS 예열 실패: %s", e)
            return f"예열하지 못해 첫 실행이 느릴 수 있습니다: {e}"
        return ""

    def _execute(self, job: ModelingJob) -> None:
        """작업 하나를 실행하고 결과를 기록한다.

        인자:
            job: 실행할 작업.
        """
        self._set(BUSY)
        self._update(job, state="running")
        model_id = self._new_model_id(job.scene)
        out = self.output_root / model_id
        try:
            result = self.process.request("model", JOB_TIMEOUT_S, lambda stage: self._update(job, stage=stage),
                                          scene=str(self.scenes.path(job.scene)), out=str(out), preset=job.preset)
        except (MavsJobError, FileNotFoundError) as e:
            self._update(job, state="failed", stage=None, error=str(e))
            self._set(READY)
        except MavsProcessError as e:
            shutil.rmtree(out, ignore_errors=True)  # 이 작업이 만들다 만 새 폴더. 살아 있는 MAVS 는 스스로 지운다
            self._update(job, state="failed", stage=None, error=str(e))
            self._set(ERROR, f"{e} 다음 실행 때 다시 켭니다.")
        else:
            self._record_origin(out, job.scene)
            self._update(job, state="done", stage=None, model_id=model_id, result=result)
            self._set(READY)

    @staticmethod
    def _record_origin(out: Path, scene_id: str) -> None:
        """어느 장면으로 만든 결과인지 결과 폴더에 적는다. 적지 못해도 모델은 쓸 수 있으므로 경고만 남긴다.

        인자:
            out: 결과 폴더.
            scene_id: 장면 ID.
        """
        try:
            (out / ORIGIN_FILE).write_text(json.dumps({"scene": scene_id}, ensure_ascii=False), encoding="utf-8")
        except OSError as e:
            log.warning("원본 장면을 기록하지 못했습니다 (%s): %s", out, e)

    def _new_model_id(self, scene_id: str) -> str:
        """겹치지 않는 결과 폴더 이름을 정한다.

        인자:
            scene_id: 장면 ID.

        반환:
            'web/<장면>_<날짜_시간>' (이미 있으면 _2, _3 ...).
        """
        name = re.sub(r"[^\w\-]+", "_", scene_id.split("/", 1)[1]).strip("_") or "scene"
        base = f"{OUTPUT_DIR}/{name}_{_dt.datetime.now():%Y%m%d_%H%M%S}"
        model_id, number = base, 1
        while (self.output_root / model_id).exists():
            number += 1
            model_id = f"{base}_{number}"
        return model_id

    def _set(self, state: str, message: str = "") -> None:
        """프로세스 상태를 바꾼다.

        인자:
            state: 상태 이름.
            message: 설명.
        """
        with self._lock:
            self._state, self._message = state, message

    def _update(self, job: ModelingJob, **changes: Any) -> None:
        """작업 기록을 바꾼다.

        인자:
            job: 작업.
            **changes: 바꿀 항목.
        """
        with self._lock:
            for name, value in changes.items():
                setattr(job, name, value)


def modeling_from_config(cfg: dict[str, Any], base: Path, captures_root: Path, output_root: Path) -> ModelingService:
    """app.yaml 의 modeling 설정으로 서비스를 만든다.

    인자:
        cfg: modeling 설정 (enabled, mavs_dir, python, warmup_scene). 비었거나 enabled 가 아니면 꺼진 서비스.
        base: 상대 경로의 기준 (프로젝트 폴더).
        captures_root: 스테레오 탭이 저장한 원본 쌍의 장면 폴더.
        output_root: 3D 모델 폴더.

    반환:
        ModelingService (아직 시작하지 않음).
    """
    mavs_dir = (base / cfg.get("mavs_dir", "../MAVS")).resolve()
    scenes = SceneCatalog([SceneFolder("capture", "촬영한 원본", captures_root), SceneFolder("mavs", "MAVS 폴더", mavs_dir)])
    if not cfg.get("enabled"):
        return ModelingService(None, scenes, output_root)
    process = MavsProcess(mavs_dir, cfg.get("python", ".venv/Scripts/python.exe"))
    warmup = cfg.get("warmup_scene")
    return ModelingService(process, scenes, output_root, mavs_dir / warmup if warmup else None)
