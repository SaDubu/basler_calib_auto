"""라벨링 서비스: 데이터셋(annotate.Dataset)을 웹에서 쓰기 위한 얇은 층.

오류를 웹 오류(ServiceError → 400)로 바꾸고, 사용자 역할을 넘기고, 화면용 사진(JPEG)을 만든다.
설정은 config/app.yaml 의 annotation (dataset_dir, schema).
"""
from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path
from typing import Any, Callable

import cv2

from annotate import (EXTRA_ACTION_NAMES, STATES, TRANSITIONS, ConflictError, Dataset, DatasetError, ItemNotFoundError,
                      SchemaError, WorkflowError, list_schemas, load_schema)
from annotate.workflow import ROLE_NAMES
from core import CONFIG_DIR, PROJECT_ROOT, load_app_config
from .auth import User
from .service import ConflictError as ServiceConflict
from .service import ServiceError

DEFAULT_DATASET_DIR = "dataset"  # annotation.dataset_dir 기본값 (data_dir 기준)


class AnnotationService:
    """데이터셋 하나를 웹에 연결한다."""

    def __init__(self, config_dir: Path = CONFIG_DIR, dataset_dir: str | Path | None = None,
                 schema_name: str | None = None, enforce_people: bool = False,
                 user_names: Callable[[], list[str]] | None = None):
        """설정을 읽고 데이터셋을 연다 (폴더가 없으면 만든다).

        인자:
            config_dir: 설정 폴더.
            dataset_dir: 데이터셋 폴더 (None 이면 app.yaml 의 data_dir / annotation.dataset_dir).
            schema_name: 라벨 정의 이름 (None 이면 app.yaml annotation.schema).
            enforce_people: True 면 사람 구분 규칙(작업자 지정, 자기 작업 승인 금지, 1차·2차 분리)을 쓴다.
                로그인을 켰을 때 서버가 True 로 만든다.
            user_names: 등록된 사용자 이름 목록을 돌려주는 함수 (작업자 지정 때 이름 확인용, None 이면 확인 안 함).

        예외:
            SchemaError: 라벨 정의 파일이 잘못되었을 때.
        """
        self.config_dir = Path(config_dir)  # 설정 폴더
        app_cfg = load_app_config(self.config_dir)
        cfg = app_cfg.get("annotation") or {}
        root = Path(dataset_dir) if dataset_dir else (
            PROJECT_ROOT / app_cfg.get("data_dir", "data") / (cfg.get("dataset_dir") or DEFAULT_DATASET_DIR))
        self.root = root if root.is_absolute() else PROJECT_ROOT / root  # 데이터셋 폴더
        self.schema_error: str | None = None  # 라벨 정의를 못 읽었을 때 이유 (웹에 보여줌)
        try:
            schema = load_schema(schema_name, self.config_dir)
        except SchemaError as e:   # 정의가 틀려도 서버(촬영·캘리브레이션)는 떠야 한다
            from annotate.schema import LabelSchema
            schema, self.schema_error = LabelSchema("(오류)", []), str(e)
        self.enforce_people = enforce_people  # 사람 구분 규칙 적용 여부
        self.user_names = user_names  # 등록된 사용자 이름 목록 함수
        self.dataset = Dataset(self.root, schema, enforce_people=enforce_people)  # 데이터셋
        self._jpeg_cache: dict[tuple[str, int, float], bytes] = {}  # (ID, 가로, 수정시각) → JPEG
        self._cache_lock = threading.Lock()  # 캐시 보호

    def _call(self, fn, *args, **kwargs):
        """데이터셋 함수를 부르고 오류를 ServiceError 로 바꾼다.

        인자:
            fn: 부를 함수.
            *args: 위치 인자.
            **kwargs: 키워드 인자.

        반환:
            함수 결과.

        예외:
            ServiceError: 데이터셋·정의·작업 흐름 오류.
            FileNotFoundError: 사진이 없을 때 (웹 404).
        """
        try:
            return fn(*args, **kwargs)
        except ItemNotFoundError as e:
            raise FileNotFoundError(str(e)) from e
        except ConflictError as e:
            raise ServiceConflict(str(e)) from e
        except DatasetError as e:
            raise ServiceError(str(e)) from e
        except (SchemaError, WorkflowError) as e:
            raise ServiceError(str(e)) from e

    def _check_schema(self) -> None:
        """라벨 정의가 정상인지 (저장 전에 확인).

        예외:
            ServiceError: 정의 파일이 잘못되었을 때.
        """
        if self.schema_error:
            raise ServiceError(f"라벨 정의 파일을 고쳐 주세요: {self.schema_error}")

    # ------------------------------------------------------------------ 조회
    def info(self, user: User) -> dict[str, Any]:
        """화면 처음에 필요한 것: 정의, 상태 이름, 동작 이름, 내 역할.

        인자:
            user: 로그인 사용자.

        반환:
            dict.
        """
        return {"schema": self.dataset.schema.to_dict(), "schema_error": self.schema_error,
                "schemas": list_schemas(self.config_dir), "dataset_dir": str(self.root),
                "states": STATES, "actions": {**{a: t[3] for a, t in TRANSITIONS.items()}, **EXTRA_ACTION_NAMES},
                "user": user.to_dict(), "role_name": ROLE_NAMES.get(user.role, user.role),
                "enforce_people": self.enforce_people}

    def items(self, status: str | None = None) -> dict[str, Any]:
        """사진 목록과 진행 현황.

        인자:
            status: 상태로 거르기 (None/'' = 전체).

        반환:
            {items, progress}.
        """
        if status and status not in STATES:
            raise ServiceError(f"모르는 상태입니다: {status}")
        return {"items": self.dataset.items(status or None), "progress": self.dataset.progress()}

    def item(self, item_id: str, user: User) -> dict[str, Any]:
        """사진 한 장의 라벨·상태 + 이 사용자가 할 수 있는 동작.

        인자:
            item_id: 사진 ID.
            user: 로그인 사용자.

        반환:
            {annotation, status_name, actions, can_edit, edit_block, can_assign}. annotation.revision 을
            저장·동작 요청 때 돌려보내면 그사이 다른 사람이 저장했는지 확인한다.
        """
        ann = self._call(self.dataset.load, item_id)
        task, enf = ann.task, self.enforce_people
        block = task.people_block("edit", user.name, user.role) if enf and user.role != "admin" else None
        return {"annotation": ann.to_dict(), "status_name": STATES[task.status],
                "actions": task.allowed_actions(user.role, user.name, enf),
                "can_edit": task.can_edit(user.role, user.name, enf), "edit_block": block,
                "can_assign": user.role == "admin"}

    def image_jpeg(self, item_id: str, width: int = 0) -> bytes:
        """화면용 JPEG (width 를 주면 그 가로로 줄임, 0 = 원본 크기). 같은 사진·크기는 캐시를 쓴다.

        인자:
            item_id: 사진 ID.
            width: 가로 (px).

        반환:
            JPEG 바이트.
        """
        path = self._call(self.dataset.image_path, item_id)
        key = (item_id, int(width), path.stat().st_mtime)
        with self._cache_lock:
            hit = self._jpeg_cache.get(key)
        if hit is not None:
            return hit
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ServiceError(f"사진을 읽지 못했습니다: {item_id}")
        if 0 < width < img.shape[1]:
            img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        data = buf.tobytes()
        with self._cache_lock:
            if len(self._jpeg_cache) > 64:
                self._jpeg_cache.clear()
            self._jpeg_cache[key] = data
        return data

    # ------------------------------------------------------------------ 쓰기
    def save_labels(self, item_id: str, labels: list[dict[str, Any]], user: User,
                    revision: int | None = None) -> dict[str, Any]:
        """라벨 목록을 저장한다.

        인자:
            item_id: 사진 ID.
            labels: 라벨 목록.
            user: 로그인 사용자.
            revision: 화면이 연 저장 번호 (None 이면 확인 안 함). 다르면 ConflictError (웹 409).

        반환:
            item() 결과.
        """
        self._check_schema()
        self._call(self.dataset.save_labels, item_id, labels, user.name, user.role, revision)
        return self.item(item_id, user)

    def act(self, item_id: str, action: str, user: User, comment: str = "",
            revision: int | None = None) -> dict[str, Any]:
        """작업 상태를 바꾼다 (검수 요청, 승인, 반려).

        인자:
            item_id: 사진 ID.
            action: 동작.
            user: 로그인 사용자.
            comment: 메모.
            revision: 화면이 연 저장 번호 (None 이면 확인 안 함). 다르면 ConflictError (웹 409).

        반환:
            item() 결과.
        """
        self._call(self.dataset.transition, item_id, action, user.name, user.role, comment, revision)
        return self.item(item_id, user)

    def assign(self, item_id: str, assignee: str | None, user: User, revision: int | None = None) -> dict[str, Any]:
        """작업자를 바꾸거나 비운다 (관리자만).

        인자:
            item_id: 사진 ID.
            assignee: 새 작업자 이름 (None/'' = 비우기).
            user: 로그인 사용자.
            revision: 화면이 연 저장 번호 (None 이면 확인 안 함).

        반환:
            item() 결과.

        예외:
            ServiceError: 관리자가 아니거나 등록되지 않은 이름일 때.
        """
        name = (assignee or "").strip() or None
        if name and self.user_names is not None and name not in self.user_names():
            raise ServiceError(f"등록되지 않은 사용자입니다: {name}")
        self._call(self.dataset.assign, item_id, name, user.name, user.role, revision)
        return self.item(item_id, user)

    def add_image(self, image, capture: dict[str, Any]) -> str:
        """사진을 데이터셋에 넣는다 (멀티 뷰 수집 등).

        인자:
            image: 사진 배열.
            capture: 촬영 정보.

        반환:
            사진 ID.
        """
        return self._call(self.dataset.add_image, image, capture)

    def export_coco(self, statuses: list[str] | None = None) -> tuple[str, bytes]:
        """COCO JSON 을 만들어 exports/ 에 저장하고 내려받기용 바이트를 돌려준다.

        인자:
            statuses: 넣을 상태 (None 이면 ['done']).

        반환:
            (파일 이름, JSON 바이트).
        """
        statuses = statuses or ["done"]
        bad = [s for s in statuses if s not in STATES]
        if bad:
            raise ServiceError(f"모르는 상태입니다: {bad}")
        coco = self._call(self.dataset.export_coco, tuple(statuses))
        data = json.dumps(coco, ensure_ascii=False, indent=1).encode("utf-8")
        name = f"coco_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        out = self.root / "exports"
        out.mkdir(parents=True, exist_ok=True)
        (out / name).write_bytes(data)
        return name, data
