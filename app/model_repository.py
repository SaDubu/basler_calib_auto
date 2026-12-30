"""3D 모델 폴더 조회 ('3D 모델' 탭). MAVS 가 `python -m mavs export` 로 만든 결과를 파일로만 읽는다 (조회 전용).

MAVS 코드를 불러오지 않고, 결과 폴더의 scene.json 과 거기에 적힌 파일만 내준다.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ServiceError

MANIFEST = "scene.json"  # MAVS 가 내보내기 마지막에 쓰는 목록 파일
SCHEMA_VERSION = 1       # 읽을 수 있는 scene.json 형식 번호
MAX_DEPTH = 3            # 최상위 폴더 아래로 찾아볼 단계 수 (예: outputs/실험/결과)
MEDIA_TYPES = {".glb": "model/gltf-binary", ".stl": "model/stl", ".step": "model/step"}


@dataclass(frozen=True)
class ModelFile:
    """내려보낼 모델 파일 하나."""
    path: Path          # 실제 파일 경로
    download_name: str  # 받을 때 쓸 이름 (<폴더>_<파일>)
    media_type: str     # HTTP Content-Type


class ModelRepository:
    """한 폴더 아래에서 scene.json 이 있는 결과 폴더를 찾아 목록·내용·파일을 준다."""

    def __init__(self, root: str | Path):
        """찾아볼 최상위 폴더를 정한다 (없어도 된다. 그러면 목록이 비어 있다).

        인자:
            root: MAVS 출력 폴더 (예: ../MAVS/outputs).
        """
        self.root = Path(root).resolve()  # 최상위 폴더

    def list(self) -> list[dict[str, Any]]:
        """내보낸 모델 목록을 최근에 만든 순서로 준다.

        반환:
            [{id, source, scene_type, created_at, n_objects, files}]. 읽을 수 없는 폴더는 error 에 이유를 담는다.
        """
        rows = []
        for folder in self._folders():
            row = {"id": folder.relative_to(self.root).as_posix(), "mtime": (folder / MANIFEST).stat().st_mtime}
            try:
                data = self._read(folder)
                row.update(source=data.get("source", ""), scene_type=data.get("scene_type", ""),
                           created_at=data.get("created_at"), n_objects=len(data["objects"]), files=data["files"])
            except ServiceError as e:
                row["error"] = str(e)
            rows.append(row)
        rows.sort(key=lambda r: r.pop("mtime"), reverse=True)
        return rows

    def get(self, model_id: str) -> dict[str, Any]:
        """모델 하나의 scene.json 내용을 준다.

        인자:
            model_id: list() 의 id.

        반환:
            scene.json dict 에 id 를 더한 것.

        예외:
            FileNotFoundError: 그런 모델이 없을 때.
            ServiceError: scene.json 을 읽을 수 없을 때.
        """
        return {"id": model_id, **self._read(self.folder(model_id))}

    def file(self, model_id: str, name: str) -> ModelFile:
        """scene.json 에 적힌 파일만 내준다 (다른 파일 접근을 막는다).

        인자:
            model_id: list() 의 id.
            name: 파일 이름.

        반환:
            ModelFile.

        예외:
            FileNotFoundError: 목록에 없거나 지워진 파일일 때.
        """
        folder = self.folder(model_id)
        data = self._read(folder)
        allowed = set(data["files"].values())
        for item in data["objects"]:
            allowed.update(item.get("files", {}).values())
        path = folder / name
        media_type = MEDIA_TYPES.get(path.suffix.lower())
        if name not in allowed or Path(name).name != name or media_type is None or path.is_symlink() or not path.is_file():
            raise FileNotFoundError(name)
        return ModelFile(path, f"{model_id.replace('/', '_')}_{name}", media_type)

    def _folders(self):
        """scene.json 이 있는 폴더를 찾는다 (숨김 폴더와 링크는 따라가지 않는다).

        반환:
            폴더 경로를 하나씩 내놓는 생성기.
        """
        for current, dirs, files in os.walk(self.root):
            folder = Path(current)
            if folder != self.root and MANIFEST in files:
                yield folder
            deep = len(folder.relative_to(self.root).parts) >= MAX_DEPTH
            dirs[:] = [] if deep else [d for d in dirs if not d.startswith(".")]

    def folder(self, model_id: str) -> Path:
        """id 를 폴더로 바꾼다. 최상위 폴더 밖은 거절한다.

        인자:
            model_id: list() 의 id ('/' 로 나눈 상대 경로).

        반환:
            scene.json 이 있는 폴더. 없으면 FileNotFoundError.
        """
        folder = (self.root / model_id).resolve()
        if folder == self.root or not folder.is_relative_to(self.root) or not (folder / MANIFEST).is_file():
            raise FileNotFoundError(model_id)
        return folder

    @staticmethod
    def _read(folder: Path) -> dict[str, Any]:
        """scene.json 을 읽고 형식 번호를 확인한다.

        인자:
            folder: 결과 폴더.

        반환:
            scene.json dict. 깨졌거나 모르는 형식이면 ServiceError.
        """
        try:
            data = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ServiceError(f"{MANIFEST} 을 읽을 수 없습니다.") from e
        if not isinstance(data, dict) or data.get("schema") != SCHEMA_VERSION:
            raise ServiceError(f"지원하지 않는 {MANIFEST} 형식입니다. MAVS 에서 다시 내보내세요.")
        if not isinstance(data.get("files"), dict) or not isinstance(data.get("objects"), list):
            raise ServiceError(f"{MANIFEST} 내용이 올바르지 않습니다.")
        return data
