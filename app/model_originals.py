"""3D 모델을 만든 좌우 원본 사진 조회 ('3D 모델' 탭의 원본 사진). 조회 전용이다.

웹에서 만든 결과는 origin.json 에 적힌 장면을 쓰고, 그 기록이 없는 결과(명령줄에서 만든 것 등)는 scene.json 의
source 와 이름이 같은 장면이 하나뿐일 때만 쓴다. 사진은 장면 목록(SceneCatalog)에 있는 폴더에서만 읽는다.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .model_repository import ModelRepository
from .modeling_service import CAPTURE_FILE, ORIGIN_FILE, SceneCatalog

SIDES = ("left", "right")
PATTERN = "on"                                      # MAVS 가 모델링에 쓰는 쌍 (패턴 켬)
SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class ModelOriginals:
    """모델 ID 로 원본 장면과 좌우 사진 파일을 찾는다."""

    def __init__(self, models: ModelRepository, scenes: SceneCatalog):
        """찾을 곳을 정한다.

        인자:
            models: 3D 모델 폴더.
            scenes: 원본 장면 목록.
        """
        self.models = models  # 3D 모델 폴더
        self.scenes = scenes  # 원본 장면 목록

    def info(self, model_id: str) -> dict[str, Any]:
        """모델을 만든 장면과 사진 이름.

        인자:
            model_id: 모델 ID.

        반환:
            {scene: 장면 ID 또는 None, recorded: 결과에 적힌 장면이면 True (이름으로 찾았으면 False),
             images: [{side, name}], reason: 사진을 보여 줄 수 없는 이유 (있으면 빈 글자)}.

        예외:
            FileNotFoundError: 그런 모델이 없을 때.
        """
        scene, recorded = self._scene(model_id)
        result = {"scene": scene, "recorded": recorded, "images": [], "reason": ""}
        if scene is None:
            result["reason"] = "이 결과를 만든 원본 장면을 찾을 수 없습니다."
            return result
        try:
            files = self._files(scene)
        except FileNotFoundError as e:
            result["reason"] = f"원본 사진이 지워졌거나 옮겨졌습니다: {e}"
        else:
            result["images"] = [{"side": side, "name": path.name} for side, path in files.items()]
        return result

    def path(self, model_id: str, side: str) -> Path:
        """원본 사진 한 장의 경로.

        인자:
            model_id: 모델 ID.
            side: left / right.

        반환:
            사진 경로. 모델·장면·사진이 없으면 FileNotFoundError.
        """
        scene, _ = self._scene(model_id)
        if scene is None or side not in SIDES:
            raise FileNotFoundError(f"{model_id} {side}")
        return self._files(scene)[side]

    def _scene(self, model_id: str) -> tuple[str | None, bool]:
        """모델을 만든 장면 ID 를 찾는다.

        인자:
            model_id: 모델 ID.

        반환:
            (장면 ID 또는 None, 결과에 적힌 기록이면 True).
        """
        source = self.models.get(model_id).get("source")
        try:
            return str(json.loads((self.models.folder(model_id) / ORIGIN_FILE).read_text(encoding="utf-8"))["scene"]), True
        except (OSError, ValueError, KeyError, TypeError):
            pass  # 기록이 없거나 깨진 결과는 이름으로 찾는다
        same = [s["id"] for s in self.scenes.list() if s["id"].rsplit("/", 1)[-1] == source]
        return (same[0] if len(same) == 1 else None), False

    def _files(self, scene_id: str) -> dict[str, Path]:
        """장면에서 모델링에 쓰는 좌우 사진을 찾는다. 파일 이름 규칙은 MAVS 와 같다.

        인자:
            scene_id: 장면 ID.

        반환:
            {"left": 경로, "right": 경로}. 하나라도 없거나 장면 폴더 밖이면 FileNotFoundError.
        """
        folder = self.scenes.path(scene_id).resolve()
        try:
            capture = yaml.safe_load((folder / CAPTURE_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError, yaml.YAMLError) as e:
            raise FileNotFoundError(CAPTURE_FILE) from e
        names = capture.get("files") if isinstance(capture, dict) else None
        names = names if isinstance(names, dict) else {}
        found = {}
        for side in SIDES:
            key = f"{side}_{PATTERN}"
            name = str(names.get(key) or f"{key}.png")
            path = (folder / name).resolve()
            if not path.is_relative_to(folder) or path.suffix.lower() not in SUFFIXES or not path.is_file():
                raise FileNotFoundError(name)
            found[side] = path
        return found
