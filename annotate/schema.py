"""라벨 카테고리와 추가 정보(속성) 정의: config/labels/<이름>.yaml.

카테고리마다 쓸 수 있는 도형과 속성(선택·글자·숫자·예/아니오)을 정한다. 라벨을 저장할 때 이 정의로 검사한다.
라벨 값 자체는 카메라·캘리브레이션 설정과 따로 관리한다 (코드에 고정하지 않음).

    schema = load_schema()              # app.yaml annotation.schema (기본 'default')
    schema.validate_label(label_dict, 1920, 1080)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from core import CONFIG_DIR, load_app_config
from .shapes import SHAPE_TYPES, Shape, ShapeError, shape_from_dict

ATTR_TYPES = ("select", "text", "number", "bool")  # 속성 종류


class SchemaError(ValueError):
    """라벨 정의 파일이 잘못되었거나, 라벨이 정의와 맞지 않을 때."""


@dataclass
class AttributeSpec:
    """속성 하나 (예: 가려짐 여부, 상태 등급)."""
    name: str  # 속성 이름 (저장 키)
    type: str = "text"  # select / text / number / bool
    options: list[str] = field(default_factory=list)  # select 의 선택지
    required: bool = False  # 꼭 입력해야 하는지
    label: str | None = None  # 화면 표시 이름 (없으면 name)

    def check(self, value: Any) -> Any:
        """값을 검사하고 저장 형식으로 바꾼다.

        인자:
            value: 입력 값 (None 이면 비어 있음).

        반환:
            저장할 값 (비어 있으면 None).

        예외:
            SchemaError: 필수인데 비었거나 형식이 틀릴 때.
        """
        if value is None or value == "":
            if self.required:
                raise SchemaError(f"'{self.label or self.name}' 은(는) 꼭 입력해야 합니다.")
            return None
        if self.type == "select":
            if str(value) not in self.options:
                raise SchemaError(f"'{self.label or self.name}' 값은 {self.options} 중 하나여야 합니다.")
            return str(value)
        if self.type == "number":
            try:
                return float(value)
            except (TypeError, ValueError) as e:
                raise SchemaError(f"'{self.label or self.name}' 값은 숫자여야 합니다.") from e
        if self.type == "bool":
            if isinstance(value, bool):
                return value
            if str(value).lower() in ("true", "1", "yes", "예"):
                return True
            if str(value).lower() in ("false", "0", "no", "아니오"):
                return False
            raise SchemaError(f"'{self.label or self.name}' 값은 예/아니오여야 합니다.")
        return str(value)[:500]


@dataclass
class Category:
    """라벨 카테고리 하나 (예: 볼트, 너트, 균열)."""
    id: int  # 번호 (COCO category_id, 1 부터)
    name: str  # 이름
    shapes: list[str]  # 쓸 수 있는 도형 ('bbox', 'polygon', 'keypoints')
    color: str = "#f0a030"  # 화면 색
    attributes: list[AttributeSpec] = field(default_factory=list)  # 추가 정보
    keypoint_names: list[str] = field(default_factory=list)  # 키포인트 점 이름 (키포인트를 쓸 때)

    def to_dict(self) -> dict[str, Any]:
        """화면(JSON)용 dict.

        반환:
            dict.
        """
        return {"id": self.id, "name": self.name, "shapes": self.shapes, "color": self.color,
                "keypoint_names": self.keypoint_names,
                "attributes": [a.__dict__ for a in self.attributes]}


@dataclass
class LabelSchema:
    """라벨 정의 전체 (카테고리 목록)."""
    name: str  # 정의 이름 (파일 이름)
    categories: list[Category]  # 카테고리 목록

    def category(self, name: str) -> Category:
        """이름으로 카테고리를 찾는다.

        인자:
            name: 카테고리 이름.

        반환:
            Category.

        예외:
            SchemaError: 없는 카테고리.
        """
        for c in self.categories:
            if c.name == name:
                return c
        raise SchemaError(f"정의에 없는 카테고리입니다: {name}")

    def validate_label(self, label: dict[str, Any], width: int, height: int) -> tuple[Shape, dict[str, Any]]:
        """라벨 하나({category, shape, attributes})를 정의와 영상 크기로 검사한다.

        인자:
            label: 라벨 dict.
            width: 영상 가로 (px).
            height: 영상 세로 (px).

        반환:
            (도형 객체, 정리된 속성 dict).

        예외:
            SchemaError: 카테고리·도형·속성이 정의와 맞지 않거나 좌표가 잘못되었을 때.
        """
        cat = self.category(str(label.get("category")))
        try:
            shape = shape_from_dict(label.get("shape") or {})
            shape.validate(width, height)
        except ShapeError as e:
            raise SchemaError(f"[{cat.name}] {e}") from e
        if shape.kind not in cat.shapes:
            raise SchemaError(f"'{cat.name}' 에는 {shape.label_ko} 을(를) 쓸 수 없습니다 (가능: {cat.shapes}).")
        raw = label.get("attributes") or {}
        if not isinstance(raw, dict):
            raise SchemaError("attributes 는 {이름: 값} 형식이어야 합니다.")
        known = {a.name for a in cat.attributes}
        extra = set(raw) - known
        if extra:
            raise SchemaError(f"'{cat.name}' 에 없는 속성입니다: {sorted(extra)}")
        attrs = {}
        for spec in cat.attributes:
            v = spec.check(raw.get(spec.name))
            if v is not None:
                attrs[spec.name] = v
        return shape, attrs

    def to_dict(self) -> dict[str, Any]:
        """화면(JSON)용 dict.

        반환:
            {name, categories: [...]}.
        """
        return {"name": self.name, "categories": [c.to_dict() for c in self.categories]}


def list_schemas(config_dir: Path = CONFIG_DIR) -> list[str]:
    """config/labels/ 의 라벨 정의 이름 목록.

    인자:
        config_dir: 설정 폴더.

    반환:
        이름 목록.
    """
    return sorted(p.stem for p in (Path(config_dir) / "labels").glob("*.yaml"))


def load_schema(name: str | None = None, config_dir: Path = CONFIG_DIR) -> LabelSchema:
    """라벨 정의를 읽고 검사한다. name 이 없으면 app.yaml 의 annotation.schema (없으면 'default').

    인자:
        name: 정의 이름.
        config_dir: 설정 폴더.

    반환:
        LabelSchema.

    예외:
        SchemaError: 파일이 없거나 형식이 틀릴 때.
    """
    config_dir = Path(config_dir)
    if name is None:
        name = (load_app_config(config_dir).get("annotation") or {}).get("schema") or "default"
    path = config_dir / "labels" / f"{name}.yaml"
    if not path.is_file():
        raise SchemaError(f"라벨 정의 파일이 없습니다: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    items = data.get("categories")
    if not isinstance(items, list) or not items:
        raise SchemaError(f"{path}: categories 목록이 필요합니다.")
    cats, names = [], set()
    for i, it in enumerate(items, start=1):
        where = f"{path} categories[{i - 1}]"
        if not isinstance(it, dict) or not it.get("name"):
            raise SchemaError(f"{where}: name 이 필요합니다.")
        if it["name"] in names:
            raise SchemaError(f"{where}: 같은 이름이 두 번 있습니다 ({it['name']}).")
        names.add(it["name"])
        shapes = it.get("shapes") or ["bbox"]
        bad = [s for s in shapes if s not in SHAPE_TYPES]
        if bad:
            raise SchemaError(f"{where}: 모르는 도형 {bad} (가능: {list(SHAPE_TYPES)})")
        attrs = []
        for a in it.get("attributes") or []:
            if not isinstance(a, dict) or not a.get("name"):
                raise SchemaError(f"{where}: 속성에 name 이 필요합니다.")
            spec = AttributeSpec(name=str(a["name"]), type=a.get("type", "text"), options=[str(o) for o in a.get("options") or []],
                                 required=bool(a.get("required", False)), label=a.get("label"))
            if spec.type not in ATTR_TYPES:
                raise SchemaError(f"{where}: 속성 '{spec.name}' 종류는 {ATTR_TYPES} 중 하나입니다.")
            if spec.type == "select" and not spec.options:
                raise SchemaError(f"{where}: 속성 '{spec.name}' (select) 에 options 가 필요합니다.")
            attrs.append(spec)
        cats.append(Category(id=int(it.get("id", i)), name=str(it["name"]), shapes=list(shapes),
                             color=str(it.get("color", "#f0a030")), attributes=attrs,
                             keypoint_names=[str(n) for n in it.get("keypoint_names") or []]))
    return LabelSchema(name=name, categories=cats)
