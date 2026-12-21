"""라벨 도형: 사각형(BBox), 다각형(Polygon), 키포인트(Keypoints).

모든 도형은 Shape 를 상속하고 같은 인터페이스(검증, 외곽 사각형, 넓이, dict 변환)를 가진다.
새 도형(예: 선, 원, 마스크)을 추가할 때는 Shape 를 상속하고 @register_shape 만 붙이면
저장·불러오기·COCO 내보내기·검증이 그대로 동작한다.

좌표는 원본 영상의 픽셀 좌표(왼쪽 위 = 0,0, 실수)다. 화면 확대·축소와 상관없다.

    s = shape_from_dict({"type": "bbox", "x": 10, "y": 20, "w": 100, "h": 50})
    s.validate(1920, 1080); s.bbox(); s.to_dict()
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

SHAPE_TYPES: dict[str, type["Shape"]] = {}  # 도형 이름 → 클래스 (register_shape 로 등록)


class ShapeError(ValueError):
    """도형 값이 잘못되었을 때 (좌표가 영상 밖, 점 수 부족 등)."""


def register_shape(cls: type["Shape"]) -> type["Shape"]:
    """도형 클래스를 이름(cls.kind)으로 등록하는 데코레이터.

    인자:
        cls: Shape 자식 클래스.

    반환:
        같은 클래스.
    """
    SHAPE_TYPES[cls.kind] = cls
    return cls


def _num(v: Any, what: str) -> float:
    """숫자로 바꾼다 (실패하면 ShapeError).

    인자:
        v: 값.
        what: 오류 문구에 넣을 이름.

    반환:
        float 값.
    """
    try:
        f = float(v)
    except (TypeError, ValueError) as e:
        raise ShapeError(f"{what} 값이 숫자가 아닙니다: {v!r}") from e
    if f != f or f in (float("inf"), float("-inf")):
        raise ShapeError(f"{what} 값이 올바르지 않습니다: {v!r}")
    return f


def _check_inside(points: list[tuple[float, float]], width: int, height: int) -> None:
    """점들이 영상 안(0 ~ 크기)에 있는지 확인한다.

    인자:
        points: (x, y) 목록.
        width: 영상 가로 (px).
        height: 영상 세로 (px).

    예외:
        ShapeError: 영상 밖의 점이 있을 때.
    """
    for x, y in points:
        if not (0 <= x <= width and 0 <= y <= height):
            raise ShapeError(f"좌표 ({x:.1f}, {y:.1f}) 가 영상({width}x{height}) 밖입니다.")


class Shape(ABC):
    """모든 라벨 도형의 부모."""

    kind: ClassVar[str] = ""  # 저장 이름 ('bbox', 'polygon', 'keypoints')
    label_ko: ClassVar[str] = ""  # 화면용 이름

    @abstractmethod
    def points(self) -> list[tuple[float, float]]:
        """도형을 이루는 점 (검증·외곽 계산용).

        반환:
            (x, y) 목록.
        """

    @abstractmethod
    def area(self) -> float:
        """넓이 (px², 키포인트는 0).

        반환:
            넓이.
        """

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """저장용 dict ('type' 포함).

        반환:
            dict.
        """

    @classmethod
    @abstractmethod
    def from_dict(cls, d: dict[str, Any]) -> "Shape":
        """dict 에서 만든다 (값 형식 검사 포함).

        인자:
            d: 저장 dict.

        반환:
            도형.
        """

    def bbox(self) -> tuple[float, float, float, float]:
        """외곽 사각형 (x, y, w, h).

        반환:
            (x, y, w, h).
        """
        pts = self.points()
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)

    def validate(self, width: int, height: int) -> None:
        """영상 크기 안에 있는지 등 값 검사 (자식이 더 엄격하게 바꿀 수 있음).

        인자:
            width: 영상 가로 (px).
            height: 영상 세로 (px).

        예외:
            ShapeError: 잘못된 값.
        """
        _check_inside(self.points(), width, height)


@register_shape
class BBox(Shape):
    """사각형 (드래그로 그림)."""

    kind = "bbox"
    label_ko = "사각형"

    def __init__(self, x: float, y: float, w: float, h: float):
        """왼쪽 위 (x, y) 와 크기 (w, h).

        인자:
            x: 왼쪽 위 x (px).
            y: 왼쪽 위 y (px).
            w: 가로 (px, 0 보다 커야 함).
            h: 세로 (px, 0 보다 커야 함).

        예외:
            ShapeError: 크기가 0 이하일 때.
        """
        self.x, self.y, self.w, self.h = (_num(x, "x"), _num(y, "y"), _num(w, "w"), _num(h, "h"))  # 좌표·크기
        if self.w <= 0 or self.h <= 0:
            raise ShapeError("사각형 가로·세로는 0 보다 커야 합니다.")

    def points(self) -> list[tuple[float, float]]:
        """네 꼭짓점.

        반환:
            (x, y) 4개.
        """
        x, y, w, h = self.x, self.y, self.w, self.h
        return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]

    def area(self) -> float:
        """넓이 w*h.

        반환:
            px².
        """
        return self.w * self.h

    def to_dict(self) -> dict[str, Any]:
        """{type, x, y, w, h}.

        반환:
            dict.
        """
        return {"type": self.kind, "x": self.x, "y": self.y, "w": self.w, "h": self.h}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BBox":
        """{x, y, w, h} 에서 만든다.

        인자:
            d: dict.

        반환:
            BBox.
        """
        return cls(d.get("x"), d.get("y"), d.get("w"), d.get("h"))


@register_shape
class Polygon(Shape):
    """다각형 (클릭으로 점을 찍어 그림, 3점 이상)."""

    kind = "polygon"
    label_ko = "다각형"

    def __init__(self, points: list[list[float]] | list[tuple[float, float]]):
        """꼭짓점 목록.

        인자:
            points: [(x, y), ...] 3개 이상.

        예외:
            ShapeError: 점이 3개 미만이거나 형식이 틀릴 때.
        """
        if not isinstance(points, (list, tuple)) or len(points) < 3:
            raise ShapeError("다각형은 점이 3개 이상이어야 합니다.")
        self.pts = [(_num(p[0], "x"), _num(p[1], "y")) for p in points]  # 꼭짓점

    def points(self) -> list[tuple[float, float]]:
        """꼭짓점.

        반환:
            (x, y) 목록.
        """
        return list(self.pts)

    def area(self) -> float:
        """넓이 (신발끈 공식).

        반환:
            px².
        """
        p = self.pts
        return abs(sum(p[i][0] * p[i - 1][1] - p[i - 1][0] * p[i][1] for i in range(len(p)))) / 2

    def to_dict(self) -> dict[str, Any]:
        """{type, points: [[x, y], ...]}.

        반환:
            dict.
        """
        return {"type": self.kind, "points": [[x, y] for x, y in self.pts]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Polygon":
        """{points} 에서 만든다.

        인자:
            d: dict.

        반환:
            Polygon.
        """
        return cls(d.get("points") or [])


@register_shape
class Keypoints(Shape):
    """키포인트 묶음 (점마다 이름과 보임 여부 v: 0 = 표시 안 함, 1 = 가려짐, 2 = 보임; COCO 규칙)."""

    kind = "keypoints"
    label_ko = "키포인트"

    def __init__(self, points: list[list[float]], names: list[str] | None = None):
        """점 목록 [(x, y, v), ...] (v 생략 시 2).

        인자:
            points: 점 목록 (1개 이상).
            names: 점 이름 목록 (선택, 개수가 같아야 함).

        예외:
            ShapeError: 점이 없거나, v 가 0/1/2 가 아니거나, 이름 수가 다를 때.
        """
        if not isinstance(points, (list, tuple)) or not points:
            raise ShapeError("키포인트는 점이 1개 이상이어야 합니다.")
        self.kps: list[tuple[float, float, int]] = []  # (x, y, v)
        for p in points:
            v = int(p[2]) if len(p) > 2 else 2
            if v not in (0, 1, 2):
                raise ShapeError("키포인트 보임 값은 0, 1, 2 중 하나입니다.")
            self.kps.append((_num(p[0], "x"), _num(p[1], "y"), v))
        if names is not None and len(names) != len(self.kps):
            raise ShapeError("키포인트 이름 수와 점 수가 다릅니다.")
        self.names = list(names) if names else None  # 점 이름 (선택)

    def points(self) -> list[tuple[float, float]]:
        """표시하는 점(v > 0)의 좌표.

        반환:
            (x, y) 목록 (모두 v=0 이면 빈 목록).
        """
        return [(x, y) for x, y, v in self.kps if v > 0]

    def bbox(self) -> tuple[float, float, float, float]:
        """보이는 점들의 외곽 사각형 (점이 없으면 0).

        반환:
            (x, y, w, h).
        """
        return super().bbox() if self.points() else (0.0, 0.0, 0.0, 0.0)

    def area(self) -> float:
        """키포인트는 넓이가 없다.

        반환:
            0.
        """
        return 0.0

    def to_dict(self) -> dict[str, Any]:
        """{type, points: [[x, y, v], ...], names?}.

        반환:
            dict.
        """
        d: dict[str, Any] = {"type": self.kind, "points": [[x, y, v] for x, y, v in self.kps]}
        if self.names:
            d["names"] = self.names
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Keypoints":
        """{points, names?} 에서 만든다.

        인자:
            d: dict.

        반환:
            Keypoints.
        """
        return cls(d.get("points") or [], d.get("names"))


def shape_from_dict(d: dict[str, Any]) -> Shape:
    """저장 dict 의 type 으로 알맞은 도형 클래스를 골라 만든다.

    인자:
        d: {type, ...}.

    반환:
        도형.

    예외:
        ShapeError: 모르는 도형이거나 값이 잘못되었을 때.
    """
    if not isinstance(d, dict) or d.get("type") not in SHAPE_TYPES:
        raise ShapeError(f"모르는 도형입니다: {d.get('type') if isinstance(d, dict) else d!r} "
                         f"(가능: {', '.join(SHAPE_TYPES)})")
    return SHAPE_TYPES[d["type"]].from_dict(d)
