"""annotate: 라벨링(어노테이션) 데이터 — 도형, 카테고리 정의, 작업·검수 흐름, 데이터셋 (카메라와 무관).

    from annotate import Dataset, load_schema
    ds = Dataset("data/dataset", load_schema())
"""
from .dataset import ConflictError, Dataset, DatasetError, ImageAnnotation, ItemNotFoundError
from .schema import AttributeSpec, Category, LabelSchema, SchemaError, list_schemas, load_schema
from .shapes import SHAPE_TYPES, BBox, Keypoints, Polygon, Shape, ShapeError, register_shape, shape_from_dict
from .workflow import EXTRA_ACTION_NAMES, ROLE_NAMES, ROLES, STATES, TRANSITIONS, Task, WorkflowError

__all__ = [
    "ConflictError", "Dataset", "DatasetError", "ImageAnnotation", "ItemNotFoundError",
    "AttributeSpec", "Category", "LabelSchema", "SchemaError", "list_schemas", "load_schema",
    "SHAPE_TYPES", "BBox", "Keypoints", "Polygon", "Shape", "ShapeError", "register_shape", "shape_from_dict",
    "EXTRA_ACTION_NAMES", "ROLE_NAMES", "ROLES", "STATES", "TRANSITIONS", "Task", "WorkflowError",
]
