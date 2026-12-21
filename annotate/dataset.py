"""라벨링 데이터셋: 사진 + 같은 이름의 JSON(라벨·작업 상태·촬영 정보) 묶음.

폴더 구조 (저작도구 뷰어처럼 '사진과 같은 폴더에 같은 이름의 json'):
    <루트>/images/<묶음>/<이름>.png
    <루트>/images/<묶음>/<이름>.json      ← ImageAnnotation

사진 ID 는 '<묶음>/<이름>' (예: '20261220/143012_123_FAKE-0001'). 다른 곳에서 가져온 사진을 같은 구조로
넣어도 된다 (JSON 이 없으면 처음 열 때 만든다).

    ds = Dataset(Path("data/dataset"), load_schema())
    item = ds.add_image(img, {"camera_serial": "22660663"})
    ds.save_labels(item, [{"category": "볼트", "shape": {...}}], user="kim", role="worker")
    ds.transition(item, "submit", "kim", "worker")
    coco = ds.export_coco()
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .schema import LabelSchema, SchemaError
from .shapes import shape_from_dict
from .workflow import STATES, Task

IMAGE_ID_FILE = "image_ids.json"  # 사진 ID → COCO image id (한 번 정하면 바뀌지 않음)
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")  # 데이터셋으로 인정하는 사진 확장자
_PART = re.compile(r"^[\w\-.]+$")  # 묶음·이름에 허용하는 글자 (경로 조작 방지)


class DatasetError(ValueError):
    """없는 사진, 잘못된 ID, 저장 실패 등."""


class ItemNotFoundError(DatasetError):
    """사진이 없을 때 (웹에서는 404)."""


class ConflictError(DatasetError):
    """연 뒤에 다른 사람이 먼저 저장해서 내용이 바뀌었을 때 (웹에서는 409). 다시 불러와서 고친다."""


@dataclass
class ImageAnnotation:
    """사진 한 장의 라벨·작업 상태·촬영 정보 (JSON 파일 하나)."""
    item_id: str  # '<묶음>/<이름>'
    image: str  # 사진 파일 이름
    width: int  # 사진 가로 (px)
    height: int  # 사진 세로 (px)
    capture: dict[str, Any] = field(default_factory=dict)  # 촬영 정보 (카메라 시리얼, 프로파일, 노출, 캘리브레이션 버전 등)
    labels: list[dict[str, Any]] = field(default_factory=list)  # [{id, category, shape, attributes, by, at}]
    task: Task = field(default_factory=Task)  # 작업 상태
    revision: int = 0  # 저장할 때마다 1씩 늘어나는 번호 (동시 저장 충돌 확인용)
    saved_by: str | None = None  # 마지막으로 저장한 사람

    def to_dict(self) -> dict[str, Any]:
        """JSON 저장용 dict.

        반환:
            dict.
        """
        return {"version": 1, "item_id": self.item_id, "image": self.image, "width": self.width,
                "height": self.height, "capture": self.capture, "labels": self.labels, "task": self.task.to_dict(),
                "revision": self.revision, "saved_by": self.saved_by}

    @classmethod
    def from_dict(cls, item_id: str, d: dict[str, Any]) -> "ImageAnnotation":
        """JSON dict 에서 만든다.

        인자:
            item_id: 사진 ID.
            d: JSON 내용.

        반환:
            ImageAnnotation.
        """
        return cls(item_id=item_id, image=str(d.get("image")), width=int(d.get("width") or 0),
                   height=int(d.get("height") or 0), capture=dict(d.get("capture") or {}),
                   labels=list(d.get("labels") or []), task=Task.from_dict(d.get("task")),
                   revision=int(d.get("revision") or 0), saved_by=d.get("saved_by"))

    def summary(self) -> dict[str, Any]:
        """목록 한 줄용 요약.

        반환:
            {id, image, status, status_name, assignee, n_labels, camera, captured_at}.
        """
        return {"id": self.item_id, "image": self.image, "status": self.task.status,
                "status_name": STATES[self.task.status], "assignee": self.task.assignee,
                "n_labels": len(self.labels), "camera": self.capture.get("camera_serial"),
                "captured_at": self.capture.get("captured_at"), "group_id": self.capture.get("group_id")}


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    """JSON 을 임시 파일에 쓴 뒤 바꿔치기한다 (쓰는 도중 꺼져도 파일이 반쯤 깨지지 않게).

    인자:
        path: 저장 경로.
        data: 내용.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class Dataset:
    """데이터셋 폴더 하나. 저장은 잠금으로 한 번에 하나씩 한다 (여러 사람이 동시에 저장해도 파일이 깨지지 않음).
    저장·상태 변경 때 revision 을 주면, 연 뒤에 다른 사람이 먼저 저장했는지 확인해서 덮어쓰지 않는다 (ConflictError).
    """

    def __init__(self, root: str | Path, schema: LabelSchema, enforce_people: bool = False):
        """루트 폴더와 라벨 정의를 정한다 (폴더가 없으면 만든다).

        인자:
            root: 데이터셋 루트 폴더.
            schema: 라벨 정의.
            enforce_people: True 면 사람 구분 규칙(작업자 지정, 자기 작업 승인 금지, 1차·2차 분리)을 적용한다.
                로그인을 켰을 때만 True 로 쓴다 (workflow 모듈 설명 참고).
        """
        self.root = Path(root)  # 데이터셋 루트
        self.images_dir = self.root / "images"  # 사진 폴더
        self.schema = schema  # 라벨 정의
        self.enforce_people = enforce_people  # 사람 구분 규칙 적용 여부
        self._lock = threading.RLock()  # 파일 쓰기 보호
        self.images_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 경로
    def _split(self, item_id: str) -> tuple[str, str]:
        """ID 를 (묶음, 이름) 으로 나누고 글자를 검사한다.

        인자:
            item_id: '<묶음>/<이름>'.

        반환:
            (묶음, 이름).

        예외:
            DatasetError: 형식이 틀릴 때.
        """
        parts = str(item_id).split("/")
        if len(parts) != 2 or not all(_PART.match(p) and p not in (".", "..") for p in parts):
            raise DatasetError(f"잘못된 사진 ID 입니다: {item_id}")
        return parts[0], parts[1]

    def image_path(self, item_id: str) -> Path:
        """사진 파일 경로.

        인자:
            item_id: 사진 ID.

        반환:
            경로.

        예외:
            DatasetError: ID 가 틀리거나 사진이 없을 때.
        """
        group, name = self._split(item_id)
        folder = self.images_dir / group
        for ext in IMAGE_EXTS:
            p = folder / f"{name}{ext}"
            if p.is_file() and not p.is_symlink():
                return p
        raise ItemNotFoundError(f"사진이 없습니다: {item_id}")

    def _json_path(self, item_id: str) -> Path:
        """JSON 파일 경로 (사진과 같은 폴더, 같은 이름).

        인자:
            item_id: 사진 ID.

        반환:
            경로.
        """
        group, name = self._split(item_id)
        return self.images_dir / group / f"{name}.json"

    def item_ids(self) -> list[str]:
        """모든 사진 ID (묶음·이름 순).

        반환:
            ID 목록.
        """
        out = []
        for folder in sorted(p for p in self.images_dir.iterdir() if p.is_dir() and _PART.match(p.name)):
            names = {p.stem for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS and _PART.match(p.stem)}
            out += [f"{folder.name}/{n}" for n in sorted(names)]
        return out

    # ------------------------------------------------------------------ 읽기·쓰기
    def load(self, item_id: str) -> ImageAnnotation:
        """사진의 라벨 정보를 읽는다. JSON 이 없으면 사진 크기를 읽어 새로 만든다 (저장은 하지 않음).

        인자:
            item_id: 사진 ID.

        반환:
            ImageAnnotation.

        예외:
            DatasetError: 사진이 없거나 JSON 이 깨졌을 때.
        """
        img_path = self.image_path(item_id)
        jp = self._json_path(item_id)
        if jp.is_file():
            try:
                return ImageAnnotation.from_dict(item_id, json.loads(jp.read_text(encoding="utf-8")))
            except (ValueError, TypeError) as e:
                raise DatasetError(f"라벨 파일을 읽지 못했습니다 ({jp.name}): {e}") from e
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise DatasetError(f"사진을 읽지 못했습니다: {item_id}")
        return ImageAnnotation(item_id=item_id, image=img_path.name, width=img.shape[1], height=img.shape[0])

    def _save(self, ann: ImageAnnotation, user: str | None = None) -> None:
        """라벨 정보를 JSON 으로 저장한다 (저장 번호 revision 을 1 늘린다).

        인자:
            ann: 저장할 내용.
            user: 저장하는 사람 (None 이면 그대로 둠).
        """
        ann.revision += 1
        if user:
            ann.saved_by = user
        _write_json_atomic(self._json_path(ann.item_id), ann.to_dict())

    @staticmethod
    def _check_revision(ann: ImageAnnotation, revision: int | None) -> None:
        """화면이 연 저장 번호와 지금 파일의 저장 번호가 같은지 확인한다 (None 이면 확인하지 않음).

        인자:
            ann: 지금 파일 내용.
            revision: 화면이 연 저장 번호.

        예외:
            ConflictError: 그사이 다른 사람이 저장했을 때.
        """
        if revision is not None and int(revision) != ann.revision:
            who = ann.saved_by or "다른 사람"
            raise ConflictError(f"연 뒤에 {who} 님이 먼저 저장했습니다. 다시 불러온 뒤 고쳐 주세요 "
                                f"(연 번호 {revision}, 지금 {ann.revision}).")

    def add_image(self, image: np.ndarray, capture: dict[str, Any] | None = None, group: str | None = None,
                  name: str | None = None) -> str:
        """사진을 데이터셋에 추가한다 (PNG 무손실 + 촬영 정보 JSON).

        인자:
            image: 사진 (흑백 또는 BGR).
            capture: 촬영 정보 (카메라 시리얼, 프로파일, 노출 등).
            group: 묶음 이름 (None 이면 오늘 날짜 YYYYMMDD).
            name: 파일 이름 (None 이면 시각_카메라시리얼).

        반환:
            새 사진 ID.

        예외:
            DatasetError: 이름이 틀리거나 이미 있거나 저장 실패.
        """
        now = dt.datetime.now()
        capture = dict(capture or {})
        capture.setdefault("captured_at", now.isoformat(timespec="milliseconds"))
        group = group or now.strftime("%Y%m%d")
        serial = re.sub(r"[^\w\-]", "_", str(capture.get("camera_serial") or "cam"))
        name = name or f"{now.strftime('%H%M%S_%f')[:-3]}_{serial}"
        item_id = f"{group}/{name}"
        self._split(item_id)
        with self._lock:
            folder = self.images_dir / group
            folder.mkdir(parents=True, exist_ok=True)
            p = folder / f"{name}.png"
            if p.exists():
                raise DatasetError(f"같은 이름의 사진이 이미 있습니다: {item_id}")
            if not cv2.imwrite(str(p), image):
                raise DatasetError(f"사진을 저장하지 못했습니다: {p}")
            ann = ImageAnnotation(item_id=item_id, image=p.name, width=image.shape[1], height=image.shape[0],
                                  capture=capture)
            self._save(ann)
        return item_id

    def save_labels(self, item_id: str, labels: list[dict[str, Any]], user: str, role: str,
                    revision: int | None = None) -> ImageAnnotation:
        """라벨 목록을 통째로 저장한다 (정의로 검사, 작업 상태 갱신).

        인자:
            item_id: 사진 ID.
            labels: [{id?, category, shape, attributes}] 목록.
            user: 저장하는 사람.
            role: 역할.
            revision: 화면이 연 저장 번호 (None 이면 확인하지 않음). 다르면 ConflictError.

        반환:
            저장된 ImageAnnotation.

        예외:
            DatasetError / SchemaError / WorkflowError: 라벨이 틀리거나 지금 고칠 수 없을 때.
            ConflictError: 연 뒤에 다른 사람이 먼저 저장했을 때.
        """
        if not isinstance(labels, list):
            raise DatasetError("labels 는 목록이어야 합니다.")
        with self._lock:
            ann = self.load(item_id)
            self._check_revision(ann, revision)
            now = dt.datetime.now().isoformat(timespec="seconds")
            old = {lb.get("id"): lb for lb in ann.labels}
            clean = []
            for i, lb in enumerate(labels):
                if not isinstance(lb, dict):
                    raise DatasetError(f"{i + 1}번째 라벨 형식이 틀립니다.")
                try:
                    shape, attrs = self.schema.validate_label(lb, ann.width, ann.height)
                except SchemaError as e:
                    raise SchemaError(f"{i + 1}번째 라벨: {e}") from e
                lid = str(lb.get("id") or uuid.uuid4().hex[:8])
                prev = old.get(lid)
                same = prev is not None and prev.get("category") == lb.get("category") \
                    and prev.get("shape") == shape.to_dict() and prev.get("attributes", {}) == attrs
                clean.append({"id": lid, "category": lb["category"], "shape": shape.to_dict(), "attributes": attrs,
                              "by": prev.get("by") if same else user, "at": prev.get("at") if same else now})
            ann.task.note_edit(user, role, self.enforce_people)
            ann.labels = clean
            self._save(ann, user)
            return ann

    def transition(self, item_id: str, action: str, user: str, role: str, comment: str = "",
                   revision: int | None = None) -> ImageAnnotation:
        """작업 상태를 바꾼다 (검수 요청, 승인, 반려 등).

        인자:
            item_id: 사진 ID.
            action: 동작 이름 (workflow.TRANSITIONS).
            user: 사용자.
            role: 역할.
            comment: 메모 (반려 이유 등).
            revision: 화면이 연 저장 번호 (None 이면 확인하지 않음). 다르면 ConflictError.

        반환:
            바뀐 ImageAnnotation.

        예외:
            WorkflowError: 허용되지 않은 변경.
            ConflictError: 연 뒤에 다른 사람이 먼저 저장했을 때 (본 내용과 다른 것을 승인하지 않게).
        """
        with self._lock:
            ann = self.load(item_id)
            self._check_revision(ann, revision)
            ann.task.apply(action, user, role, comment, self.enforce_people)
            self._save(ann, user)
            return ann

    def assign(self, item_id: str, assignee: str | None, user: str, role: str,
               revision: int | None = None) -> ImageAnnotation:
        """작업자를 바꾸거나 비운다 (관리자만).

        인자:
            item_id: 사진 ID.
            assignee: 새 작업자 이름 (None/'' = 비우기).
            user: 바꾸는 사람.
            role: 역할.
            revision: 화면이 연 저장 번호 (None 이면 확인하지 않음).

        반환:
            바뀐 ImageAnnotation.

        예외:
            WorkflowError: 관리자가 아닐 때.
            ConflictError: 연 뒤에 다른 사람이 먼저 저장했을 때.
        """
        with self._lock:
            ann = self.load(item_id)
            self._check_revision(ann, revision)
            ann.task.assign(assignee, user, role)
            self._save(ann, user)
            return ann

    # ------------------------------------------------------------------ 목록·진행 현황
    def items(self, status: str | None = None) -> list[dict[str, Any]]:
        """사진 목록 요약 (상태로 거를 수 있음). 읽지 못한 사진은 error 를 넣어 보여준다.

        인자:
            status: 상태 이름 (None 이면 전체).

        반환:
            요약 dict 목록.
        """
        out = []
        for iid in self.item_ids():
            try:
                s = self.load(iid).summary()
            except DatasetError as e:
                s = {"id": iid, "status": "new", "status_name": STATES["new"], "error": str(e), "n_labels": 0}
            if status is None or s["status"] == status:
                out.append(s)
        return out

    def progress(self) -> dict[str, Any]:
        """상태별 사진 수와 라벨 수 (진행 현황).

        반환:
            {total, labels, by_status: {상태: 수}, by_user: {작업자: 수}}.
        """
        by_status = {k: 0 for k in STATES}
        by_user: dict[str, int] = {}
        labels = 0
        rows = self.items()
        for r in rows:
            by_status[r["status"]] = by_status.get(r["status"], 0) + 1
            labels += r.get("n_labels", 0)
            if r.get("assignee"):
                by_user[r["assignee"]] = by_user.get(r["assignee"], 0) + 1
        return {"total": len(rows), "labels": labels, "by_status": by_status, "by_user": by_user,
                "status_names": STATES}

    # ------------------------------------------------------------------ 내보내기
    def coco_image_ids(self, item_ids: list[str]) -> dict[str, int]:
        """사진마다 COCO image id 를 정해 준다. 한 번 정한 번호는 image_ids.json 에 남겨서, 사진이 늘거나
        내보낼 상태를 바꿔도 같은 사진은 언제나 같은 번호를 쓴다 (새 사진은 지금까지의 가장 큰 번호 + 1).

        인자:
            item_ids: 번호가 필요한 사진 ID 들.

        반환:
            {사진 ID: image id}.
        """
        path = self.root / IMAGE_ID_FILE
        with self._lock:
            ids: dict[str, int] = {}
            if path.is_file():
                try:
                    ids = {str(k): int(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
                except (ValueError, TypeError, AttributeError) as e:
                    raise DatasetError(f"{IMAGE_ID_FILE} 를 읽지 못했습니다 (지우면 번호를 새로 매김): {e}") from e
            nxt = max(ids.values(), default=0) + 1
            added = False
            for iid in item_ids:
                if iid not in ids:
                    ids[iid], nxt, added = nxt, nxt + 1, True
            if added:
                _write_json_atomic(path, ids)
        return {iid: ids[iid] for iid in item_ids}

    def export_coco(self, statuses: tuple[str, ...] = ("done",)) -> dict[str, Any]:
        """COCO 형식(사진·라벨·카테고리)으로 내보낸다. 기본은 '완료' 상태 사진만.

        - image id 는 coco_image_ids() 로 사진마다 고정한다 (내보낼 때마다 바뀌지 않음).
        - 라벨 정의에 없는 카테고리(이름을 바꾸거나 지운 경우)의 라벨은 넣지 않고 info.skipped_labels 에 적는다.
        - 라벨 파일이 깨진 사진은 넣지 않고 info.skipped_images 에 적는다 (나머지는 그대로 내보냄).

        인자:
            statuses: 넣을 상태들.

        반환:
            COCO dict {info, images, annotations, categories}.
        """
        cats = []
        for c in self.schema.categories:
            entry: dict[str, Any] = {"id": c.id, "name": c.name, "supercategory": ""}
            if c.keypoint_names:
                entry["keypoints"] = c.keypoint_names
                entry["skeleton"] = []
            cats.append(entry)
        cat_id = {c.name: c.id for c in self.schema.categories}
        images, anns = [], []
        skipped_images: list[dict[str, str]] = []
        skipped_labels: list[dict[str, Any]] = []
        chosen: list[ImageAnnotation] = []
        for iid in self.item_ids():
            try:
                ann = self.load(iid)
            except DatasetError as e:
                skipped_images.append({"item_id": iid, "reason": str(e)})
                continue
            if ann.task.status in statuses:
                chosen.append(ann)
        image_ids = self.coco_image_ids([a.item_id for a in chosen])
        for ann in chosen:
            iid, n = ann.item_id, image_ids[ann.item_id]
            images.append({"id": n, "file_name": f"images/{iid.split('/')[0]}/{ann.image}", "item_id": iid,
                           "width": ann.width, "height": ann.height, "capture": ann.capture})
            for lb in ann.labels:
                if lb.get("category") not in cat_id:
                    skipped_labels.append({"item_id": iid, "label_id": lb.get("id"), "category": lb.get("category"),
                                           "reason": "라벨 정의에 없는 카테고리"})
                    continue
                shape = shape_from_dict(lb["shape"])
                x, y, w, h = shape.bbox()
                a: dict[str, Any] = {"id": len(anns) + 1, "image_id": n, "category_id": cat_id[lb["category"]],
                                     "label_id": lb.get("id"),
                                     "bbox": [x, y, w, h], "area": shape.area() or w * h, "iscrowd": 0,
                                     "attributes": lb.get("attributes", {})}
                if shape.kind == "polygon":
                    a["segmentation"] = [[c for pt in shape.points() for c in pt]]
                if shape.kind == "keypoints":
                    a["keypoints"] = [c for kp in shape.kps for c in kp]
                    a["num_keypoints"] = sum(1 for kp in shape.kps if kp[2] > 0)
                anns.append(a)
        return {"info": {"description": f"basler_calib_auto 데이터셋 ({self.root.name})",
                         "date_created": dt.datetime.now().isoformat(timespec="seconds"),
                         "statuses": list(statuses), "skipped_images": skipped_images,
                         "skipped_labels": skipped_labels},
                "images": images, "annotations": anns, "categories": cats}
