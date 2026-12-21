"""라벨링(저작도구) 검증: 도형, 라벨 정의, 작업·검수 흐름, 데이터셋 저장·COCO 내보내기, 웹 API, 로그인, 멀티 뷰 저장."""
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from annotate import (BBox, Dataset, Keypoints, LabelSchema, Polygon, SchemaError, ShapeError, Task, WorkflowError,
                      load_schema, shape_from_dict)
from app.annotate_service import AnnotationService
from app.auth import Auth, AuthError, UserStore
from app.multiview_service import MultiViewService
from app.server import create_app
from app.service import CalibService
from core import practice_devices

BOX = {"category": "물체", "shape": {"type": "bbox", "x": 10, "y": 20, "w": 30, "h": 40}, "attributes": {"occluded": True}}
POLY = {"category": "결함", "shape": {"type": "polygon", "points": [[0, 0], [50, 0], [50, 50]]}, "attributes": {"kind": "긁힘"}}
KPS = {"category": "기준점", "shape": {"type": "keypoints", "points": [[5, 5, 2], [0, 0, 0], [7, 8, 1], [9, 9, 2]]}}


def _dataset(tmp_path) -> Dataset:
    """기본 라벨 정의로 빈 데이터셋을 만든다.

    인자:
        tmp_path: pytest 임시 폴더.

    반환:
        Dataset.
    """
    return Dataset(tmp_path / "ds", load_schema("default"))


def test_shapes_roundtrip_and_validate():
    """도형 dict 왕복, 넓이·외곽, 영상 밖 좌표·잘못된 값 거부."""
    b = shape_from_dict({"type": "bbox", "x": 1, "y": 2, "w": 3, "h": 4})
    assert isinstance(b, BBox) and b.area() == 12 and b.bbox() == (1, 2, 3, 4)
    p = shape_from_dict({"type": "polygon", "points": [[0, 0], [4, 0], [4, 4], [0, 4]]})
    assert isinstance(p, Polygon) and p.area() == 16
    k = shape_from_dict(KPS["shape"])
    assert isinstance(k, Keypoints) and len(k.points()) == 3 and k.to_dict()["points"][1] == [0, 0, 0]
    for bad in ({"type": "bbox", "x": 0, "y": 0, "w": 0, "h": 5}, {"type": "polygon", "points": [[0, 0], [1, 1]]},
                {"type": "keypoints", "points": [[1, 1, 5]]}, {"type": "circle"}):
        with pytest.raises(ShapeError):
            shape_from_dict(bad)
    with pytest.raises(ShapeError):
        shape_from_dict({"type": "bbox", "x": 90, "y": 0, "w": 20, "h": 5}).validate(100, 100)


def test_schema_checks_category_shape_and_attributes():
    """라벨 정의 검사: 카테고리·도형 종류·필수 속성·모르는 속성."""
    schema = load_schema("default")
    assert isinstance(schema, LabelSchema) and [c.name for c in schema.categories] == ["물체", "결함", "기준점"]
    shape, attrs = schema.validate_label(BOX, 100, 100)
    assert shape.kind == "bbox" and attrs == {"occluded": True}
    with pytest.raises(SchemaError):     # 결함 종류(kind)는 필수
        schema.validate_label({**POLY, "attributes": {}}, 100, 100)
    with pytest.raises(SchemaError):     # 선택지에 없는 값
        schema.validate_label({**POLY, "attributes": {"kind": "없는값"}}, 100, 100)
    with pytest.raises(SchemaError):     # 물체에는 키포인트 불가
        schema.validate_label({"category": "물체", "shape": KPS["shape"]}, 100, 100)
    with pytest.raises(SchemaError):     # 모르는 카테고리
        schema.validate_label({**BOX, "category": "없음"}, 100, 100)
    with pytest.raises(SchemaError):     # 모르는 속성
        schema.validate_label({**BOX, "attributes": {"color": "red"}}, 100, 100)


def test_workflow_roles_and_states():
    """작업자 → 검수 요청 → 검수자 1차·2차 승인, 반려는 이유 필수, 역할 권한."""
    t = Task()
    with pytest.raises(WorkflowError):
        t.apply("approve1", "rev", "reviewer")       # 작업 전에는 승인 불가
    t.note_edit("kim", "worker")
    assert t.status == "in_progress" and t.assignee == "kim"
    t.apply("submit", "kim", "worker")
    assert not t.can_edit("worker") and t.can_edit("admin")
    with pytest.raises(WorkflowError):
        t.apply("approve1", "kim", "worker")         # 작업자는 승인 불가
    with pytest.raises(WorkflowError):
        t.apply("reject", "rev", "reviewer")         # 반려는 이유 필수
    t.apply("reject", "rev", "reviewer", "모서리가 어긋남")
    assert t.status == "rejected" and t.can_edit("worker")
    t.note_edit("kim", "worker")                     # 반려 뒤 고치면 다시 작업 중
    assert t.status == "in_progress"
    t.apply("submit", "kim", "worker")
    t.apply("approve1", "rev", "reviewer")
    t.apply("approve2", "rev2", "reviewer")
    assert t.status == "done" and t.allowed_actions("worker") == [] and t.allowed_actions("reviewer") == ["reject"]
    assert Task.from_dict(t.to_dict()).history == t.history


def test_dataset_save_transition_export(tmp_path):
    """사진 추가 → 라벨 저장(검사·작성자 기록) → 검수 → COCO 내보내기."""
    ds = _dataset(tmp_path)
    img = np.zeros((100, 120, 3), np.uint8)
    iid = ds.add_image(img, {"camera_serial": "S1"}, group="g1", name="a")
    assert iid == "g1/a" and ds.image_path(iid).is_file()
    ann = ds.save_labels(iid, [BOX, POLY, KPS], "kim", "worker")
    assert len(ann.labels) == 3 and ann.task.status == "in_progress"
    first = ann.labels[0]
    # 같은 라벨을 다시 저장하면 작성자·시각은 그대로, 바뀐 라벨만 새로
    again = ds.save_labels(iid, [first, {**ann.labels[1], "attributes": {"kind": "찍힘"}}], "lee", "worker")
    assert again.labels[0]["by"] == "kim" and again.labels[1]["by"] == "lee" and len(again.labels) == 2
    with pytest.raises(SchemaError):
        ds.save_labels(iid, [{**BOX, "shape": {"type": "bbox", "x": 100, "y": 0, "w": 50, "h": 5}}], "kim", "worker")
    assert len(ds.load(iid).labels) == 2               # 실패한 저장은 아무것도 바꾸지 않음
    ds.transition(iid, "submit", "kim", "worker")
    with pytest.raises(WorkflowError):
        ds.save_labels(iid, [BOX], "kim", "worker")    # 검수 중에는 잠김
    ds.transition(iid, "approve1", "rev", "reviewer")
    ds.transition(iid, "approve2", "rev", "reviewer")
    ds.add_image(img, {}, group="g1", name="b")        # 작업 전 사진 (내보내기에서 빠짐)
    prog = ds.progress()
    assert prog["total"] == 2 and prog["by_status"]["done"] == 1 and prog["by_status"]["new"] == 1
    assert [i["id"] for i in ds.items("done")] == ["g1/a"]
    coco = ds.export_coco()
    assert len(coco["images"]) == 1 and len(coco["annotations"]) == 2
    a0 = coco["annotations"][0]
    assert a0["bbox"] == [10, 20, 30, 40] and a0["area"] == 1200 and a0["category_id"] == 1
    assert {c["name"] for c in coco["categories"]} == {"물체", "결함", "기준점"}
    # 잘못된 ID 는 폴더 밖으로 나가지 못한다
    with pytest.raises(Exception):
        ds.load("../../etc/passwd")


def test_user_store_and_tokens(tmp_path):
    """사용자 추가(해시만 저장), 로그인 토큰, 위조·지운 사용자·역할 변경 거부."""
    store = UserStore(tmp_path / "users.json")
    with pytest.raises(AuthError):
        store.add("kim", "short", "worker")
    with pytest.raises(AuthError):
        store.add("kim", "password1", "boss")
    store.add("kim", "password1", "worker")
    raw = (tmp_path / "users.json").read_text(encoding="utf-8")
    assert "password1" not in raw
    auth = Auth(store, tmp_path / ".secret", enabled=True)
    token, user = auth.login("kim", "password1")
    assert auth.user_from_token(token) == user and user.role == "worker"
    assert auth.user_from_token(token[:-2] + "xx") is None
    with pytest.raises(AuthError):
        auth.login("kim", "wrong-pass")
    store.add("kim", "password1", "reviewer")          # 역할이 바뀌면 다시 로그인
    assert auth.user_from_token(token) is None
    # 키 파일이 같으면 서버를 다시 켜도 토큰이 유효
    token2, _ = auth.login("kim", "password1")
    assert Auth(store, tmp_path / ".secret", enabled=True).user_from_token(token2) is not None
    assert store.remove("kim") and auth.user_from_token(token2) is None


@pytest.fixture
def ann_client(tmp_path):
    """가상 카메라 + 임시 데이터 폴더로 만든 웹 앱 (로그인 꺼짐).

    인자:
        tmp_path: pytest 임시 폴더.

    반환:
        (TestClient, AnnotationService, MultiViewService).
    """
    mono = CalibService(fake=True, data_root=tmp_path, auto_connect=False)
    multi = MultiViewService(fake=True)
    ann = AnnotationService(dataset_dir=tmp_path / "dataset")
    with TestClient(create_app(mono, multiview_service=multi, annotation_service=ann)) as client:
        yield client, ann, multi


def test_multiview_capture_to_dataset_and_web_flow(ann_client):
    """멀티 뷰 '데이터셋에 저장' → 라벨링 API 로 라벨 저장·검수·COCO 내보내기."""
    client, ann, multi = ann_client
    assert client.post("/api/multi/capture", json={}).status_code == 400   # 연결 전
    ids = [d["id"] for d in practice_devices(3)]
    assert client.post("/api/multi/connect", json={"device_ids": ids}).status_code == 200
    t0 = time.time()
    while time.time() - t0 < 10 and not all(s["ok"] and s["fps"] > 0 for s in client.get("/api/multi/status").json()["slots"]):
        time.sleep(0.1)
    r = client.post("/api/multi/capture", json={"note": "첫 묶음"})
    assert r.status_code == 200, r.text
    saved = r.json()["saved"]
    assert len(saved) == 3
    items = client.get("/api/annotate/items").json()
    assert items["progress"]["total"] == 3
    iid = saved[0]["item_id"]
    path = "/api/annotate/items/" + iid
    one = client.get(path).json()
    cap = one["annotation"]["capture"]
    assert cap["camera_serial"] == "FAKE-0001" and cap["note"] == "첫 묶음" and cap["group_id"] == r.json()["group_id"]
    assert cap["profile"] and cap["exposure_us"] and one["can_edit"] and "submit" in one["actions"]
    jpg = client.get(path + "/image.jpg?w=400")
    assert jpg.status_code == 200 and jpg.content[:2] == b"\xff\xd8"
    # 라벨 저장 (틀린 라벨은 400)
    assert client.put(path + "/labels", json={"labels": [{**POLY, "attributes": {}}]}).status_code == 400
    r = client.put(path + "/labels", json={"labels": [BOX, POLY]})
    assert r.status_code == 200 and len(r.json()["annotation"]["labels"]) == 2
    assert client.post(path + "/action", json={"action": "reject"}).status_code == 400   # 검수 요청 전
    for act in ("submit", "approve1", "approve2"):
        r = client.post(path + "/action", json={"action": act})
        assert r.status_code == 200, r.text
    assert r.json()["annotation"]["task"]["status"] == "done"
    coco = client.get("/api/annotate/export/coco.json")
    assert coco.status_code == 200 and "attachment" in coco.headers.get("content-disposition", "")
    data = json.loads(coco.content)
    assert len(data["images"]) == 1 and len(data["annotations"]) == 2
    assert list((ann.root / "exports").glob("coco_*.json"))
    assert client.get("/api/annotate/items/x/없음").status_code == 404
    assert client.get("/api/annotate/items?status=bogus").status_code == 400


def test_login_required_when_enabled(tmp_path):
    """로그인을 켜면 API·WebSocket 은 쿠키가 필요하고, 역할에 따라 검수 동작이 막힌다."""
    store = UserStore(tmp_path / "users.json")
    store.add("kim", "password1", "worker")
    store.add("park", "password2", "reviewer")
    auth = Auth(store, tmp_path / ".secret", enabled=True)
    mono = CalibService(fake=True, data_root=tmp_path, auto_connect=False)
    ann = AnnotationService(dataset_dir=tmp_path / "dataset")
    iid = ann.dataset.add_image(np.zeros((60, 80), np.uint8), {}, group="g", name="a")
    app = create_app(mono, multiview_service=MultiViewService(fake=True), annotation_service=ann, auth=auth)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200                       # 화면 파일은 열림
        assert client.get("/api/auth/me").json() == {"enabled": True, "user": None}
        assert client.get("/api/annotate/items").status_code == 401
        assert client.get("/api/camera/status").status_code == 401
        with pytest.raises(Exception):
            with client.websocket_connect("/ws/multi/status") as ws:
                ws.receive_json()
        assert client.post("/api/auth/login", json={"name": "kim", "password": "nope-nope"}).status_code == 401
        r = client.post("/api/auth/login", json={"name": "kim", "password": "password1"})
        assert r.status_code == 200 and r.json()["user"]["role"] == "worker"
        assert "httponly" in r.headers["set-cookie"].lower()
        path = "/api/annotate/items/" + iid
        assert client.put(path + "/labels", json={"labels": [BOX]}).status_code == 200
        assert client.post(path + "/action", json={"action": "submit"}).status_code == 200
        r = client.post(path + "/action", json={"action": "approve1"})
        assert r.status_code == 400 and "검수자" in r.json()["detail"]
        with client.websocket_connect("/ws/multi/status") as ws:     # 로그인 후에는 연결됨
            assert "slots" in ws.receive_json()
        client.post("/api/auth/logout")
        client.cookies.clear()
        client.post("/api/auth/login", json={"name": "park", "password": "password2"})
        r = client.post(path + "/action", json={"action": "approve1"})
        assert r.status_code == 200 and r.json()["annotation"]["task"]["history"][-1]["user"] == "park"
        assert client.put(path + "/labels", json={"labels": []}).status_code == 400   # 검수 중 잠김
