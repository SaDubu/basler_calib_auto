"""라벨링(저작도구) 검증: 도형, 라벨 정의, 작업·검수 흐름, 데이터셋 저장·COCO 내보내기, 웹 API, 로그인, 멀티 뷰 저장."""
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from annotate import (BBox, ConflictError, Dataset, Keypoints, LabelSchema, Polygon, SchemaError, ShapeError, Task, WorkflowError,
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
    """사진 추가 → 라벨 저장(검사·작성자 기록) → 검수 → COCO 내보내기.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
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
    """사용자 추가(해시만 저장), 로그인 토큰, 위조·지운 사용자·역할 변경 거부.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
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
    """멀티 뷰 '데이터셋에 저장' → 라벨링 API 로 라벨 저장·검수·COCO 내보내기.

    인자:
        ann_client: (TestClient, AnnotationService, MultiViewService).
    """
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
    assert cap["frame_recv_ns"] > 0 and cap["group_spread_ms"] >= 0 and r.json()["spread_ms"] == cap["group_spread_ms"]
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
    """로그인을 켜면 API·WebSocket 은 쿠키가 필요하고, 역할에 따라 검수 동작이 막힌다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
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


def test_revision_conflict_blocks_silent_overwrite(tmp_path):
    """연 뒤에 다른 사람이 먼저 저장했으면, 옛 저장 번호로 보낸 저장·동작은 거절된다 (말없이 덮어쓰지 않음).

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    ds = _dataset(tmp_path)
    iid = ds.add_image(np.zeros((100, 120), np.uint8), {}, group="g", name="a")
    rev0 = ds.load(iid).revision
    a = ds.save_labels(iid, [BOX], "kim", "worker", revision=rev0)          # 첫 번째 사람
    assert a.revision == rev0 + 1 and a.saved_by == "kim"
    with pytest.raises(ConflictError, match="kim"):
        ds.save_labels(iid, [POLY], "lee", "worker", revision=rev0)          # 같은 번호로 연 두 번째 사람
    assert [lb["category"] for lb in ds.load(iid).labels] == ["물체"]       # 첫 번째 저장이 남아 있음
    with pytest.raises(ConflictError):
        ds.transition(iid, "submit", "kim", "worker", revision=rev0)
    b = ds.transition(iid, "submit", "kim", "worker", revision=a.revision)   # 최신 번호면 됨
    assert b.task.status == "submitted"
    ds.transition(iid, "reject", "park", "reviewer", "다시")                 # revision=None 이면 확인하지 않는다 (명령줄 호환)


def test_people_rules_when_enforced(tmp_path):
    """로그인을 켰을 때의 사람 구분: 작업자 지정, 자기 작업 승인 금지, 1차·2차 승인자 분리, 관리자 재배정.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    ds = Dataset(tmp_path / "ds", load_schema("default"), enforce_people=True)
    iid = ds.add_image(np.zeros((100, 120), np.uint8), {}, group="g", name="a")
    ds.save_labels(iid, [BOX], "kim", "worker")
    assert ds.load(iid).task.assignee == "kim"
    with pytest.raises(WorkflowError, match="kim"):
        ds.save_labels(iid, [POLY], "lee", "worker")                         # 남이 맡은 사진
    with pytest.raises(WorkflowError):
        ds.transition(iid, "submit", "lee", "worker")
    t = ds.load(iid).task
    assert t.can_edit("worker", "kim", True) and not t.can_edit("worker", "lee", True)
    ds.transition(iid, "submit", "kim", "worker")
    ds.transition(iid, "approve1", "park", "reviewer")
    t = ds.load(iid).task
    assert t.allowed_actions("reviewer", "park", True) == ["reject"]         # 1차 승인자는 2차 불가
    with pytest.raises(WorkflowError, match="1차"):
        ds.transition(iid, "approve2", "park", "reviewer")
    ds.transition(iid, "approve2", "choi", "reviewer")
    assert ds.load(iid).task.status == "done"
    # 관리자가 직접 작업한 사진은 관리자도 스스로 승인할 수 없다
    j = ds.add_image(np.zeros((100, 120), np.uint8), {}, group="g", name="b")
    ds.save_labels(j, [BOX], "boss", "admin")
    ds.transition(j, "submit", "boss", "admin")
    with pytest.raises(WorkflowError, match="자기"):
        ds.transition(j, "approve1", "boss", "admin")
    # 작업자 바꾸기는 관리자만, 바꾸면 새 작업자가 고칠 수 있다
    k = ds.add_image(np.zeros((100, 120), np.uint8), {}, group="g", name="c")
    ds.save_labels(k, [BOX], "kim", "worker")
    with pytest.raises(WorkflowError):
        ds.assign(k, "lee", "kim", "worker")
    ds.assign(k, "lee", "boss", "admin")
    ds.save_labels(k, [POLY], "lee", "worker")
    h = ds.load(k).task.history
    assert h[-1]["action"] == "assign" and "kim → lee" in h[-1]["comment"]
    # 규칙을 끈 데이터셋(로그인 꺼짐)에서는 한 사람이 모든 단계를 할 수 있다
    solo = _dataset(tmp_path / "solo")
    m = solo.add_image(np.zeros((100, 120), np.uint8), {}, group="g", name="a")
    solo.save_labels(m, [BOX], "local", "admin")
    for act in ("submit", "approve1", "approve2"):
        solo.transition(m, act, "local", "admin")
    assert solo.load(m).task.status == "done"


def test_web_conflict_409_and_people_rules(tmp_path):
    """웹: 옛 저장 번호로 저장하면 409, 로그인을 켜면 남이 맡은 사진 저장이 막히고 관리자가 작업자를 바꾼다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    store = UserStore(tmp_path / "users.json")
    for name, role in (("kim", "worker"), ("lee", "worker"), ("boss", "admin")):
        store.add(name, "password1", role)
    auth = Auth(store, tmp_path / ".secret", enabled=True)
    mono = CalibService(fake=True, data_root=tmp_path, auto_connect=False)
    app = create_app(mono, multiview_service=MultiViewService(fake=True), auth=auth)
    ann = app.state.annotation
    assert ann.enforce_people                                          # 로그인을 켜면 규칙이 켜짐
    iid = ann.dataset.add_image(np.zeros((60, 80), np.uint8), {}, group="g", name="a")
    path = "/api/annotate/items/" + iid

    def login(client, name):
        """다른 사용자로 다시 로그인한다.

        인자:
            client: 웹 시험 클라이언트 (TestClient).
            name: 로그인할 사용자 이름.
        """
        client.cookies.clear()
        assert client.post("/api/auth/login", json={"name": name, "password": "password1"}).status_code == 200

    with TestClient(app) as client:
        login(client, "kim")
        rev = client.get(path).json()["annotation"]["revision"]
        r = client.put(path + "/labels", json={"labels": [BOX], "revision": rev})
        assert r.status_code == 200 and r.json()["annotation"]["revision"] == rev + 1
        r = client.put(path + "/labels", json={"labels": [], "revision": rev})      # 옛 번호
        assert r.status_code == 409 and "kim" in r.json()["detail"]
        login(client, "lee")
        one = client.get(path).json()
        assert not one["can_edit"] and "kim" in one["edit_block"] and not one["can_assign"]
        assert client.put(path + "/labels", json={"labels": []}).status_code == 400
        assert client.post(path + "/assign", json={"assignee": "lee"}).status_code == 400   # 관리자만
        login(client, "boss")
        assert client.post(path + "/assign", json={"assignee": "nobody"}).status_code == 400   # 없는 사람
        r = client.post(path + "/assign", json={"assignee": "lee"})
        assert r.status_code == 200 and r.json()["annotation"]["task"]["assignee"] == "lee"
        login(client, "lee")
        assert client.put(path + "/labels", json={"labels": []}).status_code == 200


def test_coco_ids_stable_and_bad_entries_skipped(tmp_path):
    """COCO image id 는 사진마다 고정되고, 정의에 없는 카테고리 라벨과 깨진 라벨 파일은 빼고 이유를 남긴다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    ds = _dataset(tmp_path)
    img = np.zeros((100, 120), np.uint8)

    def finish(iid, labels):
        """라벨을 달고 완료 상태까지 보낸다.

        인자:
            iid: 사진 ID ('<묶음>/<이름>').
            labels: 달아 줄 라벨 목록.
        """
        ds.save_labels(iid, labels, "kim", "worker")
        for act, who, role in (("submit", "kim", "worker"), ("approve1", "p", "reviewer"), ("approve2", "q", "reviewer")):
            ds.transition(iid, act, who, role)

    b = ds.add_image(img, {}, group="g2", name="b")
    finish(b, [BOX])
    first = ds.export_coco()
    id_b = first["images"][0]["id"]
    a = ds.add_image(img, {}, group="g1", name="a")      # 이름 순으로 앞에 오는 새 사진
    finish(a, [BOX, POLY])
    second = ds.export_coco()
    ids = {im["item_id"]: im["id"] for im in second["images"]}
    assert ids[b] == id_b and ids[a] != id_b                 # 먼저 있던 사진의 번호는 그대로
    assert all(x["image_id"] in ids.values() for x in second["annotations"])
    # 라벨 정의에서 카테고리가 사라진 라벨은 빠지고 이유가 남는다 (category_id 가 null 로 나가지 않음)
    jp = ds.images_dir / "g1" / "a.json"
    d = json.loads(jp.read_text(encoding="utf-8"))
    d["labels"][1]["category"] = "옛이름"
    jp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    third = ds.export_coco()
    assert all(x["category_id"] is not None for x in third["annotations"])
    assert [x["category"] for x in third["info"]["skipped_labels"]] == ["옛이름"]
    # 라벨 파일이 깨진 사진이 있어도 나머지는 내보낸다
    (ds.images_dir / "g2" / "b.json").write_text("{깨짐", encoding="utf-8")
    fourth = ds.export_coco()
    assert [im["item_id"] for im in fourth["images"]] == [a]
    assert fourth["info"]["skipped_images"][0]["item_id"] == b
