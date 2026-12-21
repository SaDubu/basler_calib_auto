"""라벨링 API (/api/annotate/*). 사진 ID 는 '<묶음>/<이름>' 이라 경로에 group, name 두 부분으로 받는다."""
from __future__ import annotations

from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, Request
from fastapi.responses import Response
from pydantic import BaseModel

from .auth import current_user
from .web_responses import NO_STORE, call_service


class LabelsBody(BaseModel):
    """요청 본문: 라벨 목록 전체."""
    labels: list[dict[str, Any]]  # [{id?, category, shape, attributes}]
    revision: int | None = None  # 화면이 연 저장 번호 (다르면 409: 그사이 다른 사람이 저장함)


class ActionBody(BaseModel):
    """요청 본문: 작업 상태 변경."""
    action: str  # start / submit / approve1 / approve2 / reject
    comment: str = ""  # 메모 (반려 이유는 필수)
    revision: int | None = None  # 화면이 연 저장 번호 (다르면 409)


class AssignBody(BaseModel):
    """요청 본문: 작업자 바꾸기 (관리자만)."""
    assignee: str | None = None  # 새 작업자 이름 (None/'' = 비우기)
    revision: int | None = None  # 화면이 연 저장 번호 (다르면 409)


def annotate_router(svc) -> APIRouter:
    """라벨링 API 경로를 만든다.

    인자:
        svc: AnnotationService.

    반환:
        APIRouter.
    """
    router = APIRouter()

    @router.get("/api/annotate/info")
    def info(request: Request):
        """라벨 정의, 상태·동작 이름, 내 역할.

        인자:
            request: 요청 (로그인 사용자).

        반환:
            AnnotationService.info().
        """
        return svc.info(current_user(request))

    @router.get("/api/annotate/items")
    def items(status: str = ""):
        """사진 목록과 진행 현황.

        인자:
            status: 상태로 거르기 (빈 값 = 전체).

        반환:
            {items, progress}.
        """
        return call_service(svc.items, status)

    @router.get("/api/annotate/items/{group}/{name}")
    def item(group: str, name: str, request: Request):
        """사진 한 장의 라벨·상태·할 수 있는 동작.

        인자:
            group: 묶음.
            name: 이름.
            request: 요청.

        반환:
            AnnotationService.item().
        """
        return call_service(svc.item, f"{group}/{name}", current_user(request))

    @router.get("/api/annotate/items/{group}/{name}/image.jpg")
    def image(group: str, name: str, w: int = 0):
        """사진 (JPEG). w 를 주면 그 가로로 줄인다 (목록 미리보기용).

        인자:
            group: 묶음.
            name: 이름.
            w: 가로 (0 = 원본).

        반환:
            JPEG 응답.
        """
        data = call_service(svc.image_jpeg, f"{group}/{name}", max(0, min(w, 8000)))
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=60"})

    @router.put("/api/annotate/items/{group}/{name}/labels")
    def save(group: str, name: str, body: LabelsBody, request: Request):
        """라벨 목록을 저장한다.

        인자:
            group: 묶음.
            name: 이름.
            body: 요청 본문.
            request: 요청.

        반환:
            저장 후 item().
        """
        return call_service(svc.save_labels, f"{group}/{name}", body.labels, current_user(request), body.revision)

    @router.post("/api/annotate/items/{group}/{name}/action")
    def action(group: str, name: str, body: ActionBody, request: Request):
        """작업 상태를 바꾼다 (검수 요청·승인·반려).

        인자:
            group: 묶음.
            name: 이름.
            body: 요청 본문.
            request: 요청.

        반환:
            바꾼 뒤 item().
        """
        return call_service(svc.act, f"{group}/{name}", body.action, current_user(request), body.comment,
                            body.revision)

    @router.post("/api/annotate/items/{group}/{name}/assign")
    def assign(group: str, name: str, body: AssignBody, request: Request):
        """작업자를 바꾸거나 비운다 (관리자만).

        인자:
            group: 묶음.
            name: 이름.
            body: 요청 본문.
            request: 요청.

        반환:
            바꾼 뒤 item().
        """
        return call_service(svc.assign, f"{group}/{name}", body.assignee, current_user(request), body.revision)

    @router.get("/api/annotate/export/coco.json")
    def export(statuses: str = "done"):
        """COCO JSON 내보내기 (기본: 완료 상태만). 서버의 데이터셋 exports/ 에도 저장한다.

        인자:
            statuses: 쉼표로 구분한 상태들.

        반환:
            JSON 파일 내려받기.
        """
        name, data = call_service(svc.export_coco, [s for s in statuses.split(",") if s])
        return Response(data, media_type="application/json",
                        headers={**NO_STORE, "Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}"})

    return router
