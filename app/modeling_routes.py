"""MAVS 모델링 실행 API (/api/modeling/*). 만든 결과의 조회는 /api/models (model_routes.py)."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from .modeling_service import ModelingService
from .web_responses import call_service


class ModelingBody(BaseModel):
    """요청 본문: 모델링할 장면과 설정."""
    scene: str            # 장면 ID (GET /api/modeling/scenes 의 id)
    preset: str = "auto"  # 설정 이름 (GET /api/modeling 의 presets)


def modeling_router(svc: ModelingService) -> APIRouter:
    """모델링 실행 API 경로를 만든다.

    인자:
        svc: ModelingService.

    반환:
        APIRouter.
    """
    router = APIRouter(prefix="/api/modeling")

    @router.get("")
    def status():
        """MAVS 상태(켜는 중·예열 중·준비됨 등)와 최근 작업.

        반환:
            ModelingService.status().
        """
        return svc.status()

    @router.get("/scenes")
    def scenes():
        """모델링할 수 있는 원본 장면.

        반환:
            {"items": [{id, name, group}]}.
        """
        return {"items": call_service(svc.scenes.list)}

    @router.post("/jobs")
    def submit(body: ModelingBody):
        """모델링을 요청한다. 끝날 때까지 기다리지 않는다.

        인자:
            body: 요청 본문.

        반환:
            작업 dict. 없는 장면은 404, 꺼져 있거나 설정이 틀리면 400.
        """
        return call_service(svc.submit, body.scene, body.preset)

    return router
