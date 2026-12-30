"""설정 탭 웹 API: 촬영 설정(노출·게인)과 체커보드 사양의 조회·시험 적용·저장."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

from .web_responses import call_service


class AcquisitionBody(BaseModel):
    """요청 본문: 바꿀 촬영 설정 (보내지 않은 항목은 그대로)."""
    exposure_us: float | None = None  # 노출 시간 (µs)
    gain_db: float | None = None  # 게인 (dB)


class BoardBody(BaseModel):
    """요청 본문: 체커보드 사양."""
    inner_cols: int  # 가로 안쪽 코너 수
    inner_rows: int  # 세로 안쪽 코너 수
    square_mm: float  # 한 칸의 실제 크기 (mm)
    force: bool = False  # True 면 계산하지 않은 중지 세션이 있어도 진행 (확인 후 다시 보낼 때)


def settings_router(settings, arbiter) -> APIRouter:
    """설정 API 경로를 만든다.

    인자:
        settings: SettingsService.
        arbiter: 모드 전환 관리자 (ModeArbiter). 연결 전환·촬영 시작과 설정 변경이 겹치지 않게 그 잠금을 쓴다.

    반환:
        APIRouter.
    """
    router = APIRouter()

    @router.get("/api/settings")
    def view():
        """설정 탭에 보여 줄 모든 값.

        반환:
            {active, profiles, board, calibration_config, camera}.
        """
        return call_service(settings.view)

    @router.post("/api/settings/acquisition/try")
    def try_acquisition(body: AcquisitionBody):
        """촬영 설정을 연결된 카메라에만 적용해 본다 (저장하지 않음).

        인자:
            body: 바꿀 촬영 설정.

        반환:
            적용한 뒤의 촬영 설정 상태.
        """
        with arbiter.lock:
            return call_service(settings.try_acquisition, body.model_dump(exclude_none=True))

    @router.post("/api/settings/acquisition/{name}")
    def save_acquisition(name: str, body: AcquisitionBody):
        """촬영 설정을 프로파일에 저장한다.

        인자:
            name: 프로파일 이름.
            body: 저장할 촬영 설정.

        반환:
            저장한 뒤의 설정 전체.
        """
        with arbiter.lock:
            return call_service(settings.save_acquisition, name, body.model_dump(exclude_none=True))

    @router.post("/api/settings/board")
    def save_board(body: BoardBody):
        """체커보드 사양을 저장하고 바로 적용한다.

        인자:
            body: 체커보드 사양.

        반환:
            저장한 뒤의 설정 전체. 계산하지 않은 촬영이 남아 있으면 409.
        """
        with arbiter.lock:
            return call_service(settings.save_board, body.inner_cols, body.inner_rows, body.square_mm, body.force)

    return router
