"""멀티 뷰(카메라 최대 8대 동시 보기) 웹 API."""
from __future__ import annotations

from fastapi import APIRouter, Request, WebSocket
from fastapi.responses import Response
from pydantic import BaseModel

from .web_responses import NO_STORE, call_service, jpeg_response, mjpeg_response, status_stream


class MultiConnectBody(BaseModel):
    """요청 본문: 열 카메라 ID 목록(칸 순서), 칸별 프로파일, 다른 모드 연결 끊기 확인."""
    device_ids: list[str]  # 장치 ID 목록 (최대 8개)
    profiles: dict[str, str] | None = None  # {장치 ID: 프로파일 이름} (선택)
    force: bool = False  # True 면 모노·스테레오 연결을 묻지 않고 끊는다


class SlotBody(BaseModel):
    """요청 본문: 칸 하나의 노출·게인 (지금 연결에만 적용)."""
    exposure_us: float | None = None  # 노출 (µs)
    gain_db: float | None = None  # 게인 (dB)


class ReopenBody(BaseModel):
    """요청 본문: 칸 하나 다시 열기 (프로파일 바꾸기)."""
    profile: str | None = None  # 바꿀 프로파일 ('' = 자동 선택, None = 그대로)


class ViewBody(BaseModel):
    """요청 본문: 화면 배치."""
    layout: int | None = None  # 칸 수 (None/0 = 자동, 1/2/4/6/8)
    focus: int | None = None  # 크게 볼 칸 번호 (-1/None = 격자 전체)
    selected: int | None = None  # 고른 칸 번호 (-1/None = 없음)


class CaptureBody(BaseModel):
    """요청 본문: 데이터셋 저장 (메모, 칸 번호)."""
    note: str = ""  # 메모
    indexes: list[int] | None = None  # 저장할 칸 (None = 정상인 칸 모두)


class RunBody(BaseModel):
    """요청 본문: 칸 하나의 실행 방식 (빠진 항목은 지금 값 그대로)."""
    mode: str | None = None  # continuous / interval / manual / hardware
    fps: float | None = None  # 연속 모드 fps (0 = 자동)
    interval_s: float | None = None  # 주기 촬영 간격 (초)
    delay_s: float | None = None  # 실행 뒤 시작까지 기다릴 시간 (초)
    line: str | None = None  # 외부 신호 입력선 (Line1 ...)
    autosave: bool | None = None  # 찍힌 장마다 데이터셋에 저장


class IndexesBody(BaseModel):
    """요청 본문: 칸 번호 목록 (None = 모든 칸)."""
    indexes: list[int] | None = None  # 칸 번호 (0 부터)


class ForceBody(BaseModel):
    """요청 본문: {force} (멀티 뷰 끊기는 확인이 필요 없지만 다른 모드와 같은 형식)."""
    force: bool = False  # 쓰지 않음


def multiview_router(multi, arbiter) -> APIRouter:
    """멀티 뷰 API 경로를 만든다.

    인자:
        multi: MultiViewService.
        arbiter: 모드 전환 관리자 (ModeArbiter). 모노·스테레오가 카메라를 쥐고 있으면 확인 후 놓게 한다.

    반환:
        APIRouter.
    """
    router = APIRouter()

    @router.get("/api/multi/devices")
    def devices():
        """고를 수 있는 카메라 목록 (최대 대수 포함).

        반환:
            MultiViewService.devices().
        """
        return call_service(multi.devices)

    @router.post("/api/multi/connect")
    def connect(body: MultiConnectBody):
        """고른 카메라들을 연다. 다른 모드가 카메라를 쥐고 있으면 409 로 확인을 받는다.

        인자:
            body: 요청 본문.

        반환:
            status().
        """
        with arbiter.lock:
            call_service(arbiter.release_others, "multi", body.force)
            return call_service(multi.connect, body.device_ids, body.profiles)

    @router.post("/api/multi/disconnect")
    def disconnect(body: ForceBody | None = None):  # noqa: ARG001
        """모든 카메라를 닫는다.

        인자:
            body: {force} (쓰지 않음).

        반환:
            status().
        """
        with arbiter.lock:
            return call_service(multi.disconnect)

    @router.get("/api/multi/status")
    def status():
        """연결·배치·칸별 상태.

        반환:
            status().
        """
        return multi.status()

    @router.post("/api/multi/view")
    def view(body: ViewBody):
        """화면 배치를 바꾼다 (칸 수, 한 칸 크게 보기, 고른 칸).

        인자:
            body: 요청 본문.

        반환:
            status().
        """
        return call_service(multi.set_view, body.layout, body.focus, body.selected)

    @router.post("/api/multi/cameras/{index}")
    def set_camera(index: int, body: SlotBody):
        """칸 하나의 노출·게인을 바꾼다 (프로파일 파일은 그대로).

        인자:
            index: 칸 번호 (0 부터).
            body: 요청 본문.

        반환:
            status().
        """
        return call_service(multi.set_camera, index, body.exposure_us, body.gain_db)

    @router.post("/api/multi/cameras/{index}/reopen")
    def reopen(index: int, body: ReopenBody | None = None):
        """칸 하나를 다시 연다 (끊긴 카메라 재연결 또는 프로파일 바꾸기).

        인자:
            index: 칸 번호.
            body: {profile} (선택).

        반환:
            status().
        """
        with arbiter.lock:
            return call_service(multi.reopen, index, body.profile if body else None)

    @router.post("/api/multi/cameras/{index}/run")
    def set_run(index: int, body: RunBody):
        """칸 하나의 실행 방식을 바꾼다 (연속/주기/수동/외부 신호, fps, 간격, 시작 지연, 자동 저장).

        인자:
            index: 칸 번호.
            body: 요청 본문.

        반환:
            status().
        """
        return call_service(multi.set_run, index, body.model_dump(exclude_unset=True))

    @router.post("/api/multi/cameras/{index}/start")
    def start_one(index: int):
        """칸 하나를 실행한다 (시작 지연이 있으면 그 뒤에 시작).

        인자:
            index: 칸 번호.

        반환:
            status().
        """
        return call_service(multi.start_slots, [index])

    @router.post("/api/multi/cameras/{index}/stop")
    def stop_one(index: int):
        """칸 하나를 멈춘다 (다른 칸은 계속).

        인자:
            index: 칸 번호.

        반환:
            status().
        """
        return call_service(multi.stop_slots, [index])

    @router.post("/api/multi/cameras/{index}/trigger")
    def trigger(index: int):
        """칸 하나에 지금 한 장 찍기 신호를 보낸다 (수동·주기 모드).

        인자:
            index: 칸 번호.

        반환:
            status().
        """
        return call_service(multi.trigger, index)

    @router.post("/api/multi/start")
    def start_all(body: IndexesBody | None = None):
        """여러 칸을 실행한다 (칸마다 자기 시작 지연 뒤에 시작).

        인자:
            body: {indexes} (없으면 모든 칸).

        반환:
            status().
        """
        return call_service(multi.start_slots, body.indexes if body else None)

    @router.post("/api/multi/stop")
    def stop_all(body: IndexesBody | None = None):
        """여러 칸을 멈춘다.

        인자:
            body: {indexes} (없으면 모든 칸).

        반환:
            status().
        """
        return call_service(multi.stop_slots, body.indexes if body else None)

    @router.post("/api/multi/capture")
    def capture(body: CaptureBody | None = None):
        """정상인 칸들의 원본을 라벨링 데이터셋에 저장한다 (같은 묶음 ID).

        인자:
            body: {note, indexes} (선택).

        반환:
            {group_id, saved, skipped}.
        """
        b = body or CaptureBody()
        return call_service(multi.capture, b.note, b.indexes)

    @router.get("/api/multi/cameras/{index}/frame.jpg")
    def snapshot(index: int, w: int = 0):
        """칸 하나의 최신 원본 프레임 (w 를 주면 그 가로 크기로 줄임).

        인자:
            index: 칸 번호.
            w: 가로 크기 (0 = 원본).

        반환:
            JPEG 응답.
        """
        jpg = call_service(multi.snapshot_jpeg, index, w or None)
        return Response(jpg, media_type="image/jpeg", headers=NO_STORE)

    @router.get("/api/multi/frame.jpg")
    def frame():
        """격자 화면 최신 JPEG 한 장.

        반환:
            JPEG 응답.
        """
        return jpeg_response(multi.pub.latest_jpeg()[1])

    @router.get("/api/multi/stream.mjpg")
    async def stream(request: Request, max_frames: int = 0):
        """격자 화면 MJPEG 스트림 (모노·스테레오와 같은 방식).

        인자:
            request: 요청 (연결 끊김 확인용).
            max_frames: 보낼 최대 프레임 수 (0 = 무제한, 테스트용).

        반환:
            multipart/x-mixed-replace 스트림.
        """
        return mjpeg_response(request, lambda last: multi.pub.wait_jpeg(last, 1.0), max_frames, blocking=True)

    @router.websocket("/ws/multi/status")
    async def ws_status(ws: WebSocket):
        """상태를 0.25초마다 보낸다.

        인자:
            ws: WebSocket 연결.
        """
        await status_stream(ws, multi.status)

    return router
