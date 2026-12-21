"""모노(카메라 1대) 촬영·결과·프로파일 웹 API.

스테레오(stereo_routes.py)·멀티 뷰(multiview_routes.py)와 같은 방식으로 라우터 하나로 묶는다.
"""
from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Request, WebSocket
from fastapi.responses import Response
from pydantic import BaseModel

from .result_images import mono_image_jpeg, mono_images
from .web_responses import (call_service as _call, jpeg_response, mjpeg_response, result_file_response,
                            result_zip_response, status_stream)


class NameBody(BaseModel):
    """요청 본문: {name, force} (프로파일 선택)."""
    name: str  # 프로파일 이름
    force: bool = False  # True 면 계산하지 않은 중지 세션이 있어도 진행 (확인 후 다시 보낼 때)


class DeviceBody(BaseModel):
    """요청 본문: {device_id, force} (카메라 연결)."""
    device_id: str  # 장치 ID (예: placeholder:TEMP-0001)
    force: bool = False  # True 면 계산하지 않은 중지 세션이 있어도 진행 (확인 후 다시 보낼 때)


class ForceBody(BaseModel):
    """요청 본문: {force} (연결 끊기)."""
    force: bool = False  # True 면 계산하지 않은 중지 세션이 있어도 진행 (확인 후 다시 보낼 때)


class StartBody(BaseModel):
    """요청 본문: {distance_mm} (가이드 촬영 시작). 거리를 비우면 설정 파일 값을 쓴다."""
    distance_mm: float | None = None  # 카메라~보드 작업 거리 (mm)


class RecaptureBody(BaseModel):
    """요청 본문: {names, distance_mm} (결과에서 고른 사진만 다시 찍기)."""
    names: list[str]  # 다시 찍을 사진 이름들
    distance_mm: float | None = None  # 가이드 작업 거리 (mm). 없으면 원래 촬영 때 거리


class MirrorBody(BaseModel):
    """요청 본문: {mirror} (영상 좌우 반전 표시)."""
    mirror: bool = False  # True 면 웹 영상을 좌우 반전


def mono_router(svc, arbiter) -> APIRouter:
    """모노 API 경로를 만든다.

    인자:
        svc: CalibService.
        arbiter: 모드 전환 관리자 (ModeArbiter). 스테레오·멀티 뷰가 카메라를 쥐고 있으면 확인 후 놓게 한다.

    반환:
        APIRouter.
    """
    router = APIRouter()

    # ------------------------------------------------------------------ 카메라
    @router.get("/api/camera/devices")
    def camera_devices():
        """카메라 목록 (실제 검색 + 임시 항목).

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return svc.devices()

    @router.post("/api/camera/connect")
    def camera_connect(body: DeviceBody):
        """선택한 카메라에 연결한다.

        인자:
            body: 요청 본문 (JSON).

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        with arbiter.lock:
            _call(arbiter.release_others, "mono", body.force)
            return _call(svc.connect, body.device_id, force=body.force)

    @router.post("/api/camera/disconnect")
    def camera_disconnect(body: ForceBody | None = None):
        """카메라 연결을 끊는다.

        인자:
            body: {force} (선택). 409 확인 뒤 force=true 로 다시 보낸다.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        with arbiter.lock:
            return _call(svc.disconnect, force=bool(body and body.force))

    @router.post("/api/camera/reconnect")
    def camera_reconnect():
        """같은 카메라에 다시 연결한다.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        with arbiter.lock:
            _call(arbiter.release_others, "mono", False)
            return _call(svc.reconnect)

    @router.get("/api/camera/info")
    def camera_info():
        """카메라 연결 상태와 정보.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return svc.camera_status()

    # ------------------------------------------------------------------ 영상
    @router.get("/api/frame.jpg")
    def frame_jpg():
        """현재 화면(오버레이 포함) 한 장을 JPEG 로.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return jpeg_response(svc.latest_jpeg()[1])

    @router.get("/api/stream.mjpg")
    async def stream(request: Request, max_frames: int = 0):
        """MJPEG 실시간 영상. 모든 브라우저가 같은 JPEG 를 공유한다. max_frames 는 테스트용.

        인자:
            request: 요청 (연결이 끊겼는지 확인용).
            max_frames: 보낼 최대 프레임 수 (0 = 무제한, 테스트용).

        반환:
            multipart/x-mixed-replace 스트림.
        """
        return mjpeg_response(request, lambda _: svc.latest_jpeg(), max_frames)

    # ------------------------------------------------------------------ 가이드 촬영 세션
    @router.get("/api/session/status")
    def session_status():
        """세션 진행 상황.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return svc.status()

    @router.post("/api/session/start")
    def session_start(body: StartBody | None = None):
        """가이드 촬영 세션을 시작한다. 본문에 distance_mm 가 있으면 그 거리에 맞게 가이드 크기를 정한다.

        인자:
            body: {distance_mm} (선택). 없으면 calibration.yaml 의 작업 거리.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        with arbiter.lock:
            return _call(svc.start_session, body.distance_mm if body else None)

    @router.post("/api/session/distance")
    def session_distance(body: StartBody):
        """촬영 중에 가이드 작업 거리를 바꾼다 (가이드 크기가 바로 바뀜).

        인자:
            body: {distance_mm}. 비우면 설정 파일 값.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return _call(svc.set_guide_distance, body.distance_mm)

    @router.post("/api/display/mirror")
    def display_mirror(body: MirrorBody):
        """웹 영상의 좌우 반전(표시만)을 켜거나 끈다. 저장 이미지와 계산에는 영향 없음.

        인자:
            body: {mirror}.

        반환:
            {display_mirror}.
        """
        return _call(svc.set_display_mirror, body.mirror)

    @router.post("/api/session/stop")
    def session_stop():
        """세션을 중지한다.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return _call(svc.stop_session)

    @router.post("/api/session/skip")
    def session_skip():
        """현재 목표를 건너뛴다.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return _call(svc.skip)

    @router.post("/api/session/capture")
    def session_capture():
        """지금 프레임을 강제로 저장한다.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return _call(svc.force_capture)

    @router.post("/api/calibrate")
    def calibrate():
        """지금까지 찍은 사진으로 캘리브레이션을 시작한다 (백그라운드).

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return _call(svc.calibrate_now)

    @router.get("/api/session/images/{name}")
    def session_image(name: str, w: int = 480):
        """세션에서 찍은 사진의 축소본(JPEG). 파일 이름 형식이 맞는 것만 허용.

        인자:
            name: 사진 파일 이름 (img_XXX_....png).
            w: 결과 이미지 가로 크기 (px).

        반환:
            JPEG.
        """
        import cv2
        p = _call(svc.session_image, name)
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)  # 컬러 사진은 컬러 그대로 (흑백 사진도 3채널로 읽힘)
        if img is None:
            raise HTTPException(404, f"사진을 읽지 못했습니다: {name}")
        s = min(1.0, max(64, min(w, 2000)) / img.shape[1])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return Response(buf.tobytes(), media_type="image/jpeg")

    @router.websocket("/ws/status")
    async def ws_status(ws: WebSocket):
        """WebSocket 으로 세션 상태를 0.25초마다 보낸다.
        svc.status() 는 서비스 잠금을 기다릴 수 있으므로(촬영 저장, 카메라 연결 중) 별도 스레드에서 불러서
        서버 전체(영상 스트림, 다른 요청)가 멈추지 않게 한다.

        인자:
            ws: WebSocket 연결.
        """
        await status_stream(ws, svc.status)

    # ------------------------------------------------------------------ 프로파일 (조회 + 활성 선택)
    @router.get("/api/profiles")
    def profiles():
        """프로파일 목록과 내용 (조회 전용).

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return svc.profiles()

    @router.post("/api/profiles/active")
    def set_profile(body: NameBody):
        """사용할 프로파일을 고른다 (값 수정은 불가).

        인자:
            body: 요청 본문 (JSON).

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        with arbiter.lock:
            return _call(svc.set_active_profile, body.name, force=body.force)

    # ------------------------------------------------------------------ 결과 (조회 전용)
    @router.get("/api/results")
    def results():
        """결과 버전 목록 (조회 전용).

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return svc.results()

    @router.get("/api/results/{serial}/{version}")
    def result_detail(serial: str, version: str):
        """결과 한 버전의 상세 (K, 왜곡 계수, 리포트, 무결성).

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return _call(svc.result_detail, serial, version)

    @router.post("/api/results/{serial}/{version}/recapture")
    def result_recapture(serial: str, version: str, body: RecaptureBody):
        """이 결과에서 고른 사진만 다시 찍는 촬영을 시작한다 (나머지 사진은 그대로 쓰고, 다 찍으면 새 버전으로 저장).
        결과 파일은 바꾸지 않는다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름).
            version: 결과 버전 폴더 이름.
            body: {names, distance_mm}.

        반환:
            JSON 응답 (status()).
        """
        with arbiter.lock:
            return _call(svc.start_recapture, serial, version, body.names, body.distance_mm)

    @router.post("/api/results/{serial}/{version}/activate")
    def result_activate(serial: str, version: str):
        """이 결과 버전을 '사용할 버전'으로 지정한다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return _call(svc.activate_result, serial, version)

    @router.get("/api/results/{serial}/{version}/files/{name}")
    def result_file(serial: str, version: str, name: str):
        """결과 폴더의 파일 하나를 내려받는다 (폴더에 있는 파일 이름만 허용).

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').
            name: 결과 폴더 안 파일 이름.

        반환:
            파일 다운로드.
        """
        path = _call(svc.result_path, serial, version)
        return result_file_response(path, name, f"{serial}_{version}")

    @router.get("/api/results/{serial}/{version}/images")
    def result_images(serial: str, version: str):
        """이 결과를 계산할 때 쓴 촬영 사진 목록 (사용한 사진 + 이상치로 빠진 사진, 조회 전용).

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름).
            version: 결과 버전 폴더 이름.

        반환:
            {folder, folder_found, items: [{name, status, error_px, available}]}.
        """
        return mono_images(_call(svc.result_path, serial, version))

    @router.get("/api/results/{serial}/{version}/images/{name}")
    def result_image(serial: str, version: str, name: str, w: int = 360):
        """결과에 쓴 촬영 사진 한 장의 축소 JPEG (report.json 에 적힌 이름만 허용).

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름).
            version: 결과 버전 폴더 이름.
            name: 사진 파일 이름.
            w: 가로 크기 (px, 64~2400).

        반환:
            JPEG.
        """
        path = _call(svc.result_path, serial, version)
        return Response(_call(mono_image_jpeg, path, name, w), media_type="image/jpeg")

    @router.get("/api/results/{serial}/{version}/download.zip")
    def result_zip(serial: str, version: str):
        """결과 폴더 전체를 zip 으로 내려받는다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').

        반환:
            zip 파일.
        """
        return result_zip_response(_call(svc.result_path, serial, version), f"{serial}_{version}")

    @router.get("/api/results/{serial}/{version}/undistort.jpg")
    def result_undistort(serial: str, version: str, w: int = 1100):
        """현재 카메라 영상을 이 결과로 왜곡 보정한 미리보기.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').
            w: 결과 이미지 가로 크기 (px).

        반환:
            JPEG.

        예외:
            400: 카메라 프레임이 없거나 해상도가 다를 때.
        """
        jpg = _call(svc.undistort_preview, serial, version, max(200, min(w, 2600)))
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @router.get("/api/results/{serial}/{version}/undistort.mjpg")
    async def result_undistort_stream(request: Request, serial: str, version: str,
                                      w: int = 1100, max_frames: int = 0):
        """현재 카메라 영상을 이 결과로 왜곡 보정한 실시간 MJPEG 영상.

        인자:
            request: 요청 (연결이 끊겼는지 확인용).
            serial: 카메라 시리얼 (결과 폴더 이름).
            version: 결과 버전 폴더 이름.
            w: 영상 가로 크기 (px).
            max_frames: 보낼 최대 프레임 수 (0 = 무제한, 테스트용).

        반환:
            multipart/x-mixed-replace 스트림.

        예외:
            404: 결과가 없을 때. 400: 카메라 프레임이 없거나 해상도가 다를 때 (스트림 시작 전에 확인).
        """
        w = max(200, min(w, 2600))
        await asyncio.to_thread(_call, svc.check_undistort, serial, version)

        return mjpeg_response(request, lambda last: svc.undistort_live(serial, version, last, w),
                              max_frames, blocking=True)

    return router
