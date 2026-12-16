"""FastAPI 웹 서버.

    python -m app.cli serve              # 실제 카메라 검색 + 임시 카메라 목록
    python -m app.cli serve --fake       # pylon 검색 없이 임시 카메라만 (카메라 없는 PC/서버)
    브라우저: http://<PC IP>:8000

카메라는 이 서버 프로세스 하나만 연다. 여러 브라우저가 같은 영상을 공유한다.
캘리브레이션 결과는 조회만 가능하다 (수정/삭제 API 없음, PLAN.md 5.5).
"""
from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core import PROJECT_ROOT
from .service import CalibService, ConfirmRequired
from .stereo_routes import stereo_router
from .stereo_service import StereoService
from .web_responses import (call_service as _call, jpeg_response, mjpeg_response, result_file_response,
                            result_zip_response, status_stream)

log = logging.getLogger(__name__)
WEB_DIR = PROJECT_ROOT / "web"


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


class MirrorBody(BaseModel):
    """요청 본문: {mirror} (영상 좌우 반전 표시)."""
    mirror: bool = False  # True 면 웹 영상을 좌우 반전


def create_app(service: CalibService | None = None, manage_service: bool = True,
               stereo_service: StereoService | None = None, **service_kwargs) -> FastAPI:
    """FastAPI 앱을 만들고 모든 API 경로를 등록한다. 서비스(CalibService)는 하나만 만들어 모든 요청이 공유한다.
    manage_service=True 면 서버 시작/종료 때 서비스도 시작/종료한다.

    인자:
        service: 이미 만든 서비스 (테스트용). None 이면 service_kwargs 로 새로 만든다.
        manage_service: True 면 서버 시작/종료 때 두 서비스를 시작하고 정리한다.
        stereo_service: 이미 만든 스테레오 서비스 (선택).
        **service_kwargs: CalibService 생성자로 넘길 인자 (fake, stream_width, jpeg_quality, auto_connect 등).

    반환:
        FastAPI 앱.

    사용 예:
        app = create_app(fake=True)
        uvicorn.run(app, host='0.0.0.0', port=8000)
    """
    svc = service or CalibService(**service_kwargs)
    stereo = stereo_service or StereoService(fake=svc.fake, board_name=svc.board_name, data_root=svc.data_root,
                                             config_dir=svc.config_dir, stream_width=svc.stream_width,
                                             jpeg_quality=svc.pub.jpeg_quality)
    mode_lock = threading.RLock()

    def release_stereo(force: bool) -> None:
        """모노 연결이 스테레오 리그의 카메라를 동시에 열지 않게 한다."""
        if stereo.owns_rig():
            if not force:
                raise ConfirmRequired("스테레오 리그 연결을 끊고 모노 카메라를 연결할까요?")
            stereo.disconnect(force=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """서버 시작 시 서비스(카메라·처리 스레드)를 시작하고, 종료 시 정리한다.

        인자:
            app: FastAPI 앱.
        """
        try:
            if manage_service:
                svc.start()
                stereo.start()
            yield
        finally:
            if manage_service:
                try:
                    stereo.stop()
                finally:
                    svc.stop()

    app = FastAPI(title="basler_calib_auto", lifespan=lifespan)
    app.include_router(stereo_router(stereo, svc, mode_lock))
    app.state.service = svc

    # ------------------------------------------------------------------ 화면
    @app.get("/", include_in_schema=False)
    def index():
        """웹 화면(web/index.html).

        반환:
            index.html 파일 응답.
        """
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.middleware("http")
    async def no_cache_web(request: Request, call_next):
        """화면 파일(/, /static/*)은 브라우저가 옛 버전을 쓰지 않도록 매번 새로 확인하게 한다.

        인자:
            request: 들어온 요청.
            call_next: 다음 처리 함수.

        반환:
            Cache-Control: no-cache 를 붙인 응답 (화면 파일일 때만).
        """
        resp = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    # ------------------------------------------------------------------ 카메라
    @app.get("/api/camera/devices")
    def camera_devices():
        """카메라 목록 (실제 검색 + 임시 항목).

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return svc.devices()

    @app.post("/api/camera/connect")
    def camera_connect(body: DeviceBody):
        """선택한 카메라에 연결한다.

        인자:
            body: 요청 본문 (JSON).

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        with mode_lock:
            _call(release_stereo, body.force)
            return _call(svc.connect, body.device_id, force=body.force)

    @app.post("/api/camera/disconnect")
    def camera_disconnect(body: ForceBody | None = None):
        """카메라 연결을 끊는다.

        인자:
            body: {force} (선택). 409 확인 뒤 force=true 로 다시 보낸다.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        with mode_lock:
            return _call(svc.disconnect, force=bool(body and body.force))

    @app.post("/api/camera/reconnect")
    def camera_reconnect():
        """같은 카메라에 다시 연결한다.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        with mode_lock:
            _call(release_stereo, False)
            return _call(svc.reconnect)

    @app.get("/api/camera/info")
    def camera_info():
        """카메라 연결 상태와 정보.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return svc.camera_status()

    # ------------------------------------------------------------------ 영상
    @app.get("/api/frame.jpg")
    def frame_jpg():
        """현재 화면(오버레이 포함) 한 장을 JPEG 로.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return jpeg_response(svc.latest_jpeg()[1])

    @app.get("/api/stream.mjpg")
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
    @app.get("/api/session/status")
    def session_status():
        """세션 진행 상황.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return svc.status()

    @app.post("/api/session/start")
    def session_start(body: StartBody | None = None):
        """가이드 촬영 세션을 시작한다. 본문에 distance_mm 가 있으면 그 거리에 맞게 가이드 크기를 정한다.

        인자:
            body: {distance_mm} (선택). 없으면 calibration.yaml 의 작업 거리.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        with mode_lock:
            return _call(svc.start_session, body.distance_mm if body else None)

    @app.post("/api/session/distance")
    def session_distance(body: StartBody):
        """촬영 중에 가이드 작업 거리를 바꾼다 (가이드 크기가 바로 바뀜).

        인자:
            body: {distance_mm}. 비우면 설정 파일 값.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return _call(svc.set_guide_distance, body.distance_mm)

    @app.post("/api/display/mirror")
    def display_mirror(body: MirrorBody):
        """웹 영상의 좌우 반전(표시만)을 켜거나 끈다. 저장 이미지와 계산에는 영향 없음.

        인자:
            body: {mirror}.

        반환:
            {display_mirror}.
        """
        return _call(svc.set_display_mirror, body.mirror)

    @app.post("/api/session/stop")
    def session_stop():
        """세션을 중지한다.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return _call(svc.stop_session)

    @app.post("/api/session/skip")
    def session_skip():
        """현재 목표를 건너뛴다.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return _call(svc.skip)

    @app.post("/api/session/capture")
    def session_capture():
        """지금 프레임을 강제로 저장한다.

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return _call(svc.force_capture)

    @app.post("/api/calibrate")
    def calibrate():
        """지금까지 찍은 사진으로 캘리브레이션을 시작한다 (백그라운드).

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return _call(svc.calibrate_now)

    @app.get("/api/session/images/{name}")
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

    @app.websocket("/ws/status")
    async def ws_status(ws: WebSocket):
        """WebSocket 으로 세션 상태를 0.25초마다 보낸다.
        svc.status() 는 서비스 잠금을 기다릴 수 있으므로(촬영 저장, 카메라 연결 중) 별도 스레드에서 불러서
        서버 전체(영상 스트림, 다른 요청)가 멈추지 않게 한다.

        인자:
            ws: WebSocket 연결.
        """
        await status_stream(ws, svc.status)

    # ------------------------------------------------------------------ 프로파일 (조회 + 활성 선택)
    @app.get("/api/profiles")
    def profiles():
        """프로파일 목록과 내용 (조회 전용).

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return svc.profiles()

    @app.post("/api/profiles/active")
    def set_profile(body: NameBody):
        """사용할 프로파일을 고른다 (값 수정은 불가).

        인자:
            body: 요청 본문 (JSON).

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        with mode_lock:
            return _call(svc.set_active_profile, body.name, force=body.force)

    # ------------------------------------------------------------------ 결과 (조회 전용)
    @app.get("/api/results")
    def results():
        """결과 버전 목록 (조회 전용).

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return svc.results()

    @app.get("/api/results/{serial}/{version}")
    def result_detail(serial: str, version: str):
        """결과 한 버전의 상세 (K, 왜곡 계수, 리포트, 무결성).

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return _call(svc.result_detail, serial, version)

    @app.post("/api/results/{serial}/{version}/activate")
    def result_activate(serial: str, version: str):
        """이 결과 버전을 '사용할 버전'으로 지정한다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').

        반환:
            JSON 응답 (CalibService 메서드의 반환값).
        """
        return _call(svc.activate_result, serial, version)

    @app.get("/api/results/{serial}/{version}/files/{name}")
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

    @app.get("/api/results/{serial}/{version}/download.zip")
    def result_zip(serial: str, version: str):
        """결과 폴더 전체를 zip 으로 내려받는다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').

        반환:
            zip 파일.
        """
        return result_zip_response(_call(svc.result_path, serial, version), f"{serial}_{version}")

    @app.get("/api/results/{serial}/{version}/undistort.jpg")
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

    @app.get("/api/results/{serial}/{version}/undistort.mjpg")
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

    return app


def run(host: str = "0.0.0.0", port: int = 8000, **service_kwargs) -> None:
    """uvicorn 으로 웹 서버를 실행한다 (Ctrl+C 로 종료).

    인자:
        host: 열 주소 ('0.0.0.0' = 모든 네트워크, '127.0.0.1' = 이 PC 만).
        port: 포트 번호.
        **service_kwargs: CalibService 생성자로 넘길 인자 (fake, stream_width, jpeg_quality, auto_connect 등).

    사용 예:
        run(port=8000, fake=True)
    """
    import uvicorn
    app = create_app(**service_kwargs)
    log.info("웹 서버: http://%s:%d", host, port)
    uvicorn.run(app, host=host, port=port, log_level="info")
