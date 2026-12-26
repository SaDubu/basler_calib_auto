"""스테레오 촬영과 읽기 전용 결과 API를 등록한다."""
import asyncio

import cv2
from fastapi import APIRouter, HTTPException, Request, WebSocket
from fastapi.responses import Response
from pydantic import BaseModel

from .stereo_draw import side_by_side
from .web_responses import (call_service, jpeg_response, mjpeg_response, result_file_response,
                            result_zip_response, status_stream)


class RigBody(BaseModel):
    """연결할 리그와 모노 연결 전환 확인 여부."""
    rig: str
    force: bool = False


class ForceBody(BaseModel):
    """계산하지 않은 촬영을 남긴 채 장치를 바꾸는지 확인한다."""
    force: bool = False


class StereoStartBody(BaseModel):
    """모노 결과 버전, 이번 촬영의 작업 거리 범위(mm), 이전 세션 교체 확인 여부를 지정한다."""
    left_result: str | None = None
    right_result: str | None = None
    near_mm: float | None = None   # 가까운 작업 거리 (mm). far_mm 와 함께. 없으면 리그 설정 범위
    far_mm: float | None = None    # 먼 작업 거리 (mm)
    force: bool = False            # True 면 중지·완료된 이전 세션을 확인 없이 바꿈


class RecaptureBody(BaseModel):
    """결과에서 다시 찍을 쌍 이름들과 이전 세션 교체 확인 여부."""
    names: list[str]
    force: bool = False


class RawPairBody(BaseModel):
    """원본 쌍 저장 요청: 장면 이름, 패턴 상태, 종류, 메모와 선택 정보."""
    scene_id: str
    pattern_state: str = "on"            # on / off
    kind: str = "scene"                  # scene / empty_table
    notes: str = ""
    working_distance_mm: float | None = None
    target_ids: list[str] = []
    projector_id: str | None = None
    empty_table_id: str | None = None


def stereo_router(stereo, arbiter) -> APIRouter:
    """웹 요청을 스테레오 서비스로 보내고 장치 점유 전환을 직렬화한다.

    인자:
        stereo: StereoService.
        arbiter: 모드 전환 관리자 (ModeArbiter). 다른 모드(모노·멀티 뷰)가 카메라를 쥐고 있으면 확인 후 놓게 한다.

    반환:
        APIRouter.
    """
    router = APIRouter()
    mode_lock = arbiter.lock

    @router.get("/api/stereo/rigs")
    def rigs():
        """리그 목록과 기본 리그를 반환한다.

        반환:
            {rigs: [리그 정보], default: 기본 리그 이름, fake: 연습 모드 여부}.
        """
        return stereo.rigs()

    @router.post("/api/stereo/connect")
    def connect(body: RigBody):
        """모노 카메라를 쓰고 있으면 확인 뒤 해제하고 스테레오 리그를 연결한다.

        인자:
            body: 연결할 리그 이름과 모노 연결 전환 확인 여부 (RigBody).

        반환:
            연결한 뒤의 스테레오 상태 (dict). 확인이 필요하면 409, 연결 실패는 400.
        """
        def switch():
            """다른 연결을 해제하기 전에 리그 설정이 유효한지 확인한다.

            반환:
                연결한 뒤의 스테레오 상태 (dict).
            """
            profile = stereo.rig_config(body.rig)
            arbiter.release_others("stereo", body.force)
            return stereo.connect(profile, force=body.force)

        with mode_lock:
            return call_service(switch)

    @router.post("/api/stereo/disconnect")
    def disconnect(body: ForceBody | None = None):
        """리그를 닫고 자동 재연결을 취소한다.

        인자:
            body: 남은 촬영을 버려도 되는지 확인 여부 (ForceBody). 없으면 force=False.

        반환:
            끊은 뒤의 스테레오 상태 (dict). 계산하지 않은 촬영이 남아 있으면 409.
        """
        with mode_lock:
            return call_service(stereo.disconnect, force=bool(body and body.force))

    @router.get("/api/stereo/frame.jpg")
    def frame():
        """좌우 화면을 합친 최신 JPEG 한 장을 반환한다.

        반환:
            JPEG 응답. 아직 화면이 없으면 503.
        """
        return jpeg_response(stereo.pub.latest_jpeg()[1])

    @router.get("/api/stereo/stream.mjpg")
    async def stream(request: Request, max_frames: int = 0):
        """좌우 화면을 합친 MJPEG 스트림을 반환한다.

        인자:
            request: 브라우저 요청 (연결이 끊겼는지 확인용).
            max_frames: 보낼 최대 장 수 (0 = 끊을 때까지 계속).

        반환:
            MJPEG 스트리밍 응답.
        """
        return mjpeg_response(request, lambda _: stereo.pub.latest_jpeg(), max_frames)

    @router.get("/api/stereo/session/status")
    def session_status():
        """현재 연결·촬영·계산 상태를 반환한다.

        반환:
            리그, 세션, 판정, 마지막 계산 결과를 담은 상태 (dict).
        """
        return stereo.status()

    @router.post("/api/stereo/session/start")
    def start(body: StereoStartBody | None = None):
        """선택한 모노 결과와 작업 거리로 스테레오 촬영을 시작한다. 이전 세션이 남아 있으면 409 로 확인을 요구한다.

        인자:
            body: 모노 결과 버전, 작업 거리 범위, 이전 세션 교체 확인 (StereoStartBody). 없으면 모두 기본값.

        반환:
            촬영을 시작한 뒤의 스테레오 상태 (dict).
        """
        args = body or StereoStartBody()
        with mode_lock:
            return call_service(stereo.start_session, args.left_result, args.right_result,
                                args.near_mm, args.far_mm, args.force)

    @router.post("/api/stereo/session/stop")
    def stop():
        """자동 촬영을 중단한다.

        반환:
            중단한 뒤의 스테레오 상태 (dict). 촬영 중이 아니면 400.
        """
        return call_service(stereo.stop_session)

    @router.post("/api/stereo/session/skip")
    def skip():
        """다음 가이드 목표로 이동한다.

        반환:
            다음 목표로 넘어간 뒤의 스테레오 상태 (dict). 촬영 중이 아니면 400.
        """
        return call_service(stereo.skip)

    @router.post("/api/stereo/session/capture")
    def capture():
        """현재 영상 쌍을 수동으로 저장한다.

        반환:
            저장한 뒤의 스테레오 상태 (dict). 보드를 검출하지 못하면 400.
        """
        return call_service(stereo.force_capture)

    @router.post("/api/stereo/calibrate")
    def calibrate():
        """촬영 사진으로 백그라운드 계산을 시작한다.

        반환:
            계산을 예약한 직후의 스테레오 상태 (dict). 쌍이 부족하면 400.
        """
        return call_service(stereo.calibrate_now)

    @router.get("/api/stereo/session/images/{name}")
    def session_images(name: str, w: int = 480):
        """현재 세션의 촬영 쌍을 축소 JPEG로 반환한다.

        인자:
            name: 촬영 쌍 이름 (상태의 captures 에 있는 것).
            w: 좌우를 합친 가로 크기 (px, 100~2000).

        반환:
            왼쪽|오른쪽으로 붙인 JPEG 응답. 없거나 읽을 수 없으면 404.
        """
        paths = call_service(stereo.session_images, name)
        images = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths]
        if any(img is None for img in images):
            raise HTTPException(404, "촬영 이미지를 읽을 수 없습니다.")
        vis = side_by_side(*images, max(100, min(w, 2000, images[0].shape[1] * 2)))
        ok, jpeg = cv2.imencode(".jpg", vis)
        return jpeg_response(jpeg.tobytes() if ok else None)

    @router.post("/api/stereo/pairs/capture")
    def capture_raw_pair(body: RawPairBody):
        """체커보드 없이 지금의 동기 쌍을 원본 그대로 저장한다 (촬영 세션 상태와 무관).

        인자:
            body: 장면 이름, 패턴 상태, 종류, 메모, 작업 거리 등 (RawPairBody).

        반환:
            {saved: 저장한 쌍의 정보, pairs: 최근 쌍 목록}. 저장할 수 없으면 400.
        """
        return call_service(stereo.capture_raw, body.scene_id, body.pattern_state, body.kind, body.notes,
                            body.working_distance_mm, body.target_ids, body.projector_id, body.empty_table_id)

    @router.get("/api/stereo/pairs")
    def raw_pairs(limit: int = 60):
        """저장된 원본 쌍 목록을 반환한다.

        인자:
            limit: 최대 개수 (1~500).

        반환:
            {root: 저장 폴더, items: 원본 쌍 목록}.
        """
        return stereo.raw_pairs(max(1, min(limit, 500)))

    @router.get("/api/stereo/pairs/{kind}/{scene_id}/{name}")
    def raw_pair_image(kind: str, scene_id: str, name: str, w: int = 480):
        """저장된 원본 파일 하나를 축소 JPEG 미리보기로 반환한다 (원본 파일은 바뀌지 않음).

        인자:
            kind: 종류 (scene / empty_table).
            scene_id: 장면 이름.
            name: 이미지 파일 이름.
            w: 줄일 가로 크기 (px, 100~2000). 원본이 더 작으면 그대로 보낸다.

        반환:
            JPEG 응답. 없거나 읽을 수 없으면 404.
        """
        path = call_service(stereo.raw_pair_file, kind, scene_id, name)
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(404, "이미지를 읽을 수 없습니다.")
        scale = max(100, min(w, 2000)) / img.shape[1]
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", img)
        return jpeg_response(jpeg.tobytes() if ok else None)

    @router.websocket("/ws/stereo/status")
    async def ws_status(ws: WebSocket):
        """정기적으로 스테레오 상태를 전송한다.

        인자:
            ws: 브라우저의 WebSocket 연결. 0.25초마다 상태 JSON 을 받는다.
        """
        await status_stream(ws, stereo.status)

    @router.get("/api/stereo/results")
    def results():
        """저장된 리그 결과 목록을 반환한다.

        반환:
            결과 버전마다 리그 이름, 버전, 합격 여부, 무결성을 담은 목록 (최신순).
        """
        return stereo.results()

    @router.get("/api/stereo/results/{rig}/{version}")
    def result_detail(rig: str, version: str):
        """저장한 행렬, 지표와 무결성 검사 상태를 반환한다.

        인자:
            rig: 리그 이름.
            version: 결과 버전 (날짜_시간).

        반환:
            행렬, 검증 지표, 파일 목록, 무결성 여부 (dict). 없는 버전이면 404.
        """
        return call_service(stereo.result_detail, rig, version)

    @router.get("/api/stereo/results/{rig}/{version}/files/{name}")
    def result_file(rig: str, version: str, name: str):
        """결과 파일 하나를 다운로드한다.

        인자:
            rig: 리그 이름.
            version: 결과 버전 (날짜_시간).
            name: 받을 파일 이름 (예: stereo.yaml).

        반환:
            파일 다운로드 응답. 없는 버전이나 파일이면 404.
        """
        path = call_service(stereo.result_path, rig, version)
        return result_file_response(path, name, f"{rig}_{version}")

    @router.get("/api/stereo/results/{rig}/{version}/images")
    def result_images(rig: str, version: str):
        """이 결과를 계산할 때 쓴 사진 쌍 목록 (사용, 검증용, 이상치로 빠진 쌍, 조회 전용).

        인자:
            rig: 리그 이름.
            version: 결과 버전 (날짜_시간).

        반환:
            {folder, folder_found, items: [쌍 이름, 상태, 오차, 사진이 남아 있는지]}. 없는 버전이면 404.
        """
        from .result_images import stereo_images
        return stereo_images(call_service(stereo.result_path, rig, version))

    @router.get("/api/stereo/results/{rig}/{version}/images/{name}")
    def result_image(rig: str, version: str, name: str, w: int = 480):
        """결과에 쓴 사진 쌍 하나를 왼쪽|오른쪽 나란히 붙인 축소 JPEG (report.json 에 적힌 이름만 허용).

        인자:
            rig: 리그 이름.
            version: 결과 버전 (날짜_시간).
            name: 사진 쌍 이름.
            w: 가로 크기 (px).

        반환:
            JPEG 응답. 없으면 404.
        """
        from .result_images import stereo_image_jpeg
        path = call_service(stereo.result_path, rig, version)
        return Response(call_service(stereo_image_jpeg, path, name, w), media_type="image/jpeg")

    @router.post("/api/stereo/results/{rig}/{version}/recapture")
    def result_recapture(rig: str, version: str, body: RecaptureBody):
        """이 결과에서 고른 쌍만 다시 찍는 촬영을 시작한다 (나머지 쌍은 그대로 쓰고, 다 찍으면 새 버전으로 저장).

        인자:
            rig: 리그 이름.
            version: 결과 버전 (날짜_시간).
            body: 다시 찍을 쌍 이름들과 이전 세션 교체 확인 여부 (RecaptureBody).

        반환:
            다시 찍기를 시작한 뒤의 스테레오 상태 (dict).
        """
        with mode_lock:
            return call_service(stereo.start_recapture, rig, version, body.names, body.force)

    @router.get("/api/stereo/results/{rig}/{version}/download.zip")
    def result_zip(rig: str, version: str):
        """저장된 버전을 ZIP으로 다운로드한다.

        인자:
            rig: 리그 이름.
            version: 결과 버전 (날짜_시간).

        반환:
            ZIP 다운로드 응답 (calib_<리그>_<버전>.zip). 없는 버전이면 404.
        """
        path = call_service(stereo.result_path, rig, version)
        return result_zip_response(path, f"{rig}_{version}")

    @router.get("/api/stereo/results/{rig}/{version}/rectify.mjpg")
    async def rectify_stream(request: Request, rig: str, version: str, w: int = 1100, max_frames: int = 0):
        """선택한 결과를 현재 리그 영상에 적용한 실시간 정렬 화면을 반환한다.

        인자:
            request: 브라우저 요청 (연결이 끊겼는지 확인용).
            rig: 리그 이름.
            version: 적용할 결과 버전 (날짜_시간).
            w: 좌우를 합친 가로 크기 (px, 200~2400).
            max_frames: 보낼 최대 장 수 (0 = 끊을 때까지 계속).

        반환:
            MJPEG 스트리밍 응답. 리그가 연결되지 않았거나 시리얼·해상도가 다르면 400.
        """
        reader = await asyncio.to_thread(call_service, stereo.rectify_preview, rig, version, max(200, min(w, 2400)))
        return mjpeg_response(request, reader, max_frames, blocking=True)

    return router
