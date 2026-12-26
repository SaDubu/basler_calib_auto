"""모노와 스테레오 API가 공유하는 영상·결과 응답."""
import asyncio
import io
import logging
import zipfile
from pathlib import Path
from urllib.parse import quote

from fastapi import HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse

from .service import ConfirmRequired, ConflictError, ServiceError

log = logging.getLogger(__name__)
NO_STORE = {"Cache-Control": "no-store"}
BOUNDARY = "frame"


def call_service(fn, *args, **kwargs):
    """서비스 예외를 사용자에게 보여줄 HTTP 상태와 문구로 변환한다.

    인자:
        fn: 부를 서비스 함수.
        args: fn 에 순서대로 넘길 값.
        kwargs: fn 에 이름으로 넘길 값.

    반환:
        fn 의 반환값. 확인 필요·저장 충돌은 409, 서비스 오류는 400, 없는 파일은 404 로 바꿔 낸다.
    """
    try:
        return fn(*args, **kwargs)
    except (ConfirmRequired, ConflictError) as e:
        raise HTTPException(409, str(e)) from e
    except ServiceError as e:
        raise HTTPException(400, str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(404, f"없음: {e}") from e


def jpeg_response(jpeg: bytes | None) -> Response:
    """최신 JPEG를 캐시 없이 전달한다.

    인자:
        jpeg: JPEG 바이트. None 이면 503 을 낸다.

    반환:
        캐시를 막은 image/jpeg 응답.
    """
    if jpeg is None:
        raise HTTPException(503, "아직 프레임이 없습니다.")
    return Response(jpeg, media_type="image/jpeg", headers=NO_STORE)


def mjpeg_response(request: Request, get_frame, max_frames: int = 0,
                   *, blocking: bool = False) -> StreamingResponse:
    """새 번호의 JPEG만 multipart로 보낸다.

    인자:
        request: 브라우저 요청 (연결이 끊겼는지 확인용).
        get_frame: 마지막 화면 번호를 받아 (화면 번호, JPEG 또는 None) 을 주는 함수.
        max_frames: 보낼 최대 장 수 (0 = 끊을 때까지 계속).
        blocking: True 면 get_frame 이 기다리는 함수이므로 별도 스레드에서 부른다.

    반환:
        MJPEG (multipart/x-mixed-replace) 스트리밍 응답.
    """
    async def generate():
        """브라우저 연결이 살아 있는 동안 새 프레임을 기다린다.

        반환:
            경계선과 헤더를 붙인 JPEG 한 장씩 (bytes)을 내놓는 비동기 생성기.
        """
        last_id, sent = -1, 0
        while not await request.is_disconnected():
            try:
                if blocking:
                    frame_id, jpeg = await asyncio.to_thread(get_frame, last_id)
                else:
                    frame_id, jpeg = get_frame(last_id)
            except Exception as e:
                log.warning("영상 스트림 중단: %s", e)
                break
            if jpeg is None or frame_id == last_id:
                await asyncio.sleep(0.02)
                continue
            last_id = frame_id
            headers = [f"--{BOUNDARY}", "Content-Type: image/jpeg", f"Content-Length: {len(jpeg)}", "", ""]
            yield "\r\n".join(headers).encode() + jpeg + b"\r\n"
            sent += 1
            if max_frames > 0 and sent >= max_frames:
                break
    return StreamingResponse(generate(), media_type=f"multipart/x-mixed-replace; boundary={BOUNDARY}",
                             headers=NO_STORE)


async def status_stream(ws: WebSocket, get_status) -> None:
    """서비스 잠금 대기가 이벤트 루프를 막지 않도록 스레드에서 상태를 읽는다.

    인자:
        ws: 브라우저의 WebSocket 연결. 끊길 때까지 0.25초마다 보낸다.
        get_status: 인자 없이 상태 dict 를 돌려주는 함수.
    """
    await ws.accept()
    try:
        while True:
            await ws.send_json(await asyncio.to_thread(get_status))
            await asyncio.sleep(0.25)
    except (WebSocketDisconnect, RuntimeError):
        pass


def result_file_response(path: Path, name: str, label: str) -> FileResponse:
    """결과 버전에 직접 들어 있는 일반 파일 하나를 내려보낸다.

    인자:
        path: 결과 버전 폴더.
        name: 받을 파일 이름.
        label: 다운로드 파일 이름 앞에 붙일 글자 (예: <리그>_<버전>).

    반환:
        파일 다운로드 응답. 폴더에 없는 이름이면 404.
    """
    files = {p.name: p for p in path.iterdir() if p.is_file() and not p.is_symlink()}
    if name not in files:
        raise HTTPException(404, f"파일이 없습니다: {name}")
    return FileResponse(files[name], filename=f"{label}_{name}")


def result_zip_response(path: Path, label: str) -> Response:
    """결과 버전의 일반 파일들을 ZIP으로 묶어 내려보낸다.

    인자:
        path: 결과 버전 폴더.
        label: ZIP 이름과 그 안의 폴더 이름에 쓸 글자 (예: <리그>_<버전>).

    반환:
        calib_<label>.zip 다운로드 응답.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(path.iterdir()):
            if file.is_file() and not file.is_symlink():
                archive.write(file, f"{label}/{file.name}")
    filename = f"calib_{label}.zip"
    if filename.isascii():
        disposition = f'attachment; filename="{filename}"'
    else:
        disposition = "attachment; filename*=UTF-8" + "'" * 2 + quote(filename, safe="")
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": disposition})
