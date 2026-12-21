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
    """서비스 예외를 사용자에게 보여줄 HTTP 상태와 문구로 변환한다."""
    try:
        return fn(*args, **kwargs)
    except (ConfirmRequired, ConflictError) as e:
        raise HTTPException(409, str(e)) from e
    except ServiceError as e:
        raise HTTPException(400, str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(404, f"없음: {e}") from e


def jpeg_response(jpeg: bytes | None) -> Response:
    """최신 JPEG를 캐시 없이 전달한다."""
    if jpeg is None:
        raise HTTPException(503, "아직 프레임이 없습니다.")
    return Response(jpeg, media_type="image/jpeg", headers=NO_STORE)


def mjpeg_response(request: Request, get_frame, max_frames: int = 0,
                   *, blocking: bool = False) -> StreamingResponse:
    """새 번호의 JPEG만 multipart로 보낸다."""
    async def generate():
        """브라우저 연결이 살아 있는 동안 새 프레임을 기다린다."""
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
    """서비스 잠금 대기가 이벤트 루프를 막지 않도록 스레드에서 상태를 읽는다."""
    await ws.accept()
    try:
        while True:
            await ws.send_json(await asyncio.to_thread(get_status))
            await asyncio.sleep(0.25)
    except (WebSocketDisconnect, RuntimeError):
        pass


def result_file_response(path: Path, name: str, label: str) -> FileResponse:
    """결과 버전에 직접 들어 있는 일반 파일 하나를 내려보낸다."""
    files = {p.name: p for p in path.iterdir() if p.is_file() and not p.is_symlink()}
    if name not in files:
        raise HTTPException(404, f"파일이 없습니다: {name}")
    return FileResponse(files[name], filename=f"{label}_{name}")


def result_zip_response(path: Path, label: str) -> Response:
    """결과 버전의 일반 파일들을 ZIP으로 묶어 내려보낸다."""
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
