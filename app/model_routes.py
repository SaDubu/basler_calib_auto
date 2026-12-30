"""3D 모델 API (/api/models/*). 조회 전용이며 모델 ID 는 '<폴더>/<폴더>' 처럼 '/' 를 포함할 수 있다."""
from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import FileResponse

from .model_originals import ModelOriginals
from .model_repository import ModelRepository
from .result_images import image_jpeg
from .web_responses import NO_STORE, call_service, jpeg_response


def model_router(repo: ModelRepository, originals: ModelOriginals) -> APIRouter:
    """3D 모델 API 경로를 만든다.

    인자:
        repo: ModelRepository.
        originals: ModelOriginals (모델을 만든 원본 사진).

    반환:
        APIRouter.
    """
    router = APIRouter(prefix="/api/models")

    @router.get("")
    def models():
        """내보낸 모델 목록.

        반환:
            {"root": 찾아본 폴더, "root_exists": 폴더가 있는지, "items": 목록}.
        """
        return {"root": str(repo.root), "root_exists": repo.root.is_dir(), "items": call_service(repo.list)}

    @router.get("/{model_id:path}/files/{name}")
    def model_file(model_id: str, name: str):
        """모델 파일 하나 (GLB / STL / STEP).

        인자:
            model_id: 모델 ID.
            name: scene.json 에 적힌 파일 이름.

        반환:
            파일 다운로드 응답. 목록에 없는 이름이면 404.
        """
        file = call_service(repo.file, model_id, name)
        return FileResponse(file.path, filename=file.download_name, media_type=file.media_type, headers=NO_STORE)

    @router.get("/{model_id:path}/originals")
    def model_originals(model_id: str):
        """모델을 만든 원본 장면과 좌우 사진 이름.

        인자:
            model_id: 모델 ID.

        반환:
            ModelOriginals.info(). 사진이 없으면 images 가 비고 reason 에 이유가 있다. 없는 모델은 404.
        """
        return call_service(originals.info, model_id)

    @router.get("/{model_id:path}/originals/{side}")
    def model_original(model_id: str, side: str, w: int = 0):
        """원본 사진 한 장.

        인자:
            model_id: 모델 ID.
            side: left / right.
            w: 줄일 가로 크기 (px). 0 이면 원본 파일을 그대로 내려보낸다.

        반환:
            축소 JPEG 또는 원본 파일. 없으면 404.
        """
        path = call_service(originals.path, model_id, side)
        if w > 0:
            return jpeg_response(call_service(image_jpeg, path, w))
        return FileResponse(path, filename=f"{path.parent.name}_{path.name}", headers=NO_STORE)

    @router.get("/{model_id:path}")
    def model(model_id: str):
        """모델 하나의 물체·치수·파일 목록.

        인자:
            model_id: 모델 ID.

        반환:
            scene.json 내용 (id 포함). 없으면 404.
        """
        return call_service(repo.get, model_id)

    return router
