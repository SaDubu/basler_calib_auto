"""FastAPI 웹 서버.

    python -m app.cli serve              # 실제 카메라 검색 + 임시 카메라 목록
    python -m app.cli serve --fake       # pylon 검색 없이 임시 카메라만 (카메라 없는 PC/서버)
    브라우저: http://<PC IP>:8000

카메라는 이 서버 프로세스 하나만 연다. 여러 브라우저가 같은 영상을 공유한다.
캘리브레이션 결과는 조회만 가능하다 (수정/삭제 API 없음, PLAN.md 5.5).
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from core import PROJECT_ROOT, load_app_config
from .annotate_routes import annotate_router
from .annotate_service import DEFAULT_DATASET_DIR, AnnotationService
from .auth import Auth, AuthMiddleware, UserStore
from .auth_routes import auth_router
from .device_modes import ModeArbiter
from .model_originals import ModelOriginals
from .model_repository import ModelRepository
from .model_routes import model_router
from .modeling_routes import modeling_router
from .modeling_service import ModelingService, modeling_from_config
from .modules import ServerModules
from .mono_routes import mono_router
from .multiview_routes import multiview_router
from .multiview_service import MultiViewService
from .service import CalibService
from .settings_routes import settings_router
from .settings_service import SettingsService
from .stereo_routes import stereo_router
from .stereo_service import StereoService

log = logging.getLogger(__name__)
WEB_DIR = PROJECT_ROOT / "web"
DEFAULT_MODELS_ROOT = "../MAVS/outputs"  # MAVS 결과 폴더 (app.yaml 에 models.root 가 없을 때)


def create_app(service: CalibService | None = None, manage_service: bool = True,
               stereo_service: StereoService | None = None, multiview_service: MultiViewService | None = None,
               annotation_service: AnnotationService | None = None, auth: Auth | None = None,
               model_repository: ModelRepository | None = None, modeling_service: ModelingService | None = None,
               **service_kwargs) -> FastAPI:
    """FastAPI 앱을 만들고 모든 API 경로를 등록한다. 서비스(CalibService)는 하나만 만들어 모든 요청이 공유한다.
    manage_service=True 면 등록한 모듈(모노·스테레오·멀티 뷰·MAVS)을 서버와 함께 시작하고 정리한다.

    인자:
        service: 이미 만든 서비스 (테스트용). None 이면 service_kwargs 로 새로 만든다.
        manage_service: True 면 서버 시작/종료 때 모든 모듈을 시작하고 정리한다.
        stereo_service: 이미 만든 스테레오 서비스 (선택).
        multiview_service: 이미 만든 멀티 뷰 서비스 (선택).
        annotation_service: 이미 만든 라벨링 서비스 (선택). None 이면 app.yaml annotation 설정으로 만든다.
        auth: 이미 만든 로그인 객체 (선택). None 이면 app.yaml auth.enabled 와 data/users.json 으로 만든다.
        model_repository: 이미 만든 3D 모델 저장소 (선택). None 이면 app.yaml models.root 폴더를 본다.
        modeling_service: 이미 만든 MAVS 모델링 서비스 (선택). None 이면 app.yaml modeling 설정으로 만든다.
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
    multi = multiview_service or MultiViewService(fake=svc.fake, config_dir=svc.config_dir,
                                                  board_name=svc.board_name, jpeg_quality=svc.pub.jpeg_quality)
    # 카메라는 한 곳에서만 열 수 있으므로 모노·스테레오·멀티 뷰 사이 전환을 한 곳에서 관리한다
    arbiter = ModeArbiter()
    arbiter.register("mono", "모노 카메라", svc.owns_camera, svc.disconnect)
    arbiter.register("stereo", "스테레오 리그", stereo.owns_rig, stereo.disconnect)
    arbiter.register("multi", "멀티 뷰", multi.owns_devices, multi.disconnect)

    # 라벨링 데이터셋: 멀티 뷰 '데이터셋에 저장' 이 여기로 사진을 넣는다
    app_cfg = load_app_config(svc.config_dir)
    # 로그인 (기본은 꺼짐 → 모두 'local' 관리자로 동작)
    if auth is None:
        enabled = bool((app_cfg.get("auth") or {}).get("enabled", False))
        auth = Auth(UserStore(svc.data_root / "users.json"), svc.data_root / ".auth_secret", enabled=enabled)
    if annotation_service is None:
        ann_cfg = app_cfg.get("annotation") or {}
        ds_dir = svc.data_root / (ann_cfg.get("dataset_dir") or DEFAULT_DATASET_DIR)  # 절대 경로면 그대로
        # 사람 구분 규칙(작업자 지정, 자기 작업 승인 금지, 1차·2차 분리)은 로그인을 켰을 때만 의미가 있다
        enforce = auth.enabled and bool(ann_cfg.get("separate_people", True))
        annotation_service = AnnotationService(config_dir=svc.config_dir, dataset_dir=ds_dir, enforce_people=enforce,
                                               user_names=lambda: [u["name"] for u in auth.store.list()])
    if model_repository is None:
        models_root = (app_cfg.get("models") or {}).get("root") or DEFAULT_MODELS_ROOT
        model_repository = ModelRepository(PROJECT_ROOT / models_root)  # 절대 경로면 그대로
    if modeling_service is None:
        modeling_service = modeling_from_config(app_cfg.get("modeling") or {}, PROJECT_ROOT,
                                                stereo.pairs_root / "sessions", model_repository.root)
    multi.image_sink = annotation_service.add_image
    multi.calibration_lookup = svc.results_repo.active

    # 서버와 함께 켜고 끄는 모듈. 새 기능은 여기에 등록하고 아래에서 라우터를 붙인다
    modules = ServerModules()
    if manage_service:
        modules.register("mono", svc)
        modules.register("stereo", stereo)
        modules.register("multi", multi)
        modules.register("mavs", modeling_service)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        """서버 시작 시 등록한 모듈(카메라·처리 스레드·MAVS 예열)을 시작하고, 종료 시 정리한다.

        인자:
            app: FastAPI 앱.

        반환:
            시작 준비가 끝난 뒤 값 없이 한 번 넘긴다 (yield). 서버가 끝나면 이어서 정리한다.
        """
        try:
            modules.start_all()
            yield
        finally:
            modules.stop_all()

    app = FastAPI(title="basler_calib_auto", lifespan=lifespan)
    app.include_router(mono_router(svc, arbiter))
    app.include_router(settings_router(SettingsService(svc, stereo, multi), arbiter))
    app.include_router(stereo_router(stereo, arbiter))
    app.include_router(multiview_router(multi, arbiter))
    app.include_router(auth_router(auth))
    app.include_router(annotate_router(annotation_service))
    app.include_router(model_router(model_repository, ModelOriginals(model_repository, modeling_service.scenes)))
    app.include_router(modeling_router(modeling_service))
    app.state.modules = modules
    app.state.service = svc
    app.state.multiview = multi
    app.state.annotation = annotation_service
    app.state.auth = auth
    app.state.modeling = modeling_service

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

    # 가장 바깥에서 로그인 확인 (HTTP·WebSocket 모두). 로그인을 껐으면 모두 통과한다
    app.add_middleware(AuthMiddleware, auth=auth)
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
