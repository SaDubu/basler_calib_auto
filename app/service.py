"""웹 서버용 캘리브레이션 서비스 (카메라 단독 점유 + 프레임 처리 스레드 + 아래 객체들의 조립).

    CameraHub           카메라 연결·자동 재연결     app/camera_hub.py
    SessionController   가이드 촬영 세션·계산·저장  app/session_controller.py
    AcquisitionControl  노출·게인·프레임 속도       app/acquisition.py
    ResultViewer        결과 조회·왜곡 보정 영상    app/mono_results.py
    draw_*              촬영 중이 아닐 때의 화면    app/mono_view.py

카메라는 이 서비스 하나만 연다 (core.open_camera). 여러 브라우저는 같은 프레임(JPEG)을 공유한다.
판정 로직은 calib.capture_policy.GuidedSession, 화면 그림은 app.guided.render 를 그대로 쓴다
(OpenCV 창 버전과 웹 버전이 같은 화면을 보여준다).

    svc = CalibService(fake=True)  # fake=True: 실제 카메라 검색 없이 임시 카메라 목록만
    svc.start()                 # (auto_connect 면 첫 카메라 연결) + 처리 스레드
    svc.devices()               # 카메라 목록 (실제 + app.yaml 의 임시 항목)
    svc.connect("placeholder:TEMP-0001")
    svc.start_session()         # 가이드 촬영 시작
    svc.status()                # 진행 상황 (웹 UI 용 dict)
    svc.stop()
"""
from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

from calib.repository import MonoResultRepository
from calib.guide import generate_targets
from core import (CONFIG_DIR, PROJECT_ROOT, BoardSpec, FakeCamera, ProfileError, discover_cameras, list_profiles,
                  load_app_config, load_board, load_calibration_config, load_profile)
from .acquisition import AcquisitionControl
from .camera_hub import RECONNECT_INTERVAL_S, CameraHub
from .delegation import Delegated
from .errors import ConfirmRequired, ConflictError, ServiceError
from .session_controller import (SESSION_CALIBRATING, SESSION_CAPTURING, SESSION_DONE, SESSION_IDLE, SESSION_STOPPED,
                                 SessionController)
from .guided import render
from .mono_results import ResultViewer
from .mono_view import draw_done_panel, draw_no_camera, draw_preview
from .streaming import FramePublisher

log = logging.getLogger(__name__)

# 세션 단계 이름과 오류 종류는 다른 모듈(스테레오 서비스, 라우터)이 여기서 가져다 쓰므로 그대로 내보낸다
__all__ = ["CalibService", "ServiceError", "ConfirmRequired", "ConflictError", "SESSION_IDLE", "SESSION_CAPTURING",
           "SESSION_CALIBRATING", "SESSION_DONE", "SESSION_STOPPED", "SessionController"]


class CalibService:
    """웹 서버의 중심 객체. 카메라를 단독으로 열고, 처리 스레드가 프레임마다 판정·화면 그리기·JPEG 인코딩을 하며,
    세션/캘리브레이션/결과/프로파일 기능을 메서드로 제공한다. 웹 API(server.py)는 이 메서드만 호출한다.
    """
    def __init__(self, fake: bool = False, profile_name: str | None = None,
                 board_name: str | None = None, data_root: str | Path | None = None,
                 config_dir: Path = CONFIG_DIR, stream_width: int = 1100, jpeg_quality: int = 80,
                 fake_speed: float = 0.35, auto_connect: bool = True):
        """설정(app.yaml, 프로파일, 보드, 기준값)을 읽고 상태 변수를 준비한다. 카메라는 start()/connect() 에서 연다.

        인자:
            fake: True 면 실제 카메라 검색 없이 임시(가짜) 카메라만 쓴다.
            profile_name: 처음 쓸 프로파일 이름. None 이면 app.yaml 의 active_camera.
            board_name: 보드 이름. None 이면 app.yaml 의 active_board.
            data_root: 캡처·결과 폴더. None 이면 app.yaml 의 data_dir.
            config_dir: 설정 폴더 경로 (기본: 프로젝트의 config/). 테스트에서는 복사본 폴더를 넘긴다.
            stream_width: 웹 영상 가로 크기 (px).
            jpeg_quality: 웹 영상 JPEG 품질 (1~100).
            fake_speed: 가상의 손 이동 속도 (SimulatedHand.speed).
            auto_connect: True 면 start() 때 목록의 첫 카메라에 연결.

        예외:
            ProfileError: 설정 파일 오류.
        """
        self.fake = fake                  # True: pylon 검색 안 함 (임시 카메라만)
        self.auto_connect = auto_connect  # start() 때 첫 카메라에 자동 연결할지
        self.config_dir = Path(config_dir)  # 설정 폴더
        app_cfg = load_app_config(self.config_dir)
        self.profile_name = profile_name or app_cfg.get("active_camera")  # 현재 카메라 프로파일 이름
        self.board_name = board_name or app_cfg.get("active_board")  # 현재 보드 이름
        self.data_root = Path(data_root) if data_root else PROJECT_ROOT / app_cfg.get("data_dir", "data")  # 캡처·결과 최상위 폴더
        self.results_root = self.data_root / "results"  # 결과 폴더 (data/results)
        self.results_repo = MonoResultRepository(self.results_root)  # 결과 저장소 (목록·경로·읽기·사용 버전)
        self.stream_width = stream_width  # 웹 영상 가로 크기 (px)
        self.pub: FramePublisher[np.ndarray] = FramePublisher(jpeg_quality)  # 화면 JPEG·원본 프레임 공개
        self.result_view = ResultViewer(self.results_repo, self.pub)  # 결과 조회·왜곡 보정 미리보기
        self.fake_speed = fake_speed  # 가상의 손 속도
        self.display_mirror = False  # True: 웹 영상을 좌우 반전해 보여줌 (저장 이미지·계산은 그대로)

        self.profile = load_profile(self.profile_name, self.config_dir)  # 현재 카메라 프로파일
        self.board = load_board(self.board_name, self.config_dir)  # 현재 보드 사양
        self.calib_cfg = load_calibration_config(self.config_dir)  # calibration.yaml 기준값

        self.hub = CameraHub(self.config_dir, lambda: RECONNECT_INTERVAL_S)  # 카메라 한 대 연결 관리 (열기·닫기·끊김·자동 재연결)

        self._lock = threading.RLock()        # 세션 상태 보호
        self._worker: threading.Thread | None = None  # 프레임 처리 스레드 (_run)
        self._stop = threading.Event()  # 처리 스레드 종료 신호

        self.sessions = SessionController(self)  # 가이드 촬영 세션 (시작·중지·다시 찍기·계산·저장)
        self.acquisition = AcquisitionControl(self)  # 촬영 설정 (노출·게인·프레임 속도)
        self._fake_idle_pose = None  # 세션이 없을 때 보드를 둘 자세

    # ================================================================== 안쪽 객체에 맡긴 것 (웹 API 와 다른 서비스가 쓰는 이름)
    # 가이드 촬영 세션의 상태 → SessionController (app/session_controller.py)
    session = Delegated("sessions")               # 현재(또는 마지막) GuidedSession 또는 None
    session_state = Delegated("sessions")         # 단계: idle / capturing / calibrating / done / stopped
    session_distance_mm = Delegated("sessions")   # 가이드 작업 거리 (mm 또는 None)
    session_started = Delegated("sessions")       # 세션 시작 시각 (ISO 문자열)
    session_recapture = Delegated("sessions")     # 골라서 다시 찍기 정보 또는 None
    last_state = Delegated("sessions")            # 마지막 프레임 판정 (FrameState)
    last_calibration = Delegated("sessions")      # 마지막 계산 요약 (rms, coverage, passed, saved ...)
    _fake_hand = Delegated("sessions")            # 임시 카메라 세션의 가상의 손
    # 가이드 촬영 세션의 동작 → SessionController. 모두 status() 결과를 돌려준다 (min_distance_mm, session_image 제외)
    start_session = Delegated("sessions")         # (distance_mm=None) 새 촬영 시작
    start_recapture = Delegated("sessions")       # (serial, version, names, distance_mm=None) 고른 사진만 다시 찍기
    stop_session = Delegated("sessions")          # () 촬영 중지
    set_guide_distance = Delegated("sessions")    # (distance_mm) 촬영 중 작업 거리 바꾸기
    skip = Delegated("sessions")                  # () 현재 목표 건너뛰기
    force_capture = Delegated("sessions")         # () 지금 프레임을 강제로 저장
    calibrate_now = Delegated("sessions")         # (wait=False) 지금까지 찍은 사진으로 계산
    min_distance_mm = Delegated("sessions")       # () 최소 작업 거리 (mm 또는 None)
    session_image = Delegated("sessions")         # (name) 세션 사진 파일 경로
    # 카메라 연결 → CameraHub (app/camera_hub.py)
    cam = Delegated("hub")                        # 열린 카메라 (Camera / FakeCamera) 또는 None
    device = Delegated("hub")                     # 연결된(또는 연결 시도한) 장치 dict 또는 None
    camera_error = Delegated("hub", "error")      # 마지막 연결 실패·끊김 이유 또는 None
    _cam_info = Delegated("hub", "info")          # 카메라 정보 캐시 (모델, 시리얼 등)
    _camera_settings = Delegated("hub", "settings")   # () 실제 적용된 설정값 (결과 파일에 기록)
    # 화면·프레임 제공 → FramePublisher (app/streaming.py)
    latest_jpeg = Delegated("pub")                # () → (프레임 번호, 최신 JPEG)
    wait_jpeg = Delegated("pub")                  # (after_id, timeout=2.0) 새 JPEG 를 기다린다
    latest_raw = Delegated("pub")                 # () → 최신 원본 프레임 또는 None
    _publish = Delegated("pub", "publish")        # (화면용 이미지, 원본) JPEG 로 바꿔 공개
    _set_banner = Delegated("pub", "set_banner")  # (한국어, 영어, 초) 화면 아래 안내 문구
    # 촬영 설정 → AcquisitionControl (app/acquisition.py)
    acquisition_status = Delegated("acquisition", "status")   # () 지금 값과 허용 범위
    try_acquisition = Delegated("acquisition", "try_values")  # (values) 카메라에만 적용
    save_acquisition = Delegated("acquisition", "save")       # (name, values) 프로파일 파일에도 저장
    # 결과 조회와 왜곡 보정 미리보기 → ResultViewer (app/mono_results.py)
    results = Delegated("result_view", "rows")                # () 결과 버전 목록
    result_path = Delegated("result_view", "path")            # (serial, version) 버전 폴더 경로
    result_detail = Delegated("result_view", "detail")        # (serial, version) 상세
    activate_result = Delegated("result_view", "activate")    # (serial, version) 사용할 버전으로 지정
    undistort_preview = Delegated("result_view")              # (serial, version, width=1100) 편 사진 한 장 (JPEG)
    check_undistort = Delegated("result_view")                # (serial, version) 펼 수 있는지 확인
    undistort_live = Delegated("result_view")                 # (serial, version, after_id, width=1100) 실시간 영상

    # ================================================================== 시작 / 종료
    def start(self) -> None:
        """auto_connect 면 목록의 첫 카메라에 연결하고, 처리 스레드(_run)를 시작한다."""
        if self.auto_connect:
            devs = self.devices()["devices"]
            if devs:
                self._open_camera(devs[0])
            else:
                self.camera_error = "연결할 카메라가 없습니다."
        self._stop.clear()
        self._worker = threading.Thread(target=self._run, name="calib-service", daemon=True)
        self._worker.start()

    def stop(self) -> None:
        """처리 스레드를 멈추고 카메라를 닫는다."""
        self._stop.set()
        if self._worker is not None:
            self._worker.join(timeout=5)
            self._worker = None
        self._close_camera()

    # ================================================================== 카메라 선택 / 연결
    def devices(self) -> dict:
        """카메라 목록: pylon 으로 찾은 실제 카메라 + app.yaml 의 임시 항목.

        반환:
            {devices: [장치 + connected 여부], pylon_error, connected: 연결된 장치 ID 또는 None}.
        """
        r = discover_cameras(include_pylon=not self.fake, config_dir=self.config_dir)
        cur = self.device["id"] if self.device and self.cam is not None else None
        for d in r["devices"]:
            d["connected"] = d["id"] == cur
        return {**r, "connected": cur}

    def connect(self, device_id: str, force: bool = False) -> dict:
        """목록의 장치 ID 로 카메라를 바꿔 연결한다 (촬영 중에는 불가).

        인자:
            device_id: 장치 ID (예: 'placeholder:TEMP-0001', 'pylon:24123456').
            force: True 면 계산하지 않은 중지 세션이 있어도 확인 없이 진행한다.

        반환:
            camera_status() 결과.

        예외:
            ServiceError: 촬영 중, 목록에 없음, 연결 실패. ConfirmRequired: 계산하지 않은 사진이 있는 중지 세션.

        사용 예:
            svc.connect('placeholder:TEMP-0002')
        """
        self._check_busy("카메라를 바꿀")
        # 카메라 검색(수 초 걸릴 수 있음)은 잠금 밖에서 한다 (그동안 상태 조회가 멈추지 않게)
        dev = next((d for d in self.devices()["devices"] if d["id"] == device_id), None)
        if dev is None:
            raise ServiceError(f"목록에 없는 카메라입니다: {device_id}")
        with self._lock:
            self._check_busy("카메라를 바꿀")
            self._confirm_discard(force)
            self._reset_session()
            self._close_camera()
            self._open_camera(dev)
            if self.cam is None:
                raise ServiceError(f"연결 실패: {self.camera_error}")
        return self.camera_status()

    def disconnect(self, force: bool = False) -> dict:
        """카메라 연결을 끊는다 (촬영 중에는 불가). 자동 재연결도 멈춘다.

        인자:
            force: True 면 계산하지 않은 중지 세션이 있어도 확인 없이 진행한다.

        반환:
            camera_status() 결과.

        예외:
            ServiceError: 촬영 중일 때. ConfirmRequired: 계산하지 않은 사진이 있는 중지 세션.
        """
        with self._lock:
            self._check_busy("연결을 끊을")
            self._confirm_discard(force)
            self._reset_session()
            self.hub.disconnect()
            self.pub.clear()
        return self.camera_status()

    def owns_camera(self) -> bool:
        """카메라 연결 또는 자동 재연결 예약이 남았는지 반환한다.

        반환:
            연결되어 있거나 재연결을 기다리면 True, 아니면 False.
        """
        with self._lock:
            return self.hub.owns()

    def reconnect(self) -> dict:
        """같은 카메라에 다시 연결 (케이블/전원 문제 해결 후).

        반환:
            camera_status() 결과.

        예외:
            ServiceError: 선택된 카메라가 없거나 연결 실패.
        """
        if self.device is None:
            raise ServiceError("선택된 카메라가 없습니다.")
        return self.connect(self.device["id"])

    def _check_busy(self, what: str) -> None:
        """촬영·계산 중이면 ServiceError.

        인자:
            what: 오류 문구에 넣을 동작 이름 (예: '카메라를 바꿀').

        예외:
            ServiceError: 촬영 중이거나 계산 중일 때.
        """
        if self.session_state in (SESSION_CAPTURING, SESSION_CALIBRATING):
            raise ServiceError(f"촬영 중에는 {what} 수 없습니다. 세션을 먼저 중지하세요.")

    def _confirm_discard(self, force: bool) -> None:
        """중지된 세션에 아직 계산하지 않은 사진이 있으면, force 가 아닐 때 사용자 확인을 요구한다.

        인자:
            force: True 면 확인 없이 통과.

        예외:
            ConfirmRequired: 확인이 필요할 때 (사진 폴더 경로를 함께 알려준다).
        """
        sess = self.session
        if force or sess is None or self.session_state != SESSION_STOPPED or not sess.captures:
            return
        raise ConfirmRequired(
            f"중지된 세션에 계산하지 않은 사진 {sess.n_captured}장이 있습니다. 계속하면 이 세션은 화면에서 닫힙니다 "
            f"(사진은 {sess.out_dir} 에 남아 있어 'python -m app.cli calibrate --images' 로 계산할 수 있습니다).")

    def _reset_session(self) -> None:
        """세션 관련 상태를 모두 비운다 (카메라/프로파일을 바꿀 때)."""
        self.sessions.reset()

    def _open_camera(self, dev: dict, profile=None) -> None:
        """CameraHub 로 카메라를 열고 스트림을 시작한다. 실패해도 예외를 내지 않고 camera_error 에 기록한다
        (카메라가 없어도 웹 서버와 결과 조회는 동작해야 하므로).

        인자:
            dev: 연결할 장치 dict.
            profile: 강제로 쓸 프로파일 (프로파일 선택 시). None 이면 장치에 맞는 것.
        """
        def prepare(cam, prof) -> None:
            """열기 직전: 서비스 프로파일을 바꾼다.

            인자:
                cam: 열 카메라 객체.
                prof: 적용할 프로파일.
            """
            self.profile, self.profile_name = prof, prof.name
            self._fake_idle_pose = None

        self.hub.open(dev, profile=profile, prepare=prepare, seed=None, pose_provider=self._fake_pose)

    def _close_camera(self) -> None:
        """카메라를 닫고 마지막 원본 프레임을 비운다."""
        self.hub.close()
        self.pub.clear()

    # ================================================================== 가짜 카메라 (시뮬레이션)
    def _fake_pose(self):
        """FakeCamera 용: 세션 중이면 가상의 손이 가이드를 따라가고, 아니면 화면 가운데에 보드를 둔다.

        반환:
            (rvec, tvec).
        """
        hand = self._fake_hand
        if hand is not None and self.session_state == SESSION_CAPTURING:
            return hand()
        if self._fake_idle_pose is None:
            K = self.profile.approx_camera_matrix()
            t = generate_targets(self.board, K, self.profile.image_size)[4]   # 가운데 정면
            self._fake_idle_pose = (np.asarray(t.rvec, float) + np.radians([6, -4, 2]),
                                    np.asarray(t.tvec, float))
        return self._fake_idle_pose

    # ================================================================== 처리 스레드
    def _run(self) -> None:
        """처리 스레드 본체: 새 프레임이 오면 _process 로 판정·그리기를 하고 _publish 로 JPEG 를 공개한다.
        카메라가 없으면 안내 화면을 0.5초마다 내보낸다. 프레임 속도(fps)도 여기서 잰다.
        """
        last_id = -1
        while not self._stop.is_set():
            cam = self.cam
            if cam is None:
                self._try_reconnect()
                self._publish(self._placeholder(), None)
                self._stop.wait(0.5)
                continue
            if getattr(cam, "stream_error", None):
                self._on_camera_lost(cam)
                continue
            try:
                fid, frame = cam.latest_frame()
            except Exception as e:  # pragma: no cover
                log.error("프레임 읽기 오류: %s", e)
                self._stop.wait(0.2)
                continue
            if frame is None or fid == last_id:
                self._stop.wait(0.005)
                continue
            last_id = fid
            try:
                vis = self._process(frame)
            except Exception:
                log.exception("프레임 처리 오류")
                vis = self._preview(frame, None)
            self.pub.tick()
            self._publish(vis, frame)

    def _on_camera_lost(self, cam) -> None:
        """스트림이 멈췄을 때 (케이블/PoE 전원 끊김): 카메라를 닫고 오류를 표시한 뒤 자동 재연결을 예약한다.
        촬영 세션은 그대로 두어서, 다시 연결되면 이어서 찍을 수 있다.

        인자:
            cam: 멈춘 카메라 객체.
        """
        log.error("카메라 스트림 중단: %s", cam.stream_error)
        with self._lock:
            if not self.hub.mark_lost(cam):     # 그 사이 다른 카메라로 바뀌었으면 무시
                return
            self.pub.clear()
        self._set_banner("카메라 연결이 끊겼습니다", "Camera disconnected", 5.0)

    def _try_reconnect(self) -> None:
        """끊긴 카메라에 RECONNECT_INTERVAL_S 간격으로 다시 연결을 시도한다 (사용자가 '연결 끊기' 했으면 하지 않음)."""
        if not self.hub.reconnect_due():
            return
        with self._lock:
            if self.cam is not None or not self.hub.auto_reconnect:
                return
            err = self.camera_error
            self._open_camera(self.device, profile=self.profile)
            if self.cam is None:
                self.camera_error = f"{err or ''} (재연결 실패: {self.camera_error})".strip()
                return
        log.info("카메라 다시 연결됨: %s", self.device.get("id"))
        self._set_banner("카메라 다시 연결됨", "Camera reconnected", 3.0)

    def _process(self, frame: np.ndarray) -> np.ndarray:
        """프레임 한 장 처리: 세션 중이면 GuidedSession.feed(판정+자동 촬영) 후 render 로 그리고,
        촬영이 끝났으면 자동 캘리브레이션을 시작한다. 세션이 없으면 _preview, 계산 중이면 안내만 그린다.

        인자:
            frame: 카메라 원본 프레임 (흑백 (H,W) 또는 컬러 (H,W,3) BGR uint8, 크기 = 센서 해상도).

        반환:
            화면용 BGR 이미지.
        """
        banner = self.pub.current_banner()
        if self.session_state == SESSION_CALIBRATING:
            # 계산 중에는 세션을 건드리지 않고 마지막 판정 화면에 안내만 띄운다
            st, sess = self.last_state, self.session
            if st is not None and sess is not None:
                return render(frame, st, sess, self.stream_width / frame.shape[1],
                              ("캘리브레이션 계산 중...", "Calibrating..."), show_keys=False,
                              mirror=self.display_mirror)
            return self._preview(frame, ("캘리브레이션 계산 중...", "Calibrating..."))
        with self._lock:
            sess = self.session
            if sess is None or self.session_state != SESSION_CAPTURING:
                vis = self._preview(frame, banner)
                if self.session_state == SESSION_DONE and self.last_calibration:
                    vis = draw_done_panel(vis, self.last_calibration)
                return vis
            st = sess.feed(frame)
            self.last_state = st
            if st.captured:
                self._set_banner(f"촬영 완료: {st.captured}", f"Captured: {st.captured}", 1.5)
            if sess.should_auto_calibrate():
                sess.mark_auto_calibrated()
                self.sessions._start_calibration()
            banner = self.pub.current_banner()
            return render(frame, st, sess, self.stream_width / frame.shape[1], banner,
                          show_keys=False, mirror=self.display_mirror)

    def _preview(self, frame: np.ndarray, banner: tuple[str, str] | None) -> np.ndarray:
        """세션이 없을 때의 화면: 검출된 보드만 표시한다 (지금 설정으로 draw_preview 를 부른다).

        인자:
            frame: 카메라 원본 프레임 (흑백 (H,W) 또는 컬러 (H,W,3) BGR uint8, 크기 = 센서 해상도).
            banner: 화면 아래에 띄울 (한국어, 영어) 문구. None 이면 없음.

        반환:
            화면용 BGR 이미지.
        """
        scale = float(self.calib_cfg.get("detection", {}).get("preview_scale", 0.3))
        return draw_preview(frame, self.board, self.stream_width, scale, banner, self.display_mirror)

    def _placeholder(self) -> np.ndarray:
        """카메라가 없을 때 보여줄 안내 화면 (현재 프로파일의 화면 비율로).

        반환:
            BGR 안내 이미지.
        """
        w, sensor = self.stream_width, self.profile.sensor
        return draw_no_camera((w, int(w * sensor.height / sensor.width)), self.camera_error)

    # ================================================================== 상태
    def camera_serial(self) -> str:
        """결과 폴더 이름으로 쓸 카메라 시리얼 (카메라 정보 > 프로파일 > 'unknown').

        반환:
            시리얼 문자열.
        """
        return self.hub.serial(self.profile.camera.serial)

    def camera_status(self) -> dict:
        """카메라 연결 상태, 장치, 정보, fps, 프로파일, 보드.

        반환:
            {connected, device, simulated, error, info, fps, profile, board}.
        """
        return {"connected": self.cam is not None, "device": self.device,
                "simulated": isinstance(self.cam, FakeCamera), "error": self.camera_error,
                "info": self._cam_info, "fps": round(self.pub.fps, 1),
                "profile": self.profile_name, "board": self.board.to_dict()}

    def set_display_mirror(self, mirror: bool) -> dict:
        """웹 영상의 좌우 반전(거울 보기)을 켜거나 끈다. 보여주는 영상에만 적용되고 저장 이미지·계산은 그대로.

        인자:
            mirror: True 면 좌우 반전.

        반환:
            {display_mirror}.
        """
        self.display_mirror = bool(mirror)
        return {"display_mirror": self.display_mirror}

    def status(self) -> dict:
        """웹 화면에 보낼 전체 상태: 카메라, 세션 단계, 진행 상황, 현재 판정, 마지막 계산 결과, 안내 문구.

        반환:
            {camera, state, session, frame, last_calibration, banner}. state 는 idle / capturing / calibrating / done / stopped.
        """
        with self._lock:
            sess, st = self.session, self.last_state
            out: dict[str, Any] = {
                "camera": self.camera_status(),
                "state": self.session_state,
                "session": None,
                "frame": None,
                "last_calibration": self.last_calibration,
                "banner": (self.pub.current_banner() or (None, None))[0],
                "display_mirror": self.display_mirror,
                "default_distance_mm": self.calib_cfg.get("guide", {}).get("working_distance_mm"),
                "min_distance_mm": self.min_distance_mm(),
            }
            if sess is not None:
                prog = sess.progress()
                out["session"] = {
                    "dir": str(sess.out_dir), "started": self.session_started,
                    "captured": prog["captured"], "target_images": prog["target_images"],
                    "min_images": prog["min_images"], "current": prog["current"],
                    "can_calibrate": sess.can_calibrate,
                    "grid": [self.calib_cfg.get("guide", {}).get("grid_cols", 3),
                             self.calib_cfg.get("guide", {}).get("grid_rows", 3)],
                    "targets": prog["targets"],
                    "captures": [c["name"] for c in sess.captures],
                    "distance_mm": self.session_distance_mm,
                    "recapture": self.session_recapture,
                }
            if st is not None and self.session_state in (SESSION_CAPTURING, SESSION_CALIBRATING):
                d = st.to_dict()
                out["frame"] = {k: d[k] for k in ("detected", "iou", "tilt", "roll", "still", "sharp",
                                                  "hints", "captured")}
                out["frame"]["all_ok"] = st.all_ok
            return out

    # ================================================================== 체커보드
    def check_board_change(self, force: bool = False) -> None:
        """지금 보드를 바꿔도 되는지 확인한다.

        인자:
            force: True 면 계산하지 않은 중지 세션이 있어도 통과.

        예외:
            ServiceError: 촬영·계산 중. ConfirmRequired: 계산하지 않은 사진이 있는 중지 세션.
        """
        with self._lock:
            self._check_busy("체커보드 설정을 바꿀")
            self._confirm_discard(force)

    def set_board(self, board: BoardSpec, force: bool = False) -> None:
        """사용할 체커보드 사양을 바꾼다. 다음 촬영부터 쓰고, 이전 보드로 찍던 세션은 화면에서 닫는다.

        인자:
            board: 새 보드 사양.
            force: True 면 계산하지 않은 중지 세션이 있어도 진행한다.

        예외:
            ServiceError, ConfirmRequired: check_board_change() 와 같다.
        """
        with self._lock:
            self.check_board_change(force)
            self._reset_session()
            self.board = board
            self._fake_idle_pose = None
            if isinstance(self.cam, FakeCamera):   # 가상 카메라는 보드를 그려서 보여 주므로 함께 바꾼다
                self.cam.board = board

    # ================================================================== 프로파일 (조회 + 활성 선택)
    def profiles(self) -> dict:
        """모든 프로파일 내용(+근사 카메라 행렬), 보드, 기준값 (조회 전용).

        반환:
            {active, profiles: [{name, profile, approx_K}], board, calibration_config}.
        """
        items = []
        for name in list_profiles(self.config_dir):
            item: dict[str, Any] = {"name": name}
            try:
                p = load_profile(name, self.config_dir)
                item["profile"] = p.to_dict()
                try:
                    item["approx_K"] = np.round(p.approx_camera_matrix(), 2).tolist()
                except Exception as e:
                    item["approx_K_error"] = str(e)
            except Exception as e:
                item["error"] = str(e)
            items.append(item)
        return {"active": self.profile_name, "profiles": items, "board": self.board.to_dict(),
                "calibration_config": self.calib_cfg}

    def set_active_profile(self, name: str, force: bool = False) -> dict:
        """app.yaml 의 active_camera 를 바꾸고(주석 보존), 연결되어 있던 카메라만 새 프로파일로 다시 연다.

        인자:
            name: 사용할 프로파일 이름.
            force: True 면 계산하지 않은 중지 세션이 있어도 확인 없이 진행한다.

        반환:
            profiles() 결과.

        예외:
            ServiceError: 없는 프로파일, 촬영 중, 프로파일 검증 실패. ConfirmRequired: 계산하지 않은 사진이 있는 중지 세션.
        """
        if name not in list_profiles(self.config_dir):
            raise ServiceError(f"프로파일이 없습니다: {name}")
        with self._lock:
            self._check_busy("프로파일을 바꿀")
            try:
                prof = load_profile(name, self.config_dir)    # 검증 실패하면 여기서 오류
            except ProfileError as e:
                raise ServiceError(str(e)) from e
            self._confirm_discard(force)
            _write_active_camera(self.config_dir / "app.yaml", name)
            self.profile_name, self.profile = name, prof
            self._reset_session()
            # 연결되어 있던 카메라만 새 프로파일로 다시 연다 ('연결 끊기' 한 카메라는 그대로 둔다)
            if self.device is not None and self.cam is not None:
                self._close_camera()
                self._open_camera(self.device, profile=prof)
        return self.profiles()


def _write_active_camera(app_yaml: Path, name: str) -> None:
    """app.yaml 의 active_camera 한 줄만 바꾼다 (주석 보존).

    인자:
        app_yaml: app.yaml 경로.
        name: 새 active_camera 값.

    예외:
        ServiceError: active_camera 줄이 없을 때.
    """
    text = app_yaml.read_text(encoding="utf-8")
    pat = re.compile(r"^(active_camera:\s*)(\S+)(.*)$", re.M)
    if not pat.search(text):
        raise ServiceError("app.yaml 에서 active_camera 줄을 찾지 못했습니다.")
    text = pat.sub(lambda m: f"{m.group(1)}{name}{m.group(3)}", text, count=1)
    app_yaml.write_text(text, encoding="utf-8")
