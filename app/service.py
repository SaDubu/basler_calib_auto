"""웹 서버용 캘리브레이션 서비스 (카메라 단독 점유 + 가이드 세션 + 결과 관리).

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

import copy
import logging
import re
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from calib import ResultIntegrityError
from calib.repository import MonoResultRepository
from calib.capture_policy import FrameState, GuidedSession
from calib.guide import generate_targets
from calib.patterns import detect_checkerboard
from core import (CONFIG_DIR, PROJECT_ROOT, FakeCamera, ProfileError, discover_cameras,
                  list_profiles, load_app_config, load_board, load_calibration_config, load_profile)
from .camera_hub import RECONNECT_INTERVAL_S, CameraHub
from .errors import ConfirmRequired, ConflictError, ServiceError
from .session_controller import (SESSION_CALIBRATING, SESSION_CAPTURING, SESSION_DONE, SESSION_IDLE, SESSION_STOPPED,
                                 SessionController)
from .guided import GREEN, TEAL, render
from .streaming import FramePublisher
from .ui_text import draw_texts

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
        self.pub: FramePublisher[np.ndarray] = FramePublisher(jpeg_quality)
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
        self._fake_idle_pose = None  # 세션이 없을 때 보드를 둘 자세

    # ================================================================== 세션 상태 (SessionController 에 맡김)
    @property
    def session(self) -> GuidedSession | None:
        """현재(또는 마지막) 가이드 세션 (SessionController 의 값).

        반환:
            값.
        """
        return self.sessions.session

    @session.setter
    def session(self, value: GuidedSession | None) -> None:
        """현재(또는 마지막) 가이드 세션를 바꾼다 (SessionController 의 값).

        인자:
            value: 새 값.
        """
        self.sessions.session = value

    @property
    def session_state(self) -> str:
        """세션 단계 (idle / capturing / calibrating / done / stopped) (SessionController 의 값).

        반환:
            값.
        """
        return self.sessions.session_state

    @session_state.setter
    def session_state(self, value: str) -> None:
        """세션 단계 (idle / capturing / calibrating / done / stopped)를 바꾼다 (SessionController 의 값).

        인자:
            value: 새 값.
        """
        self.sessions.session_state = value

    @property
    def session_distance_mm(self) -> float | None:
        """현재 세션의 가이드 작업 거리 (mm) (SessionController 의 값).

        반환:
            값.
        """
        return self.sessions.session_distance_mm

    @session_distance_mm.setter
    def session_distance_mm(self, value: float | None) -> None:
        """현재 세션의 가이드 작업 거리 (mm)를 바꾼다 (SessionController 의 값).

        인자:
            value: 새 값.
        """
        self.sessions.session_distance_mm = value

    @property
    def session_started(self) -> str | None:
        """세션 시작 시각 (ISO 문자열) (SessionController 의 값).

        반환:
            값.
        """
        return self.sessions.session_started

    @session_started.setter
    def session_started(self, value: str | None) -> None:
        """세션 시작 시각 (ISO 문자열)를 바꾼다 (SessionController 의 값).

        인자:
            value: 새 값.
        """
        self.sessions.session_started = value

    @property
    def session_recapture(self) -> dict[str, Any] | None:
        """골라서 다시 찍기 정보 (SessionController 의 값).

        반환:
            값.
        """
        return self.sessions.session_recapture

    @session_recapture.setter
    def session_recapture(self, value: dict[str, Any] | None) -> None:
        """골라서 다시 찍기 정보를 바꾼다 (SessionController 의 값).

        인자:
            value: 새 값.
        """
        self.sessions.session_recapture = value

    @property
    def last_state(self) -> FrameState | None:
        """마지막 프레임 판정 결과 (SessionController 의 값).

        반환:
            값.
        """
        return self.sessions.last_state

    @last_state.setter
    def last_state(self, value: FrameState | None) -> None:
        """마지막 프레임 판정 결과를 바꾼다 (SessionController 의 값).

        인자:
            value: 새 값.
        """
        self.sessions.last_state = value

    @property
    def last_calibration(self) -> dict[str, Any] | None:
        """마지막 계산 요약 (SessionController 의 값).

        반환:
            값.
        """
        return self.sessions.last_calibration

    @last_calibration.setter
    def last_calibration(self, value: dict[str, Any] | None) -> None:
        """마지막 계산 요약를 바꾼다 (SessionController 의 값).

        인자:
            value: 새 값.
        """
        self.sessions.last_calibration = value

    @property
    def _fake_hand(self) -> Any:
        """임시 카메라 세션의 가상의 손 (SessionController 의 값).

        반환:
            값.
        """
        return self.sessions._fake_hand

    @_fake_hand.setter
    def _fake_hand(self, value: Any) -> None:
        """임시 카메라 세션의 가상의 손를 바꾼다 (SessionController 의 값).

        인자:
            value: 새 값.
        """
        self.sessions._fake_hand = value

    # ================================================================== 연결 상태 (CameraHub 에 맡김)
    @property
    def cam(self):
        """열린 카메라 (Camera / FakeCamera). 연결 안 됐으면 None.

        반환:
            카메라 객체 또는 None.
        """
        return self.hub.cam

    @property
    def device(self) -> dict[str, Any] | None:
        """연결된(또는 연결 시도한) 장치.

        반환:
            장치 dict 또는 None.
        """
        return self.hub.device

    @property
    def camera_error(self) -> str | None:
        """마지막 연결 실패·끊김 이유.

        반환:
            이유 문자열 또는 None.
        """
        return self.hub.error

    @camera_error.setter
    def camera_error(self, value: str | None) -> None:
        """연결 오류 문구를 바꾼다.

        인자:
            value: 새 문구 (None 이면 지움).
        """
        self.hub.error = value

    @property
    def _cam_info(self) -> dict[str, Any]:
        """카메라 정보 캐시 (모델, 시리얼 등).

        반환:
            정보 dict.
        """
        return self.hub.info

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
            """열기 직전: 서비스 프로파일을 바꾸고, 가상 카메라는 조금 빠르게 (가상의 손 움직임용).

            인자:
                cam: 열 카메라 객체.
                prof: 적용할 프로파일.
            """
            if isinstance(cam, FakeCamera):   # 결과 기록용 프로파일은 그대로, 카메라 쪽 복사본만 빠르게
                cam.profile = copy.deepcopy(prof)
                cam.profile.acquisition.frame_rate = min(prof.acquisition.frame_rate * 2, 20.0)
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
                    vis = self._done_panel(vis, self.last_calibration)
                return vis
            st = sess.feed(frame)
            self.last_state = st
            if st.captured:
                self._set_banner(f"촬영 완료: {st.captured}", f"Captured: {st.captured}", 1.5)
            if sess.should_auto_calibrate():
                sess.mark_auto_calibrated()
                self._start_calibration()
            banner = self.pub.current_banner()
            return render(frame, st, sess, self.stream_width / frame.shape[1], banner,
                          show_keys=False, mirror=self.display_mirror)

    def _preview(self, frame: np.ndarray, banner: tuple[str, str] | None) -> np.ndarray:
        """세션이 없을 때: 검출된 보드만 표시.

        인자:
            frame: 카메라 원본 프레임 (흑백 (H,W) 또는 컬러 (H,W,3) BGR uint8, 크기 = 센서 해상도).
            banner: 화면 아래에 띄울 (한국어, 영어) 문구. None 이면 없음.

        반환:
            화면용 BGR 이미지.
        """
        scale = self.stream_width / frame.shape[1]
        vis = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR) if vis.ndim == 2 else vis
        ps = float(self.calib_cfg.get("detection", {}).get("preview_scale", 0.3))
        det = detect_checkerboard(frame, self.board, scale=min(1.0, max(ps, 800 / frame.shape[1])),
                                  accurate=False)
        texts = []
        if det is not None:
            cv2.polylines(vis, [(det.outline * scale).astype(np.int32)], True, TEAL, 3, cv2.LINE_AA)
            texts.append(("보드 검출됨", "Board detected", (12, 12), GREEN, 20))
        else:
            texts.append(("보드 없음", "No board", (12, 12), (150, 150, 150), 20))
        if self.display_mirror:   # 윤곽선까지 그린 뒤 뒤집고, 글자는 그 위에 새로 그린다
            vis = np.ascontiguousarray(vis[:, ::-1])
        if banner:
            texts.append((banner[0], banner[1], (12, vis.shape[0] - 50), GREEN, 24))
        return draw_texts(vis, texts)

    def _done_panel(self, vis: np.ndarray, cal: dict) -> np.ndarray:
        """캘리브레이션이 끝났을 때 영상 가운데에 결과 요약 상자를 그린다 (다음 세션을 시작할 때까지).

        인자:
            vis: 화면용 BGR 이미지 (축소된 크기).
            cal: last_calibration dict (rms, coverage, n_images, passed, saved).

        반환:
            상자를 그린 BGR 이미지.
        """
        H, W = vis.shape[:2]
        bw, bh = min(620, W - 40), 150
        x0, y0 = (W - bw) // 2, (H - bh) // 2
        ov = vis.copy()
        cv2.rectangle(ov, (x0, y0), (x0 + bw, y0 + bh), (20, 20, 20), -1)
        vis = cv2.addWeighted(ov, 0.8, vis, 0.2, 0)
        color = GREEN if cal.get("passed") else (80, 80, 230)
        cv2.rectangle(vis, (x0, y0), (x0 + bw, y0 + bh), color, 3)
        ok_ko = "합격" if cal.get("passed") else "불합격"
        saved = cal.get("saved") or {}
        return draw_texts(vis, [
            (f"캘리브레이션 완료 · {ok_ko}", f"Calibration done: {'PASS' if cal.get('passed') else 'FAIL'}",
             (x0 + 24, y0 + 18), color, 30),
            (f"RMS {cal.get('rms', 0):.3f} px · 사진 {cal.get('n_images')}장 · 커버리지 {cal.get('coverage', 0):.0%}",
             f"RMS {cal.get('rms', 0):.3f}px, {cal.get('n_images')} images", (x0 + 24, y0 + 66), (240, 240, 240), 22),
            (f"저장: {saved.get('serial', '')}/{saved.get('version', '')} · 결과 탭에서 자세히 보기",
             "Saved. See the Results tab.", (x0 + 24, y0 + 106), (200, 200, 200), 18),
        ])

    def _placeholder(self) -> np.ndarray:
        """카메라가 없을 때 보여줄 안내 화면.

        반환:
            BGR 안내 이미지.
        """
        w = self.stream_width
        h = int(w * self.profile.sensor.height / self.profile.sensor.width)
        vis = np.full((h, w, 3), 40, np.uint8)
        msg = self.camera_error or "오른쪽 '카메라' 에서 카메라를 선택하고 연결하세요."
        title = "카메라에 연결하지 못했습니다" if self.camera_error else "카메라가 연결되어 있지 않습니다"
        return draw_texts(vis, [(title, "Camera not connected", (20, 20),
                                 (80, 80, 230), 26),
                                (msg[:90], msg[:90], (20, 64), (200, 200, 200), 16)])

    def _publish(self, vis: np.ndarray, raw: np.ndarray | None) -> None:
        """화면을 JPEG 로 인코딩해 보관하고 기다리는 쪽(스트림)에 알린다. 원본 프레임도 보관한다 (왜곡 보정 미리보기용).

        인자:
            vis: 화면용 BGR 이미지 (축소된 크기).
            raw: 원본 프레임 (없으면 None, 이전 값 유지).
        """
        self.pub.publish(vis, raw)

    def _set_banner(self, ko: str, en: str, seconds: float) -> None:
        """화면 아래 안내 문구를 정해진 시간 동안 띄운다.

        인자:
            ko: 한국어 문구.
            en: 영어 문구 (한글 글꼴이 없을 때).
            seconds: 보여줄 시간 (초).
        """
        self.pub.set_banner(ko, en, seconds)

    # ================================================================== 프레임 제공
    def latest_jpeg(self) -> tuple[int, bytes | None]:
        """(프레임 번호, 최신 JPEG).

        반환:
            (번호, JPEG 바이트 또는 None).
        """
        return self.pub.latest_jpeg()

    def wait_jpeg(self, after_id: int, timeout: float = 2.0) -> tuple[int, bytes | None]:
        """after_id 와 다른 새 JPEG 가 나올 때까지 기다린다 (timeout 초).

        인자:
            after_id: 마지막으로 받은 JPEG 번호.
            timeout: 최대 대기 시간 (초).

        반환:
            (번호, JPEG 바이트). 시간이 지나면 그때의 최신 값.
        """
        return self.pub.wait_jpeg(after_id, timeout)

    def latest_raw(self) -> np.ndarray | None:
        """가장 최근 원본 프레임 (오버레이 없음).

        반환:
            (H, W) 원본 프레임 또는 None.
        """
        return self.pub.latest_raw()

    # ================================================================== 세션
    # 촬영 세션은 SessionController(app/session_controller.py)가 맡는다. 아래는 웹 API·기존 코드가 쓰던 이름을 그대로 넘겨 준다.
    def start_session(self, distance_mm: float | None = None) -> dict:
        """새 가이드 촬영 세션을 시작한다 (SessionController.start_session).

        인자:
            distance_mm: 카메라~보드 작업 거리 (mm). None 이면 설정 파일 값.

        반환:
            status() 결과.
        """
        return self.sessions.start_session(distance_mm)

    def start_recapture(self, serial: str, version: str, names: list[str],
                        distance_mm: float | None = None) -> dict:
        """저장된 결과에서 고른 사진만 다시 찍는 세션을 시작한다 (SessionController.start_recapture).

        인자:
            serial: 결과의 카메라 시리얼.
            version: 결과 버전.
            names: 다시 찍을 사진 이름들.
            distance_mm: 가이드 작업 거리 (mm) 또는 None.

        반환:
            status() 결과.
        """
        return self.sessions.start_recapture(serial, version, names, distance_mm)

    def stop_session(self) -> dict:
        """촬영을 중지한다 (SessionController.stop_session).

        반환:
            status() 결과.
        """
        return self.sessions.stop_session()

    def set_guide_distance(self, distance_mm: float | None) -> dict:
        """촬영 중인 세션의 가이드 작업 거리를 바꾼다 (SessionController.set_guide_distance).

        인자:
            distance_mm: 작업 거리 (mm) 또는 None (설정 파일 값).

        반환:
            status() 결과.
        """
        return self.sessions.set_guide_distance(distance_mm)

    def min_distance_mm(self) -> float | None:
        """지금 프로파일·보드의 최소 작업 거리 (SessionController.min_distance_mm).

        반환:
            mm 또는 None.
        """
        return self.sessions.min_distance_mm()

    def skip(self) -> dict:
        """현재 목표를 건너뛴다 (SessionController.skip).

        반환:
            status() 결과.
        """
        return self.sessions.skip()

    def force_capture(self) -> dict:
        """지금 프레임을 강제로 저장한다 (SessionController.force_capture).

        반환:
            status() 결과.
        """
        return self.sessions.force_capture()

    def calibrate_now(self, wait: bool = False) -> dict:
        """지금까지 찍은 사진으로 캘리브레이션을 시작한다 (SessionController.calibrate_now).

        인자:
            wait: True 면 계산이 끝날 때까지 기다린다.

        반환:
            status() 결과.
        """
        return self.sessions.calibrate_now(wait)

    def _start_calibration(self) -> threading.Thread:
        """계산 스레드를 시작한다 (잠금 안에서 부른다, SessionController._start_calibration).

        반환:
            시작한 계산 스레드.
        """
        return self.sessions._start_calibration()

    def _camera_settings(self) -> dict:
        """카메라에 실제 적용된 설정값 (결과 파일에 기록).

        반환:
            설정 dict (카메라가 없으면 빈 dict).
        """
        return self.hub.settings()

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

    def session_image(self, name: str) -> Path:
        """세션 사진 파일 경로 (SessionController.session_image).

        인자:
            name: 사진 파일 이름.

        반환:
            파일 경로.
        """
        return self.sessions.session_image(name)

    # ================================================================== 프로파일 (조회 + 활성 선택만)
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

    # ================================================================== 결과 (조회 전용)
    def results(self) -> list[dict]:
        """결과 버전 목록: RMS, 장수, 합격 여부, 사용 중 여부, 무결성 검사 결과.

        반환:
            [{serial, version, active, rms, n_images, coverage, passed, fx, fy, integrity}] (최신 버전부터).
        """
        return self.results_repo.rows()

    def result_path(self, serial: str, version: str) -> Path:
        """목록에 있는 결과만 허용 (경로 조작 방지).

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').

        반환:
            버전 폴더 경로.

        예외:
            FileNotFoundError: 목록에 없을 때.
        """
        return self.results_repo.path(serial, version)

    def result_detail(self, serial: str, version: str) -> dict:
        """결과 한 버전의 상세. 파일이 변경되었으면 integrity=False 와 이유를 함께 돌려준다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').

        반환:
            {serial, version, integrity, integrity_error, active, camera_matrix, dist_coeffs, rms, image_size, report, files}.

        예외:
            FileNotFoundError: 버전이 없을 때.
        """
        repo = self.results_repo
        integrity, err = True, None
        try:
            r = repo.load(serial, version, verify=True)
        except ResultIntegrityError as e:
            integrity, err = False, str(e)
            r = repo.load(serial, version, verify=False)
        return {
            "serial": serial, "version": version, "integrity": integrity, "integrity_error": err,
            "active": repo.active(serial) == version,
            "camera_matrix": np.asarray(r["camera_matrix"]).tolist(),
            "dist_coeffs": np.asarray(r["dist_coeffs"]).ravel().tolist(),
            "rms": r["rms"], "image_size": r["image_size"], "report": r["report"],
            "files": repo.files(serial, version),
        }

    def activate_result(self, serial: str, version: str) -> dict:
        """결과 버전을 '사용할 버전'으로 지정한다. 변경된(무결성 실패) 결과는 거부한다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').

        반환:
            {version, set_at}.

        예외:
            ServiceError: 결과가 변경되었을 때. FileNotFoundError: 버전이 없을 때.
        """
        try:
            return self.results_repo.set_active(serial, version)
        except ResultIntegrityError as e:
            raise ServiceError(f"변경된 결과는 사용할 수 없습니다: {e}") from e

    def undistort_preview(self, serial: str, version: str, width: int = 1100) -> bytes:
        """현재 카메라 프레임을 이 결과로 왜곡 보정한 이미지 (JPEG).

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').
            width: 결과 이미지 가로 크기 (px).

        반환:
            JPEG 바이트.

        예외:
            ServiceError: 프레임이 없거나 해상도가 다를 때.
        """
        frame = self.latest_raw()
        return self._undistort_jpeg(serial, version, frame, width)

    def check_undistort(self, serial: str, version: str) -> None:
        """왜곡 보정 영상을 시작하기 전에 결과가 있고 해상도가 현재 카메라와 맞는지 확인한다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름).
            version: 결과 버전 폴더 이름.

        예외:
            FileNotFoundError: 결과가 없을 때. ServiceError: 프레임이 없거나 해상도가 다를 때.
        """
        self.result_path(serial, version)
        frame = self.latest_raw()
        if frame is None:
            raise ServiceError("카메라 프레임이 없습니다.")
        self._undistort_maps(serial, version, frame.shape[:2], 200)

    def _undistort_maps(self, serial: str, version: str, frame_shape: tuple[int, int],
                        width: int) -> tuple[np.ndarray, np.ndarray, float]:
        """결과(K, 왜곡 계수)로 축소 해상도용 왜곡 보정 맵을 만든다. 같은 결과·크기면 다시 계산하지 않는다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름).
            version: 결과 버전 폴더 이름.
            frame_shape: 원본 프레임 (높이, 너비).
            width: 출력 가로 크기 (px).

        반환:
            (map1, map2, 축소 비율).

        예외:
            ServiceError: 현재 카메라 해상도가 결과와 다를 때.
        """
        key = (serial, version, tuple(frame_shape), width)
        cache = getattr(self, "_undist_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        r = self.results_repo.load(serial, version, verify=False)
        if (frame_shape[1], frame_shape[0]) != tuple(r["image_size"]):
            raise ServiceError("현재 카메라 해상도가 결과의 해상도와 다릅니다.")
        s = width / frame_shape[1]
        size = (int(round(frame_shape[1] * s)), int(round(frame_shape[0] * s)))
        K = np.asarray(r["camera_matrix"], float).copy()
        K[:2] *= s
        dist = np.asarray(r["dist_coeffs"], float)
        newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, size, 0.0, size)
        m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, newK, size, cv2.CV_16SC2)
        self._undist_cache = (key, (m1, m2, s))
        return m1, m2, s

    def _undistort_jpeg(self, serial: str, version: str, frame: np.ndarray | None,
                        width: int) -> bytes:
        """원본 프레임 한 장을 축소 후 미리 만든 맵으로 왜곡 보정해서 JPEG 로 만든다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름).
            version: 결과 버전 폴더 이름.
            frame: 원본 프레임 (없으면 ServiceError).
            width: 출력 가로 크기 (px).

        반환:
            JPEG 바이트.

        예외:
            ServiceError: 프레임이 없거나 해상도가 다를 때.
        """
        if frame is None:
            raise ServiceError("카메라 프레임이 없습니다.")
        m1, m2, s = self._undistort_maps(serial, version, frame.shape[:2], width)
        small = cv2.resize(frame, (m1.shape[1], m1.shape[0]), interpolation=cv2.INTER_AREA)
        und = cv2.remap(small, m1, m2, cv2.INTER_LINEAR)
        ok, buf = cv2.imencode(".jpg", und, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes()

    def undistort_live(self, serial: str, version: str, after_id: int,
                       width: int = 1100) -> tuple[int, bytes | None]:
        """새 프레임이 들어올 때까지 기다렸다가 왜곡 보정한 JPEG 를 돌려준다 (실시간 영상용).

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름).
            version: 결과 버전 폴더 이름.
            after_id: 마지막으로 보낸 프레임 번호.
            width: 출력 가로 크기 (px).

        반환:
            (프레임 번호, JPEG 바이트). 시간 안에 새 프레임이 없으면 (같은 번호, None).

        예외:
            ServiceError: 해상도가 결과와 다를 때.
        """
        fid, frame = self.pub.wait_raw(after_id)
        if fid == after_id or frame is None:
            return after_id, None
        return fid, self._undistort_jpeg(serial, version, frame, width)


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
