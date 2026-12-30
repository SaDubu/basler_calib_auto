"""스테레오 리그 연결, 가이드 촬영, 계산과 결과 조회를 웹에 제공한다."""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from calib.io import ResultIntegrityError
from calib.repository import READ_ERRORS, MonoResultRepository, StereoResultRepository, jsonable
from calib.raw_pairs import default_pairs_root, list_raw_pairs, pair_file_path, save_raw_pair
from calib.simulate import SimulatedHand
from calib.stereo_io import REPORT_FILE, save_stereo_result
from calib.stereo_session import StereoSession
from core import CONFIG_DIR, PROJECT_ROOT, BoardSpec, ProfileError, load_app_config, load_board, load_calibration_config
from core.fake_stereo import FakeStereoRig
from core.rig import ROLES, FramePair, RigProfile, StereoRig, list_rigs, load_rig

from .camera_hub import RECONNECT_INTERVAL_S
from .service import (SESSION_CALIBRATING, SESSION_CAPTURING,
                      SESSION_DONE, SESSION_IDLE, SESSION_STOPPED, ConfirmRequired, ServiceError)
from .settings_service import check_same_board
from .stereo_draw import alignment_preview, stereo_render
from .stereo_inputs import mono_intrinsics
from .streaming import FramePublisher
from .ui_text import draw_texts

log = logging.getLogger(__name__)
PAIR_NAME = re.compile(r"pair_[0-9]+_(?:t[0-9]+_[a-z_]+|manual)")
NO_PAIR_WARN_S = 4.0  # 이 시간 동안 새 영상 쌍이 없으면 화면에 원인을 알린다 (초)
RAW_PAIR_MAX_AGE_S = 2.0  # 원본 쌍 저장에 쓸 수 있는 가장 오래된 영상 쌍의 나이 (초)
MIN_DISTANCE_MM, MAX_DISTANCE_MM = 100.0, 5000.0  # 직접 입력하는 작업 거리의 허용 범위 (mm)


def pairing_warning(stalled_s: float, counts: dict | None, sync_mode: str | None, pairing: dict | None) -> str | None:
    """새 영상 쌍이 한동안 만들어지지 않을 때 사용자에게 보여 줄 원인 안내를 만든다.

    인자:
        stalled_s: 마지막 쌍(또는 연결) 이후 지난 시간 (초).
        counts: 카메라별 받은 프레임 번호 {'left': n, 'right': n}. 모르면 None.
        sync_mode: 'software' / 'software_trigger' / 'hardware' / 'action' / 'fake'.
        pairing: 짝짓기 통계 {pairs, rejected, max_dt_ms}.

    반환:
        안내 문구. 정상이면 None.
    """
    if stalled_s < NO_PAIR_WARN_S:
        return None
    trigger = ("하드웨어 트리거에서는 배선(주 카메라 출력선 → 보조 카메라 입력선·접지)과 선 이름 설정을 확인하세요. "
               "배선 전이라면 리그 설정의 sync.mode 를 action 또는 software 로 바꿔 먼저 시험하세요.")
    if sync_mode == "action":
        trigger = ("네트워크 명령(action)이 카메라에 닿는지 확인하세요. 리그 설정의 sync.action.broadcast 가 "
                   "카메라 IP 대역의 브로드캐스트 주소여야 합니다 (예: 192.168.10.255).")
    soft = " 트리거 모드가 아니어도 케이블·PoE 전원·네트워크 연결을 확인하세요."
    names = {"left": "왼쪽", "right": "오른쪽"}
    counts = counts or {}
    missing = [names[r] for r in ("left", "right") if not counts.get(r)]
    if missing and sync_mode == "software_trigger":
        return ("·".join(missing) + " 카메라 영상이 없습니다. 소프트웨어 트리거 설정과 전원·네트워크를 확인하세요.")
    if len(missing) == 2:
        return ("두 카메라 모두 영상이 들어오지 않습니다. 카메라 전원·케이블·IP 설정을 확인하세요."
                + (" " + trigger if sync_mode == "action" else ""))
    if missing:
        text = f"{missing[0]} 카메라 영상이 들어오지 않아 좌우 쌍을 만들 수 없습니다. "
        return text + (trigger if sync_mode in ("hardware", "action") else soft.strip())
    if pairing and pairing.get("rejected", 0) > pairing.get("pairs", 0):
        hint = {
            "software": "정지 촬영은 리그의 sync.mode를 software_trigger로 설정해 보세요.",
            "software_trigger": "좌우 취득 실패 수와 GigE 전송 지연을 확인하세요.",
        }.get(sync_mode, "동기 신호와 전송 지연을 확인하세요.")
        return f"PC 수신 시각 차가 허용치({pairing.get('max_dt_ms')} ms)를 넘었습니다. {hint}"
    return "좌우 영상 쌍이 만들어지지 않고 있습니다." + (" " + trigger if sync_mode in ("hardware", "action") else soft)


class StereoService:
    """리그 하나와 촬영 세션 하나를 관리하고 영상과 상태를 공개한다."""

    def __init__(self, fake: bool = False, board_name: str | None = None,
                 data_root: str | Path | None = None, config_dir: Path = CONFIG_DIR,
                 pairs_root: str | Path | None = None, stream_width: int = 1100, jpeg_quality: int = 80, fake_speed: float = 0.55):
        """보드와 기준값을 읽는다. 리그는 사용자가 연결할 때만 연다.

        인자:
            fake: True 면 실제 카메라 대신 가짜 리그를 쓴다.
            board_name: 체커보드 설정 이름 (None = app.yaml 의 활성 보드).
            data_root: 데이터 폴더 (None = app.yaml 의 data_dir).
            config_dir: 설정 폴더.
            pairs_root: 원본 쌍을 저장할 폴더 (None = app.yaml 설정 또는 기본 위치).
            stream_width: 웹 화면의 가로 크기 (px, 최소 200).
            jpeg_quality: 웹 화면의 JPEG 품질 (1~100).
            fake_speed: 가짜 리그에서 보드를 옮기는 속도.
        """
        self.fake = fake
        self.config_dir = Path(config_dir)
        cfg = load_app_config(self.config_dir)
        self.board = load_board(board_name, self.config_dir)
        self.calib_cfg = load_calibration_config(self.config_dir)
        self.data_root = Path(data_root) if data_root else PROJECT_ROOT / cfg.get("data_dir", "data")
        self.results_root = self.data_root / "results_stereo"
        self.results_repo = StereoResultRepository(self.results_root)  # 스테레오 결과 저장소
        self.mono_repo = MonoResultRepository(self.data_root / "results")  # 모노 결과 (내부 파라미터 선택용)
        # 원본 쌍 저장 폴더: 인자 > app.yaml 의 pairs_dir (프로젝트 기준 상대 경로 가능) > data/mavs_data
        self.pairs_root = Path(pairs_root) if pairs_root else default_pairs_root(cfg, self.data_root, PROJECT_ROOT)
        self._raw_lock = threading.Lock()  # 원본 쌍 저장을 한 번에 하나씩 (파일 쓰기는 장치 잠금 밖)
        self.default_rig = cfg.get("active_rig")
        self.stream_width = max(200, stream_width)
        self.fake_speed = fake_speed
        self.pub: FramePublisher[FramePair] = FramePublisher(jpeg_quality)

        self.rig_profile: RigProfile | None = None
        self.rig: StereoRig | FakeStereoRig | None = None
        self.session: StereoSession | None = None
        self.session_state = SESSION_IDLE
        self.last_calibration: dict | None = None
        self._progress: dict | None = None
        self._frame: dict | None = None
        self._info: dict = {}
        self._mono_sources: dict = {}
        self.session_recapture: dict | None = None  # 골라서 다시 찍기 세션이면 원래 결과와 고른 쌍
        self._fake_hand: SimulatedHand | None = None
        self._error: str | None = None
        self._last_dt_ms: float | None = None
        self._reconnect_at: float | None = None
        self._pair_clock = time.monotonic()  # 연결하거나 마지막 쌍을 받은 시각 (쌍이 멈췄는지 판단)

        # 촬영·장치 명령만 직렬화한다. 상태 조회에는 별도의 짧은 잠금을 쓴다.
        self._operations = threading.RLock()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._calibration: threading.Thread | None = None

    def start(self) -> None:
        """리그를 열지 않고 영상 처리 스레드를 시작한다."""
        with self._operations:
            if self._worker is None:
                self._stop.clear()
                self._worker = threading.Thread(target=self._run, name="stereo-web", daemon=True)
                self._worker.start()

    def stop(self) -> None:
        """처리와 계산이 끝날 때까지 기다리고 리그를 닫는다."""
        self._stop.set()
        if self._worker is not None:
            self._worker.join()
            self._worker = None
        if self._calibration is not None:
            self._calibration.join()
        with self._operations:
            self._close_rig()
            with self._lock:
                self._reconnect_at = None

    def rigs(self) -> dict:
        """설정된 리그와 좌우 카메라의 역할·시리얼을 반환한다.

        반환:
            {rigs: [이름, 동기 방식, 작업 거리, 좌우 프로파일·시리얼], default, fake}. 설정이 잘못된 리그는 error 에 이유를 담는다.
        """
        entries = []
        for name in list_rigs(self.config_dir):
            try:
                rig = self.rig_config(name)
            except ServiceError as e:
                entries.append({"name": name, "error": str(e)})
            else:
                entries.append({"name": name, "sync_mode": rig.sync.mode,
                                "working_range_mm": list(rig.rig.working_range_mm),
                                **{r: {"profile": rig.cameras[r].profile, "serial": rig.cameras[r].serial}
                                   for r in ROLES}})
        return {"rigs": entries, "default": self.default_rig, "fake": self.fake}

    def rig_config(self, name: str) -> RigProfile:
        """목록에 있는 리그만 읽고 잘못된 설정은 서비스 오류로 알린다.

        인자:
            name: 리그 설정 이름 (config/rigs 의 파일 이름).

        반환:
            읽은 리그 설정 (RigProfile). 목록에 없거나 설정이 잘못되면 ServiceError.
        """
        if name not in list_rigs(self.config_dir):
            raise ServiceError(f"목록에 없는 리그입니다: {name}")
        try:
            rig = load_rig(name, self.config_dir)
        except ProfileError as e:
            raise ServiceError(str(e)) from e
        if not self.fake:
            self._check_identities(rig)
        return rig

    def _check_identities(self, rig: RigProfile) -> None:
        """실제 카메라 리그는 좌우 카메라를 시리얼(또는 IP)로 구분할 수 있어야 연결을 허용한다.
        비어 있으면 두 카메라가 모두 '처음 발견한 카메라'로 열려 같은 카메라를 두 번 열게 된다.
        리그 파일에 없으면 카메라 프로파일에 적힌 시리얼/IP 도 인정한다.

        인자:
            rig: 읽은 리그 설정.

        예외:
            ServiceError: 시리얼과 IP 가 모두 없는 카메라가 있거나, 좌우가 같은 시리얼·IP 일 때.
        """
        names = {"left": "왼쪽", "right": "오른쪽"}
        cams = {r: rig.camera_profile(r, self.config_dir).camera for r in ROLES}
        missing = [names[r] for r in ROLES if not (cams[r].serial or cams[r].ip)]
        if missing:
            raise ServiceError(f"리그 '{rig.name}' 의 {' / '.join(missing)} 카메라 시리얼(또는 IP)이 비어 있습니다. "
                               "config/rigs/ 의 리그 파일에 `devices` 명령으로 확인한 시리얼을 적은 뒤 서버를 다시 켜세요.")
        for field, label in (("serial", "시리얼"), ("ip", "IP")):
            left, right = getattr(cams["left"], field), getattr(cams["right"], field)
            if left and left == right:
                raise ServiceError(f"리그 '{rig.name}' 의 왼쪽과 오른쪽 카메라 {label} 가 같습니다.")

    def owns_rig(self) -> bool:
        """리그가 연결되었거나 자동 재연결을 기다리는지 반환한다.

        반환:
            카메라를 쥐고 있거나 재연결할 예정이면 True.
        """
        with self._lock:
            return self.rig is not None or self._reconnect_at is not None

    def connect(self, rig: RigProfile | str, force: bool = False) -> dict:
        """선택한 리그를 열고 영상 취득을 시작한다.

        인자:
            rig: 리그 이름 또는 이미 읽은 리그 설정 (RigProfile).
            force: True 면 계산하지 않은 중지 세션이 있어도 진행한다.

        반환:
            연결한 뒤의 상태 (status() 와 같음). 열지 못하면 ServiceError.
        """
        profile = self.rig_config(rig) if isinstance(rig, str) else rig
        with self._operations:
            self._check_switch(force)
            self._close_rig()
            self._reset_session()
            with self._lock:
                self.rig_profile = profile
                self._reconnect_at = None
            self._open_rig(profile)
        return self.status()

    def disconnect(self, force: bool = False) -> dict:
        """리그를 닫고 자동 재연결을 취소한다.

        인자:
            force: True 면 계산하지 않은 중지 세션이 있어도 진행한다.

        반환:
            끊은 뒤의 상태 (status() 와 같음).
        """
        with self._operations:
            self._check_switch(force)
            self._close_rig()
            self._reset_session()
            with self._lock:
                self._error = None
                self._reconnect_at = None
        return self.status()

    def _check_switch(self, force: bool) -> None:
        """촬영·계산 중이거나 폐기 확인이 필요한 세션 전환을 막는다.

        인자:
            force: True 면 계산하지 않은 중지 세션을 버려도 된다고 확인한 것. False 인데 남아 있으면 ConfirmRequired.
        """
        if self.session_state in (SESSION_CAPTURING, SESSION_CALIBRATING):
            raise ServiceError("스테레오 촬영을 먼저 중지하거나 계산이 끝날 때까지 기다려 주세요.")
        if self.session_state == SESSION_STOPPED and self.session and self.session.n_captured and not force:
            raise ConfirmRequired("계산하지 않은 스테레오 촬영 세션이 있습니다. 연결을 바꾸시겠습니까?")

    def check_board_change(self, force: bool = False) -> None:
        """지금 보드를 바꿔도 되는지 확인한다.

        인자:
            force: True 면 계산하지 않은 중지 세션이 있어도 통과.

        예외:
            ServiceError: 촬영·계산 중. ConfirmRequired: 계산하지 않은 쌍이 있는 중지 세션.
        """
        if self.session_state in (SESSION_CAPTURING, SESSION_CALIBRATING):
            raise ServiceError("스테레오 촬영 중에는 체커보드 설정을 바꿀 수 없습니다. 촬영을 먼저 중지하세요.")
        if self.session_state == SESSION_STOPPED and self.session and self.session.n_captured and not force:
            raise ConfirmRequired("계산하지 않은 스테레오 촬영 세션이 있습니다. 체커보드 설정을 바꾸면 이 세션은 "
                                  "화면에서 닫힙니다 (찍은 사진 파일은 남습니다).")

    def set_board(self, board: BoardSpec, force: bool = False) -> None:
        """사용할 체커보드 사양을 바꾼다. 연결된 리그는 그대로 두고 다음 촬영부터 쓴다.

        인자:
            board: 새 보드 사양.
            force: True 면 계산하지 않은 중지 세션이 있어도 진행한다.

        예외:
            ServiceError, ConfirmRequired: check_board_change() 와 같다.
        """
        with self._operations:
            self.check_board_change(force)
            if self.session_state == SESSION_STOPPED:   # 이전 보드로 찍던 세션은 이어서 계산하지 못하게 닫는다
                info = self._info
                self._reset_session()
                with self._lock:
                    self._info = info   # 리그는 계속 연결되어 있으므로 카메라 정보는 남긴다
            self.board = board
            if isinstance(self.rig, FakeStereoRig):
                self.rig.board = board

    def _open_rig(self, profile: RigProfile) -> None:
        """리그를 열고 실패하면 생성한 카메라를 모두 닫는다.

        인자:
            profile: 열 리그 설정. 열기에 실패하거나 좌우 해상도가 다르면 ServiceError.
        """
        camera = None
        try:
            if self.fake:
                camera = FakeStereoRig(profile, self.board, self.config_dir)
                idle_pose = camera.random_pose(max_tilt_deg=8)
                camera.pose_provider = lambda: self._fake_pose(idle_pose)
            else:
                camera = StereoRig(profile, self.config_dir)
            if camera.profiles["left"].image_size != camera.profiles["right"].image_size:
                raise ServiceError("왼쪽과 오른쪽 카메라의 해상도가 같아야 합니다.")
            camera.open()
            info = camera.info()
            camera.start_stream()
        except Exception as e:
            if camera is not None:
                camera.close()
            with self._lock:
                self._error = str(e)
            raise ServiceError(f"리그 연결 실패: {e}") from e
        with self._lock:
            self.rig, self._info, self._error = camera, info, None
            self._reconnect_at = None
            self._pair_clock = time.monotonic()

    def _close_rig(self) -> None:
        """현재 리그를 상태에서 분리한 뒤 연결과 이전 영상을 정리한다."""
        with self._lock:
            camera, self.rig = self.rig, None
            self._last_dt_ms = None
        self.pub.clear()
        if camera is not None:
            camera.close()

    def _reset_session(self) -> None:
        """새 리그를 선택하기 전 지난 촬영 상태를 초기화한다."""
        with self._lock:
            self.session = self._fake_hand = None
            self.session_state = SESSION_IDLE
            self.last_calibration = self._progress = self._frame = None
            self._mono_sources = {}
            self.session_recapture = None
            self._info = {}
        self.pub.set_banner("", "", 0)

    def _fake_pose(self, idle_pose):
        """촬영 중에는 목표를 따라가고 그 외에는 고정된 보드 자세를 반환한다.

        인자:
            idle_pose: 촬영 중이 아닐 때 쓸 고정 자세 (rvec, tvec).

        반환:
            이번 프레임에 그릴 보드 자세 (rvec, tvec).
        """
        hand = self._fake_hand
        return hand() if hand is not None and self.session_state == SESSION_CAPTURING else idle_pose

    def _try_reconnect(self) -> None:
        """끊긴 리그를 주기적으로 다시 열고 촬영 진행률은 유지한다."""
        when = self._reconnect_at
        if when is None or time.monotonic() < when:
            return
        with self._lock:
            self._reconnect_at = time.monotonic() + RECONNECT_INTERVAL_S
        try:
            self._open_rig(self.rig_profile)
        except ServiceError:
            log.debug("스테레오 리그 재연결 대기", exc_info=True)
        else:
            self.pub.set_banner("리그가 다시 연결됐습니다", "Rig reconnected", 3)

    def _run(self) -> None:
        """동일한 영상 쌍을 건너뛰고 라이브 화면을 한 스트림으로 발행한다."""
        previous_rig, last_id = None, -1
        while not self._stop.is_set():
            pause = 0.005
            if self._operations.acquire(blocking=False):
                try:
                    rig = self.rig
                    if rig is None:
                        previous_rig, last_id = None, -1
                        self._try_reconnect()
                        if self.rig is None:
                            self.pub.publish(self._placeholder(), None)
                            pause = 0.35
                    else:
                        if rig is not previous_rig:
                            previous_rig, last_id = rig, -1
                        pair = rig.latest_pair()
                        if rig.stream_error:
                            message = rig.stream_error
                            self._close_rig()
                            with self._lock:
                                self._frame = None
                                self._error = f"{message} 자동으로 다시 연결을 시도합니다."
                                self._reconnect_at = time.monotonic() + RECONNECT_INTERVAL_S
                        elif pair is not None and pair.pair_id != last_id:
                            last_id = pair.pair_id
                            self._process(pair)
                except Exception:
                    log.exception("스테레오 영상 처리 실패")
                    pause = 0.15
                finally:
                    self._operations.release()
            self._stop.wait(pause)

    def _placeholder(self) -> np.ndarray:
        """리그 미연결 상태에서 보여줄 안내 이미지를 만든다.

        반환:
            안내 문구를 쓴 BGR 이미지 (가로 stream_width).
        """
        vis = np.full((round(self.stream_width * 0.375), self.stream_width, 3), 40, np.uint8)
        return draw_texts(vis, [("스테레오 리그를 연결하세요", "Connect a stereo rig",
                                (20, 20), (200, 210, 220), 25)])

    def _process(self, pair: FramePair) -> None:
        """촬영을 판정하고 필요하면 계산을 예약한 뒤 화면을 발행한다.

        인자:
            pair: 새로 들어온 동기화 영상 쌍 (FramePair).
        """
        session, state = self.session, self.session_state
        frame = None
        auto_calibrate = False
        banner = self.pub.current_banner()
        if state == SESSION_CAPTURING:
            frame = session.feed(pair)
            with self._lock:
                self._frame = frame.to_dict()
            if frame.captured:
                self.pub.set_banner(f"촬영 완료 · {frame.captured}", f"Captured {frame.captured}", 1.5)
                banner = self.pub.current_banner()
                self._refresh_progress(session)
            auto_calibrate = session.should_auto_calibrate()
        elif state == SESSION_CALIBRATING:
            banner = ("스테레오 캘리브레이션 계산 중", "Calibrating stereo")
        elif state == SESSION_DONE:
            cal = self.last_calibration
            baseline = cal["baseline_mm"]
            verdict = "합격" if cal["passed"] else "불합격"
            banner = (f"베이스라인 {baseline:.2f} mm · {verdict}", f"Baseline {baseline:.2f} mm")
        with self._lock:
            self._last_dt_ms = round(pair.dt_ms, 3)
            self._pair_clock = time.monotonic()
        self.pub.tick()
        self.pub.publish(stereo_render(pair, frame, session, self.stream_width, banner), pair)
        if auto_calibrate and not self._stop.is_set():
            self._start_calibration()

    def start_session(self, left_result: str | None = None, right_result: str | None = None,
                      near_mm: float | None = None, far_mm: float | None = None, force: bool = False,
                      seed: dict | None = None) -> dict:
        """선택한 모노 결과를 검증하고 좌우 보드 가이드 촬영을 시작한다.

        인자:
            left_result: 왼쪽 카메라 모노 결과 버전 (없으면 쌍 사진으로 함께 계산).
            right_result: 오른쪽 카메라 모노 결과 버전.
            near_mm: 이번 촬영의 가까운 작업 거리 (mm). far_mm 와 함께 주어야 하며, 없으면 리그 설정 범위를 쓴다.
            far_mm: 이번 촬영의 먼 작업 거리 (mm).
            force: True 면 중지·완료된 이전 세션을 확인 없이 버린다 (409 확인 뒤 다시 보낼 때).
            seed: 골라서 다시 찍기 정보 {dir, keep, redo, serial... } (start_recapture 가 넘긴다). 일반 촬영이면 None.

        반환:
            촬영을 시작한 뒤의 상태 (status() 와 같음).

        예외:
            ConfirmRequired: 중지했거나 끝난 이전 세션이 있고 force 가 아닐 때.
            ServiceError: 리그 미연결, 이미 진행 중, 작업 거리 값 오류, 모노 결과 불일치, 가이드를 못 만들 때.
        """
        with self._operations:
            if self.rig is None:
                raise ServiceError("먼저 리그를 연결하세요.")
            if self.session_state in (SESSION_CAPTURING, SESSION_CALIBRATING):
                raise ServiceError("이미 스테레오 촬영 또는 계산이 진행 중입니다.")
            working_range = self._distance_range(near_mm, far_mm)
            self._confirm_replace(force)
            profiles = self.rig.profiles
            keys = {"left": left_result, "right": right_result}
            paths = {}
            for role, version in keys.items():
                if version:
                    serial = self._info.get(role, {}).get("serial")
                    if not serial:
                        raise ServiceError(f"{role} 카메라 시리얼을 확인할 수 없습니다.")
                    paths[f"{role}_path"] = self.mono_repo.path(str(serial), version)
            try:
                intrinsics, sources = mono_intrinsics(**paths)
            except (ResultIntegrityError, OSError, ValueError, KeyError, cv2.error) as e:
                raise ServiceError(f"모노 결과를 읽을 수 없습니다: {e}") from e
            for role, source in sources.items():
                if source["camera_serial"] != str(self._info[role]["serial"]):
                    raise ServiceError(f"{role} 모노 결과의 카메라 시리얼이 다릅니다.")
                if tuple(source["image_size"]) != profiles[role].image_size:
                    raise ServiceError(f"{role} 모노 결과와 카메라 해상도가 다릅니다.")

            root = self.data_root / "stereo_captures"
            root.mkdir(parents=True, exist_ok=True)
            stamp = dt.datetime.now()
            out = Path(tempfile.mkdtemp(prefix=stamp.strftime("%Y%m%d_%H%M%S_"), dir=root))
            recapture = None
            try:
                session = StereoSession(self.rig_profile, profiles, self.board, self.calib_cfg, out, intrinsics,
                                        working_range_mm=working_range)
                if seed:
                    recapture = {**seed["source"], **session.seed_from(seed["dir"], seed["keep"], seed["redo"])}
            except (ValueError, ProfileError) as e:
                shutil.rmtree(out, ignore_errors=True)
                raise ServiceError(str(e) if not seed else f"다시 찍기를 준비할 수 없습니다: {e}") from e
            hand = SimulatedHand(session, speed=self.fake_speed) if self.fake else None
            self._refresh_progress(session)
            with self._lock:
                self.session, self._fake_hand = session, hand
                self._mono_sources = sources
                self.session_recapture = recapture
                self.session_state = SESSION_CAPTURING
                self.last_calibration = self._frame = None
            if recapture:
                n = len(recapture["redo_targets"])
                self.pub.set_banner(f"골라서 다시 찍기 시작: {n}곳", f"Recapture {n} targets", 3)
            else:
                self.pub.set_banner("안내에 맞춰 체커보드를 움직이세요", "Follow the checkerboard guide", 3)
        return self.status()

    def start_recapture(self, rig: str, version: str, names: list[str], force: bool = False) -> dict:
        """저장된 스테레오 결과에서 고른 쌍만 다시 찍는 촬영을 시작한다.

        나머지 쌍(계산·검증에 쓴 쌍)은 새 촬영 폴더로 복사해 그대로 쓰고, 고른 위치를 다 찍으면 자동으로 다시 계산해서
        새 버전으로 저장한다. 원래 결과와 같은 작업 거리 범위, 같은 모노 결과(있었다면)를 쓴다.

        인자:
            rig: 결과의 리그 이름.
            version: 결과 버전.
            names: 다시 찍을 쌍 이름들.
            force: True 면 중지·완료된 이전 세션을 확인 없이 버린다.

        반환:
            status() 결과.

        예외:
            ServiceError: 리그가 다르거나, 촬영 폴더가 없거나, 고른 쌍이 없거나 목록에 없을 때.
            FileNotFoundError: 결과 버전이 없을 때.
        """
        from .result_images import stereo_images
        path = self.result_path(rig, version)
        listing = stereo_images(path)
        items = {it["name"]: it for it in listing["items"]}
        redo = list(dict.fromkeys(names or []))
        if not redo:
            raise ServiceError("다시 찍을 쌍을 하나 이상 고르세요.")
        unknown = [n for n in redo if n not in items]
        if unknown:
            raise ServiceError(f"이 결과의 쌍이 아닙니다: {', '.join(unknown)}")
        if not listing["folder_found"]:
            raise ServiceError(f"원래 촬영 폴더를 찾지 못했습니다: {listing['folder']}")
        if self.rig is None or self.rig_profile is None or self.rig_profile.name != rig:
            raise ServiceError(f"이 결과의 리그({rig})를 먼저 연결하세요.")
        try:
            report = json.loads((path / REPORT_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise ServiceError(f"결과 리포트를 읽을 수 없습니다: {e}") from e
        meta = report.get("meta") or {}
        check_same_board(meta.get("board"), self.board)
        serials = report.get("serials") or {}
        for role in ROLES:
            want, got = serials.get(role), str(self._info.get(role, {}).get("serial") or "")
            if want and got and want != got:
                raise ServiceError(f"{role} 카메라가 이 결과를 만든 카메라({want})와 다릅니다.")
        mono = meta.get("mono_results") or {}
        near_far = meta.get("working_range_mm") or [None, None]
        keep = [n for n, it in items.items() if it["status"] in ("used", "holdout") and n not in redo]
        seed = {"dir": listing["folder"], "keep": keep, "redo": redo,
                "source": {"rig": rig, "version": version, "redo": redo}}
        return self.start_session((mono.get("left") or {}).get("version"), (mono.get("right") or {}).get("version"),
                                  near_far[0], near_far[1], force, seed=seed)

    @staticmethod
    def _distance_range(near_mm: float | None, far_mm: float | None) -> tuple[float, float] | None:
        """직접 입력한 작업 거리를 검사한다. 둘 다 비면 None (리그 설정 범위 사용).

        인자:
            near_mm: 가까운 거리 (mm) 또는 None.
            far_mm: 먼 거리 (mm) 또는 None.

        반환:
            (가까운, 먼) 또는 None.

        예외:
            ServiceError: 하나만 입력했거나, 범위를 벗어났거나, 가까운 거리가 먼 거리보다 크거나 같을 때.
        """
        if near_mm is None and far_mm is None:
            return None
        if near_mm is None or far_mm is None:
            raise ServiceError("작업 거리는 가까운 거리와 먼 거리를 둘 다 입력하거나 둘 다 비워 주세요.")
        near, far = float(near_mm), float(far_mm)
        if not (MIN_DISTANCE_MM <= near < far <= MAX_DISTANCE_MM):
            raise ServiceError(f"작업 거리는 {MIN_DISTANCE_MM / 10:.0f}~{MAX_DISTANCE_MM / 10:.0f} cm 안에서 "
                               "가까운 거리가 먼 거리보다 작아야 합니다.")
        return near, far

    def _confirm_replace(self, force: bool) -> None:
        """중지했거나 끝난 이전 세션이 있으면 새 촬영으로 바꾸기 전에 확인을 요구한다.

        인자:
            force: True 면 확인을 건너뛴다.

        예외:
            ConfirmRequired: 이전 세션이 남아 있고 force 가 아닐 때 (웹에서는 409).
        """
        if force or self.session is None:
            return
        n = self.session.n_captured
        if self.session_state == SESSION_STOPPED and n:
            raise ConfirmRequired(f"계산하지 않은 촬영 {n}쌍이 있습니다. 새 촬영을 시작하면 이 쌍들은 "
                                  "계산 목록에서 빠집니다 (사진 파일은 폴더에 남습니다). 새로 시작할까요?")
        if self.session_state == SESSION_DONE:
            raise ConfirmRequired("방금 끝난 촬영 세션이 있습니다. 새 촬영을 시작하면 현재 화면의 진행 정보가 "
                                  "사라집니다 (저장한 결과와 사진은 그대로 남습니다). 새로 시작할까요?")

    def _refresh_progress(self, session: StereoSession) -> None:
        """웹 상태에 필요한 진행률과 촬영 이름의 스냅샷을 만든다.

        인자:
            session: 진행률을 읽을 촬영 세션.
        """
        snapshot = {**session.progress(), "can_calibrate": session.can_calibrate,
                    "captures": [capture["name"] for capture in session.captures]}
        with self._lock:
            self._progress = snapshot

    def stop_session(self) -> dict:
        """촬영을 멈추고 이미 모인 사진 쌍은 계산할 수 있게 남긴다.

        반환:
            멈춘 뒤의 상태 (status() 와 같음). 촬영 중이 아니면 ServiceError.
        """
        with self._operations:
            self._capturing()
            with self._lock:
                self.session_state = SESSION_STOPPED
                self._frame = None
        return self.status()

    def _capturing(self) -> StereoSession:
        """촬영 가능한 상태의 현재 세션을 반환한다.

        반환:
            지금 촬영 중인 세션. 촬영 중이 아니면 ServiceError.
        """
        if self.session_state != SESSION_CAPTURING or self.session is None:
            raise ServiceError("스테레오 촬영을 먼저 시작하세요.")
        return self.session

    def skip(self) -> dict:
        """현재 가이드 목표를 건너뛰고 진행 상태를 갱신한다.

        반환:
            다음 목표로 넘어간 뒤의 상태 (status() 와 같음).
        """
        with self._operations:
            session = self._capturing()
            session.skip()
            self._refresh_progress(session)
        return self.status()

    def force_capture(self) -> dict:
        """현재 동기화 쌍을 정밀 검출한 뒤 수동 촬영으로 추가한다.

        반환:
            저장한 뒤의 상태 (status() 와 같음). 영상 쌍이 없거나 시각 차가 크거나 보드를 검출하지 못하면 ServiceError.
        """
        with self._operations:
            session = self._capturing()
            pair = self.pub.latest_raw()
            if self.rig is None or pair is None:
                raise ServiceError("동기화된 영상 쌍이 아직 없습니다.")
            if pair.dt_ms > session.max_dt_ms:
                raise ServiceError("좌우 영상의 시각 차가 허용 범위를 넘었습니다.")
            name = session.capture(pair, force=True)
            if not name:
                raise ServiceError("두 화면에서 체커보드를 정밀하게 검출하지 못했습니다.")
            self._refresh_progress(session)
            self.pub.set_banner(f"수동 촬영 · {name}", f"Manual capture {name}", 1.5)
        return self.status()

    def capture_raw(self, scene_id: str, pattern_state: str = "on", kind: str = "scene", notes: str = "",
                    working_distance_mm: float | None = None, target_ids: list[str] | None = None,
                    projector_id: str | None = None, empty_table_id: str | None = None) -> dict:
        """지금 보이는 최신 동기 쌍을 체커보드 검출 없이 원본 그대로 저장한다 (촬영 세션 상태와 무관).

        인자:
            scene_id: 장면 이름 (폴더 이름).
            pattern_state: on / off.
            kind: scene (물체 장면) 또는 empty_table (빈 작업대).
            notes: 메모. working_distance_mm: 대략적 거리. target_ids: 대상 ID. projector_id: 패턴 광원.
            empty_table_id: 참조한 빈 작업대 세트 이름.

        반환:
            {saved: {...저장 정보}, pairs: 최근 목록}.

        예외:
            ServiceError: 리그가 없거나 새 영상 쌍이 없거나, 입력이 올바르지 않을 때.
        """
        with self._lock:
            rig, pair, info = self.rig, self.pub.latest_raw(), dict(self._info)
            age = time.monotonic() - self._pair_clock
            profile = self.rig_profile
        if rig is None:
            raise ServiceError("스테레오 리그가 연결되어 있지 않습니다.")
        if pair is None or age > RAW_PAIR_MAX_AGE_S:
            raise ServiceError("최근 영상 쌍이 없습니다. 두 카메라 영상이 들어오는지 확인하세요.")
        if self._max_pair_dt(profile) is not None and pair.dt_ms > self._max_pair_dt(profile):
            raise ServiceError("좌우 영상의 시각 차가 허용 범위를 넘었습니다. 잠시 뒤 다시 누르세요.")
        try:
            with self._raw_lock:
                saved = save_raw_pair(self.pairs_root, scene_id, pair, info, rig_name=profile.name,
                                      results_root=self.results_root, kind=kind, pattern_state=pattern_state,
                                      working_distance_mm=working_distance_mm, target_ids=target_ids,
                                      notes=notes, projector_id=projector_id, empty_table_id=empty_table_id,
                                      max_pair_dt_ms=self._max_pair_dt(profile))
        except (ValueError, OSError) as e:
            raise ServiceError(f"원본 쌍을 저장하지 못했습니다: {e}") from e
        self.pub.set_banner(f"원본 쌍 저장 · {saved['scene_id']} {saved['pair']['pattern_state']}",
                            f"Raw pair saved {saved['scene_id']}", 1.5)
        return {"saved": {k: saved[k] for k in ("scene_id", "kind", "pair_index", "warnings")}
                          | {"files": saved["pair"]["files"], "pair_id": saved["pair"]["pair_id"]},
                "pairs": self.raw_pairs()}

    @staticmethod
    def _max_pair_dt(profile: RigProfile | None) -> float | None:
        """리그 설정의 짝 허용 시각 차 (ms).

        인자:
            profile: 연결된 리그 설정.

        반환:
            ms 또는 None.
        """
        sync = getattr(profile, "sync", None)
        return float(sync.max_pair_dt_ms) if sync is not None and hasattr(sync, "max_pair_dt_ms") else None

    def raw_pairs(self, limit: int = 60) -> dict:
        """저장된 원본 쌍 목록과 저장 폴더를 반환한다.

        인자:
            limit: 최대 개수.

        반환:
            {root, items}.
        """
        return {"root": str(self.pairs_root), "items": list_raw_pairs(self.pairs_root, limit)}

    def raw_pair_file(self, kind: str, scene_id: str, name: str) -> Path:
        """저장된 원본 파일 하나의 경로 (미리보기용).

        인자:
            kind: scene / empty_table. scene_id: 장면 이름. name: 파일 이름.

        반환:
            경로.

        예외:
            ServiceError: 이름이 올바르지 않을 때. FileNotFoundError: 파일이 없을 때.
        """
        try:
            return pair_file_path(self.pairs_root, kind, scene_id, name)
        except ValueError as e:
            raise ServiceError(str(e)) from e

    def calibrate_now(self) -> dict:
        """수동 계산을 백그라운드에서 시작하고 즉시 상태를 반환한다.

        반환:
            계산을 시작한 직후의 상태 (status() 와 같음). 세션이 없거나 쌍이 부족하면 ServiceError.
        """
        with self._operations:
            if not self.session or self.session_state not in (SESSION_CAPTURING, SESSION_STOPPED):
                raise ServiceError("계산할 스테레오 촬영 세션이 없습니다.")
            if not self.session.can_calibrate:
                raise ServiceError(f"최소 {self.session.min_pairs}쌍이 필요합니다.")
            self._start_calibration()
        return self.status()

    def _start_calibration(self) -> None:
        """세션을 계산 전용 상태로 전환하고 작업 스레드를 시작한다."""
        session, previous = self.session, self.session_state
        session.mark_auto_calibrated()
        serials = {r: str(self._info.get(r, {}).get("serial") or "") for r in ROLES}
        meta = {"rig": self.rig_profile.to_dict(), "board": self.board.to_dict(),
                "profiles": {r: session.profiles[r].to_dict() for r in ROLES},
                "mono_results": self._mono_sources, "session_dir": str(session.out_dir),
                "working_range_mm": list(session.working_range_mm),
                "calibration_config": self.calib_cfg, "source": "web", "fake": self.fake}
        if self.session_recapture:
            meta["recapture_of"] = {k: self.session_recapture[k] for k in ("rig", "version", "redo")}
        with self._lock:
            self.session_state = SESSION_CALIBRATING
            self.last_calibration = None
        self._calibration = threading.Thread(target=self._calibrate_worker,
                                             args=(session, serials, meta, previous),
                                             name="stereo-calibration", daemon=True)
        self._calibration.start()

    def _calibrate_worker(self, session: StereoSession, serials: dict, meta: dict, previous: str) -> None:
        """상태 잠금 없이 계산하고 재촬영을 요청하거나 버전 결과를 저장한다.

        인자:
            session: 계산할 촬영 세션.
            serials: 결과에 적을 {역할: 카메라 시리얼}.
            meta: 결과의 report.json 에 함께 남길 정보.
            previous: 계산에 실패하면 되돌아갈 세션 상태.
        """
        try:
            # CALIBRATING 상태에서는 이 스레드만 세션과 촬영 목록을 변경한다.
            report = session.calibrate()
            pending = sum(t.recapture and not t.done for t in session.targets)
            info = {**report.result.summary(), "passed": report.passed, "recapture": pending,
                    "removed": len(report.outlier.removed), "saved": None}
            next_state = SESSION_CAPTURING if pending else SESSION_DONE
            if pending:
                info["message"] = (f"계산은 끝났지만 오차가 큰 사진을 빼면 화면 구역이 {pending}곳 비어서 결과를 저장하지 않았습니다. "
                                   "촬영을 다시 시작했습니다. 안내하는 위치를 다시 찍거나, 포기하려면 '현재 목표 건너뛰기' 후 "
                                   "'지금 계산'을 누르세요.")
                self.pub.set_banner(f"재촬영이 필요한 위치 {pending}곳 (결과 미저장)",
                                    f"{pending} targets need recapture (not saved)", 8)
            else:
                path = save_stereo_result(report, self.results_root, session.rig.name, serials, meta=meta)
                info["saved"] = {"rig": session.rig.name, "version": path.name}
                self.pub.set_banner("보정 결과를 저장했습니다", "Calibration saved", 5)
        except Exception as e:
            log.exception("스테레오 캘리브레이션 실패")
            info, next_state = {"error": str(e)}, previous
            self.pub.set_banner(f"계산 실패 · {e}", "Calibration failed", 8)
        with self._operations:
            self._refresh_progress(session)
            with self._lock:
                self.last_calibration = info
                self.session_state = next_state
                self._frame = None

    def status(self) -> dict:
        """장치, 촬영, 짝 통계와 마지막 결과의 현재 스냅샷을 반환한다.

        반환:
            {rig, state, session, frame, recapture, intrinsics, last_calibration, banner}. 웹 화면이 그대로 쓴다.
        """
        with self._lock:
            rig = self.rig
            banner = self.pub.current_banner()
            pairing = rig.pairer.stats() if rig else None
            warning = None
            counts = stream = None
            if rig is not None:
                stream = rig.stream_stats() if hasattr(rig, "stream_stats") else None
                counts = rig.frame_counts() if hasattr(rig, "frame_counts") else None
                warning = pairing_warning(time.monotonic() - self._pair_clock, counts,
                                          self._info.get("sync_mode"), pairing)
                if stream and stream["trigger_error"]:
                    warning = f"트리거 전송 오류가 발생했습니다. {stream['trigger_error']}"
            working = getattr(getattr(self.rig_profile, "rig", None), "working_range_mm", None)
            return {"rig": {"connected": rig is not None, "name": getattr(self.rig_profile, "name", None),
                            "info": self._info, "error": self._error, "fps": round(self.pub.fps, 1),
                            "frame_counts": counts, "stream": stream,
                            "last_rejected_dt_ms": getattr(rig.pairer, "last_rejected_dt_ms", None) if rig else None,
                            "pairing": pairing, "dt_ms": self._last_dt_ms, "warning": warning,
                            "working_range_mm": list(working) if working else None},
                    "state": self.session_state, "session": self._progress, "frame": self._frame,
                    "recapture": self.session_recapture,
                    "intrinsics": {role: source["version"] for role, source in self._mono_sources.items()},
                    "last_calibration": self.last_calibration, "banner": banner[0] if banner else None}

    def session_images(self, name: str) -> tuple[Path, Path]:
        """현재 세션에서 촬영한 쌍의 두 이미지 경로를 반환한다.

        인자:
            name: 촬영 쌍 이름 (상태의 captures 에 있는 것).

        반환:
            (왼쪽 경로, 오른쪽 경로). 없거나 이름 형식이 다르면 FileNotFoundError.
        """
        with self._lock:
            session, progress = self.session, self._progress
        if not PAIR_NAME.fullmatch(name) or not session or not progress or name not in progress["captures"]:
            raise FileNotFoundError(name)
        paths = tuple(session.out_dir / f"{name}_{role}.png" for role in ("L", "R"))
        if not all(p.is_file() and not p.is_symlink() for p in paths):
            raise FileNotFoundError(name)
        return paths

    def result_path(self, rig: str, version: str) -> Path:
        """지정한 스테레오 결과 버전의 폴더를 반환한다 (없거나 이름이 이상하면 FileNotFoundError).

        인자:
            rig: 리그 이름.
            version: 결과 버전 (날짜_시간).

        반환:
            결과 버전 폴더 경로.
        """
        return self.results_repo.path(rig, version)

    def _read_result(self, rig: str, version: str) -> dict:
        """무결성을 검사하고 정상 결과만 읽는다.

        인자:
            rig: 리그 이름.
            version: 결과 버전 (날짜_시간).

        반환:
            행렬·시리얼·검증 지표를 담은 결과 (dict). 저장 뒤에 파일이 바뀌었으면 오류를 낸다.
        """
        return self.results_repo.load(rig, version, verify=True)

    def results(self) -> list[dict]:
        """저장된 버전의 합격 여부와 무결성을 최신순으로 반환한다.

        반환:
            결과 버전마다 요약 하나를 담은 목록 (최신순).
        """
        return self.results_repo.rows()

    def result_detail(self, rig: str, version: str) -> dict:
        """결과 행렬, 검증 지표, 검사 상태와 다운로드할 파일 목록을 반환한다.

        인자:
            rig: 리그 이름.
            version: 결과 버전 (날짜_시간).

        반환:
            {rig, version, files, integrity, ...결과 값}. 무결성 검사에 실패하면 값 대신 integrity_error 에 이유를 담는다.
        """
        files = self.results_repo.files(rig, version)
        out = {"rig": rig, "version": version, "files": files}
        try:
            result = self._read_result(rig, version)
        except READ_ERRORS as e:
            return {**out, "integrity": False, "integrity_error": str(e)}
        result.pop("path")
        return {**out, **jsonable(result), "integrity": True}

    def rectify_preview(self, rig: str, version: str, width: int):
        """무결성과 리그 일치를 검증하고 실시간 정렬 JPEG를 만드는 함수를 반환한다.

        인자:
            rig: 리그 이름.
            version: 적용할 결과 버전 (날짜_시간).
            width: 좌우를 합친 가로 크기 (px).

        반환:
            마지막 화면 번호를 주면 (새 번호, JPEG) 를 돌려주는 함수. 리그가 연결되지 않았거나 시리얼·해상도가 다르면 ServiceError.
        """
        try:
            result = self._read_result(rig, version)
        except FileNotFoundError:
            raise
        except READ_ERRORS as e:
            raise ServiceError(f"스테레오 결과를 읽을 수 없습니다: {e}") from e
        with self._lock:
            camera, info = self.rig, self._info
        if camera is None or info.get("rig") != rig or self.pub.latest_raw() is None:
            raise ServiceError("이 결과를 만든 리그의 동기화 영상이 필요합니다.")
        if any(str(info.get(r, {}).get("serial") or "") != result["serials"][r] for r in ROLES):
            raise ServiceError("저장된 결과와 현재 리그의 카메라 시리얼이 다릅니다.")
        size = result["image_size"]
        if any(camera.profiles[r].image_size != size for r in ROLES):
            raise ServiceError("저장된 결과와 현재 영상의 해상도가 다릅니다.")
        maps = tuple(cv2.initUndistortRectifyMap(result[f"K{i}"], result[f"D{i}"], result[f"R{i}"],
                                                result[f"P{i}"], size, cv2.CV_16SC2)
                     for i in (1, 2))

        def next_jpeg(after_id: int) -> tuple[int, bytes | None]:
            """같은 리그의 새 영상 쌍을 정렬하고 수평선을 겹친 JPEG를 반환한다.

            인자:
                after_id: 이미 받은 화면 번호. 이보다 새로운 쌍을 기다린다.

            반환:
                (화면 번호, JPEG 바이트). 새 쌍이 없으면 JPEG 자리는 None.
            """
            fid, pair = self.pub.wait_raw(after_id)
            if self.rig is not camera:
                raise ServiceError("정렬 미리보기 중 리그 연결이 바뀌었습니다.")
            if pair is None or fid == after_id:
                return fid, None
            vis = alignment_preview(pair, maps, width)
            ok, jpeg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, self.pub.jpeg_quality])
            return fid, jpeg.tobytes() if ok else None

        return next_jpeg
