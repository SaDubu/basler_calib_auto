"""모노 가이드 촬영 세션 관리 (CalibService 에서 떼어 낸 부분).

카메라 연결·영상 처리·결과 조회는 CalibService 가 하고, 촬영 세션의 시작·중지·다시 찍기·작업 거리·강제 촬영·
캘리브레이션 계산과 결과 저장은 이 SessionController 가 한다. 세션 상태는 여기 있고, 잠금은 CalibService 의
잠금(host._lock)을 같이 쓴다 (영상 처리 스레드와 같은 세션을 다루므로).

    svc = CalibService(fake=True)
    svc.sessions.start_session(distance_mm=1000)   # svc.start_session(...) 과 같다
    svc.sessions.status_dict()                     # 웹 상태의 session 부분
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import logging
import re
import shutil
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from calib import save_result
from calib.capture_policy import FrameState, GuidedSession
from calib.guide import min_working_distance
from core import FakeCamera, ProfileError
from .errors import ServiceError
from .settings_service import check_same_board

if TYPE_CHECKING:   # 순환 import 없이 타입만 쓴다
    from .service import CalibService

log = logging.getLogger(__name__)

SESSION_IDLE = "idle"              # 세션 없음 (미리보기만)
SESSION_CAPTURING = "capturing"    # 가이드 촬영 중
SESSION_CALIBRATING = "calibrating"
SESSION_DONE = "done"              # 결과 저장 완료
SESSION_STOPPED = "stopped"        # 사용자가 중지


class SessionController:
    """모노 가이드 촬영 세션 하나의 상태와 동작. CalibService 가 하나 만들어 self.sessions 로 쓴다."""

    def __init__(self, host: "CalibService"):
        """세션 상태를 비운 채로 만든다.

        인자:
            host: 카메라·설정·잠금·안내 문구를 가진 CalibService.
        """
        self.host = host  # 카메라·프로파일·보드·기준값·잠금을 가진 서비스
        self.session: GuidedSession | None = None  # 현재(또는 마지막) 가이드 세션
        self.session_distance_mm: float | None = None  # 현재 세션의 가이드 작업 거리 (mm, None 이면 board_fill 사용)
        self.session_state = SESSION_IDLE  # 세션 단계: idle / capturing / calibrating / done / stopped
        self.session_started: str | None = None  # 세션 시작 시각 (ISO 문자열)
        self.session_recapture: dict[str, Any] | None = None  # 골라서 다시 찍기 세션이면 원래 결과와 고른 사진
        self.last_state: FrameState | None = None  # 마지막 프레임 판정 결과 (FrameState)
        self.last_calibration: dict[str, Any] | None = None  # 마지막 계산 요약 (rms, coverage, passed, saved ...)
        self._min_distance_cache: tuple | None = None  # (프로파일, 보드, 기울기) → 최소 작업 거리 (mm)
        self._fake_hand = None  # 임시 카메라 세션의 가상의 손 (SimulatedHand)

    def reset(self) -> None:
        """세션 관련 상태를 모두 비운다 (카메라/프로파일을 바꿀 때)."""
        self.session, self.session_state, self.last_state = None, SESSION_IDLE, None
        self.last_calibration, self._fake_hand = None, None

    @property
    def busy(self) -> bool:
        """촬영 중이거나 계산 중인지.

        반환:
            그렇다면 True.
        """
        return self.session_state in (SESSION_CAPTURING, SESSION_CALIBRATING)

    def start_session(self, distance_mm: float | None = None) -> dict:
        """새 촬영 폴더를 만들고 GuidedSession 을 시작한다. 임시(가짜) 카메라면 가상의 손을 붙여 자동으로 따라가게 한다.

        인자:
            distance_mm: 카메라~보드 작업 거리 (mm). 주면 이 거리에 맞게 가이드(주황 윤곽) 크기를 정한다.
                None 이면 calibration.yaml 의 guide.working_distance_mm (그것도 없으면 board_fill) 을 쓴다.

        반환:
            status() 결과.

        예외:
            ServiceError: 카메라 미연결, 이미 촬영 중, 또는 거리가 허용 범위(최소 거리 ~ 20000 mm) 밖.

        사용 예:
            svc.start_session(distance_mm=1000)
            while svc.status()['state'] != 'done': time.sleep(1)
        """
        with self.host._lock:
            self._check_can_start()
            out = self._new_capture_dir()
            cfg = self._session_config(distance_mm)
            try:
                session = GuidedSession(self.host.profile, self.host.board, cfg, out)
            except (ValueError, ProfileError) as e:
                raise ServiceError(f"가이드를 만들 수 없습니다: {e}") from e
            self._install_session(session, cfg, None)
            log.info("세션 시작: %s", out)
        return self.host.status()

    def _check_can_start(self) -> None:
        """새 세션을 시작할 수 있는지 확인한다 (잠금 안에서 부른다).

        예외:
            ServiceError: 카메라 미연결 또는 이미 촬영·계산 중.
        """
        if self.host.cam is None:
            raise ServiceError(f"카메라가 연결되어 있지 않습니다: {self.host.camera_error}")
        if self.session_state in (SESSION_CAPTURING, SESSION_CALIBRATING):
            raise ServiceError("이미 촬영 중입니다.")

    def _new_capture_dir(self) -> Path:
        """새 촬영 폴더 경로 (data/captures/<시각>, 이미 있으면 _2, _3 ...). 폴더는 세션이 만든다.

        반환:
            폴더 경로.
        """
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = self.host.data_root / "captures" / ts
        n = 1
        while out.exists():
            n += 1
            out = self.host.data_root / "captures" / f"{ts}_{n}"
        return out

    def _session_config(self, distance_mm: float | None) -> dict:
        """이번 세션의 기준값 (거리를 주면 가이드 작업 거리를 바꾼 사본).

        인자:
            distance_mm: 작업 거리 (mm) 또는 None.

        반환:
            calibration.yaml 사본.

        예외:
            ServiceError: 거리가 허용 범위 밖일 때.
        """
        cfg = copy.deepcopy(self.host.calib_cfg)
        if distance_mm is not None:
            distance_mm = self._check_distance(distance_mm)
            cfg.setdefault("guide", {})["working_distance_mm"] = distance_mm
        return cfg

    def _install_session(self, session: GuidedSession, cfg: dict, recapture: dict | None) -> None:
        """만든 세션을 현재 세션으로 걸고 촬영 상태로 바꾼다 (잠금 안에서 부른다).

        인자:
            session: 새 GuidedSession.
            cfg: 이 세션의 기준값.
            recapture: 골라서 다시 찍기 정보 (일반 세션이면 None).
        """
        self.session = session
        self.session_recapture = recapture
        self.session_distance_mm = cfg.get("guide", {}).get("working_distance_mm")
        if isinstance(self.host.cam, FakeCamera):
            from calib.simulate import SimulatedHand
            self._fake_hand = SimulatedHand(session, seed=None, speed=self.host.fake_speed)
        self.session_state = SESSION_CAPTURING
        self.session_started = dt.datetime.now().isoformat(timespec="seconds")
        self.last_state = None
        self.last_calibration = None
        if recapture:
            n = len(recapture["redo_targets"])
            self.host._set_banner(f"골라서 다시 찍기 시작: {n}곳", f"Recapture {n} targets", 3.0)
        else:
            self.host._set_banner("가이드 촬영 시작", "Guided capture started", 2.0)

    def start_recapture(self, serial: str, version: str, names: list[str],
                        distance_mm: float | None = None) -> dict:
        """저장된 결과에서 고른 사진만 다시 찍는 세션을 시작한다. 나머지 사진은 새 촬영 폴더로 복사해 그대로 쓰고,
        고른 위치를 다 찍으면 자동으로 다시 계산해서 새 결과 버전으로 저장한다 (원래 결과와 사진은 그대로 둔다).

        인자:
            serial: 결과의 카메라 시리얼.
            version: 결과 버전.
            names: 다시 찍을 사진 이름들 (결과 화면의 촬영 사진 목록에 있는 이름).
            distance_mm: 가이드 작업 거리 (mm). None 이면 원래 촬영 때 거리 (기록이 없으면 기본값).

        반환:
            status() 결과.

        예외:
            ServiceError: 카메라가 다르거나, 촬영 폴더가 없거나, 고른 사진이 없거나 목록에 없을 때, 이미 촬영 중일 때.
            FileNotFoundError: 결과 버전이 없을 때.
        """
        from .result_images import mono_images
        path = self.host.result_path(serial, version)
        listing = mono_images(path)
        items = {it["name"]: it for it in listing["items"]}
        redo = list(dict.fromkeys(names or []))
        if not redo:
            raise ServiceError("다시 찍을 사진을 하나 이상 고르세요.")
        unknown = [n for n in redo if n not in items]
        if unknown:
            raise ServiceError(f"이 결과의 사진이 아닙니다: {', '.join(unknown)}")
        if not listing["folder_found"]:
            raise ServiceError(f"원래 촬영 폴더를 찾지 못했습니다: {listing['folder']}")
        try:
            meta = (json.loads((path / "report.json").read_text(encoding="utf-8")).get("meta") or {})
        except (OSError, ValueError):
            meta = {}
        if distance_mm is None:
            distance_mm = meta.get("guide_distance_mm")
        keep = [n for n, it in items.items() if it["status"] == "used" and n not in redo]
        with self.host._lock:
            self._check_can_start()
            if self.host.camera_serial() != serial:
                raise ServiceError(f"이 결과는 다른 카메라({serial})의 결과입니다. 그 카메라를 연결한 뒤 다시 하세요.")
            out = self._new_capture_dir()
            cfg = self._session_config(distance_mm)
            profile, board = self.host.profile, self.host.board
        cam_meta = meta.get("camera") or {}
        if cam_meta.get("width") and (cam_meta["width"], cam_meta.get("height")) != tuple(profile.image_size):
            raise ServiceError("결과를 만든 영상 크기와 지금 카메라 설정의 영상 크기가 다릅니다.")
        check_same_board(meta.get("board"), board)
        try:
            # 사진 검출은 몇 초 걸릴 수 있어 잠금 밖에서 한다 (영상 갱신이 멈추지 않게)
            session = GuidedSession(profile, board, cfg, out)
            seeded = session.seed_from(listing["folder"], keep, redo)
        except (ValueError, ProfileError) as e:
            if out.exists() and not any(out.glob("*.png")):
                shutil.rmtree(out, ignore_errors=True)
            raise ServiceError(f"다시 찍기를 준비할 수 없습니다: {e}") from e
        with self.host._lock:
            self._check_can_start()
            self._install_session(session, cfg, {"serial": serial, "version": version, "redo": redo, **seeded})
            log.info("골라서 다시 찍기 시작: %s (원래 %s/%s, 다시 %s)", out, serial, version, redo)
        return self.host.status()

    def stop_session(self) -> dict:
        """촬영을 중지한다 (찍은 사진과 세션은 남아서, 최소 장수 이상이면 캘리브레이션 가능).

        반환:
            status() 결과.

        예외:
            ServiceError: 계산 중일 때.
        """
        with self.host._lock:
            if self.session_state == SESSION_CALIBRATING:
                raise ServiceError("계산 중에는 중지할 수 없습니다.")
            if self.session is not None and self.session_state == SESSION_CAPTURING:
                self.session_state = SESSION_STOPPED
                self._fake_hand = None
                self.host._set_banner("세션 중지", "Session stopped", 2.0)
        return self.host.status()

    def _require_capturing(self) -> GuidedSession:
        """촬영 중인 세션을 돌려준다. 없으면 ServiceError.

        반환:
            GuidedSession.

        예외:
            ServiceError: 촬영 중이 아닐 때.
        """
        if self.session is None or self.session_state != SESSION_CAPTURING:
            raise ServiceError("진행 중인 촬영 세션이 없습니다.")
        return self.session

    def set_guide_distance(self, distance_mm: float | None) -> dict:
        """촬영 중인 세션의 가이드 작업 거리를 바꾼다. 가이드(주황 윤곽)가 바로 새 크기로 다시 그려진다.

        인자:
            distance_mm: 카메라~보드 작업 거리 (mm, 최소 거리~20000). None 이면 설정 파일 값.

        반환:
            status() 결과.

        예외:
            ServiceError: 촬영 중이 아니거나 거리가 범위 밖일 때.
        """
        if distance_mm is None:
            distance_mm = self.host.calib_cfg.get("guide", {}).get("working_distance_mm")
        if distance_mm is not None:
            distance_mm = self._check_distance(distance_mm)
        with self.host._lock:
            try:
                self._require_capturing().set_distance(distance_mm)
            except ValueError as e:
                raise ServiceError(str(e)) from e
            self.session_distance_mm = distance_mm
            self.last_state = None
        log.info("가이드 작업 거리 변경: %s mm", distance_mm)
        return self.host.status()

    def min_distance_mm(self) -> float | None:
        """지금 프로파일·보드로 모든 가이드 목표가 화면에 들어가는 최소 작업 거리 (mm). 근사 K 를 못 만들면 None.

        반환:
            mm 또는 None. (프로파일·보드·기울기 각도가 같으면 다시 계산하지 않는다)
        """
        tilt = float(self.host.calib_cfg.get("guide", {}).get("tilt_deg", 30.0))
        key = (self.host.profile.name, self.host.profile.image_size, self.host.profile.lens.focal_length_mm,
               self.host.profile.sensor.pixel_size_um, self.host.board.name, self.host.board.inner_cols,
               self.host.board.inner_rows, self.host.board.square_mm, tilt)
        if self._min_distance_cache and self._min_distance_cache[0] == key:
            return self._min_distance_cache[1]
        try:
            d = min_working_distance(self.host.board, self.host.profile.approx_camera_matrix(),
                                     self.host.profile.image_size, tilt_deg=tilt)
        except ProfileError:
            d = None
        self._min_distance_cache = (key, d)
        return d

    def _check_distance(self, distance_mm: float) -> float:
        """입력한 작업 거리가 쓸 수 있는 범위(최소 거리 ~ 20000 mm)인지 확인한다.

        인자:
            distance_mm: 작업 거리 (mm).

        반환:
            float 로 바꾼 거리 (mm).

        예외:
            ServiceError: 범위 밖일 때 (최소 거리를 cm 로 알려준다).
        """
        d = float(distance_mm)
        lo = self.min_distance_mm() or 100.0
        if not (d == d) or d < lo or d > 20000.0:   # d == d: NaN 걸러내기
            raise ServiceError(f"작업 거리는 {np.ceil(lo / 10):.0f}~2000 cm 사이로 입력하세요 "
                               f"(이 렌즈·보드로는 {np.ceil(lo / 10):.0f} cm 보다 가까우면 가이드가 화면에 들어가지 않습니다): "
                               f"{d / 10:g} cm")
        return d

    def skip(self) -> dict:
        """현재 목표를 건너뛴다.

        반환:
            status() 결과.

        예외:
            ServiceError: 촬영 중이 아닐 때.
        """
        with self.host._lock:
            self._require_capturing().skip()
        return self.host.status()

    def force_capture(self) -> dict:
        """판정과 상관없이 지금 프레임을 저장한다 (보드가 완전히 검출되어야 함).

        반환:
            status() 결과.

        예외:
            ServiceError: 촬영 중이 아니거나, 프레임이 없거나, 보드가 완전히 검출되지 않을 때.
        """
        with self.host._lock:
            sess = self._require_capturing()
            frame = self.host.cam.latest_frame()[1] if self.host.cam is not None else None
            if frame is None:
                raise ServiceError("프레임이 없습니다.")
            name = sess.capture(frame)
            if not name:
                raise ServiceError("보드가 완전히 검출되지 않아 저장하지 않았습니다.")
            self.host._set_banner(f"강제 촬영: {name}", f"Forced: {name}", 1.5)
        return self.host.status()

    def calibrate_now(self, wait: bool = False) -> dict:
        """지금까지 찍은 사진으로 캘리브레이션을 시작한다. wait=True 면 끝날 때까지 기다린다.

        인자:
            wait: True 면 계산이 끝날 때까지 기다린다.

        반환:
            status() 결과.

        예외:
            ServiceError: 세션이 없거나 최소 장수 미달.
        """
        with self.host._lock:
            sess = self.session
            if sess is None or self.session_state not in (SESSION_CAPTURING, SESSION_STOPPED):
                raise ServiceError("캘리브레이션할 촬영 세션이 없습니다.")
            if not sess.can_calibrate:
                raise ServiceError(f"최소 {sess.min_images}장이 필요합니다 (현재 {sess.n_captured}장).")
            sess.mark_auto_calibrated()
            th = self._start_calibration()
        if wait:
            th.join()
        return self.host.status()

    def _start_calibration(self) -> threading.Thread:
        """계산은 별도 스레드에서 (스트림이 멈추지 않게).

        반환:
            시작한 계산 스레드.
        """
        prev = self.session_state
        self.session_state = SESSION_CALIBRATING
        th = threading.Thread(target=self._calibrate_worker, args=(prev,), name="calibrate",
                              daemon=True)
        th.start()
        return th

    def _calibrate_worker(self, prev_state: str) -> None:
        """계산 스레드 본체: 이상치 제거 캘리브레이션 → 재촬영이 필요하면 촬영으로 돌아가고,
        아니면 합격 판정과 사용한 설정을 함께 결과 버전으로 저장한다.

        인자:
            prev_state: 계산 전 세션 상태 (실패하면 이 상태로 돌아간다).
        """
        sess = self.session
        try:
            with self.host._lock:
                rep = sess.calibrate()
            r = rep.result
            cov_cfg, acc = self.host.calib_cfg["coverage"], self.host.calib_cfg["acceptance"]
            passed = bool(r.rms <= acc["max_rms_px"] and rep.coverage >= cov_cfg["min_coverage"])
            info: dict[str, Any] = {"rms": round(float(r.rms), 4), "coverage": round(rep.coverage, 4),
                                    "removed": len(rep.removed), "recapture": len(rep.recapture),
                                    "n_images": len(r.image_names), "passed": passed,
                                    "saved": None}
            if rep.recapture:
                with self.host._lock:
                    self.session_state = SESSION_CAPTURING
                self.host._set_banner(f"RMS {r.rms:.3f}px · 재촬영 {len(rep.recapture)}개 필요 (빨간 칸)",
                                 f"RMS {r.rms:.3f}px, recapture {len(rep.recapture)}", 6.0)
            else:
                serial = self.host.camera_serial()
                meta = {"profile": self.host.profile.to_dict(), "board": self.host.board.to_dict(),
                        "camera": self.host._cam_info, "camera_settings": self.host._camera_settings(),
                        "calibration_config": self.host.calib_cfg, "acceptance": acc, "passed": passed,
                        "session_dir": str(sess.out_dir), "session_started": self.session_started,
                        "guide_distance_mm": self.session_distance_mm, "source": "web"}
                if self.session_recapture:
                    meta["recapture_of"] = {k: self.session_recapture[k] for k in ("serial", "version", "redo")}
                path = save_result(r, self.host.results_root, serial, meta=meta,
                                   extra_report=rep.to_dict())
                info["saved"] = {"serial": serial, "version": path.name}
                with self.host._lock:
                    self.session_state = SESSION_DONE
                    self._fake_hand = None
                self.host._set_banner(f"완료! RMS {r.rms:.3f}px · 제거 {len(rep.removed)}장 · 저장됨",
                                 f"Done. RMS {r.rms:.3f}px, saved", 3600)
                log.info("결과 저장: %s", path)
            self.last_calibration = info
        except Exception as e:
            log.exception("캘리브레이션 실패")
            self.last_calibration = {"error": str(e)}
            with self.host._lock:
                self.session_state = prev_state if prev_state != SESSION_CALIBRATING else SESSION_STOPPED
            self.host._set_banner(f"캘리브레이션 실패: {e}", "Calibration failed", 10.0)


    def session_image(self, name: str) -> Path:
        """세션 사진 파일 경로 (rejected/ 포함). 이름 형식이 맞는 것만 허용해서 다른 경로 접근을 막는다.

        인자:
            name: 사진 파일 이름.

        반환:
            파일 경로.

        예외:
            FileNotFoundError: 세션이 없거나, 이름 형식이 틀리거나, 파일이 없을 때.
        """
        sess = self.session
        if sess is None or not re.fullmatch(r"[\w.\-]+\.png", name):
            raise FileNotFoundError(name)
        for p in (sess.out_dir / name, sess.out_dir / "rejected" / name):
            if p.is_file():
                return p
        raise FileNotFoundError(name)
