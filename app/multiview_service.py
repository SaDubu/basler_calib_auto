"""멀티 뷰 서비스: 카메라 최대 8대를 동시에 열어 1 / 2 / 4 / 6 / 8 칸 격자 화면으로 보여준다.

- 영상 받기는 기존 Camera / FakeCamera 의 스트림을 그대로 쓴다 (core.MultiCamera).
- 카메라별 설정은 기존 카메라 프로파일(config/cameras/*.yaml)을 그대로 쓰고, 칸마다 프로파일을 바꾸거나
  노출·게인을 지금 연결에만 바꿀 수 있다 (프로파일 파일은 수정하지 않는다).
- 화면 보내기는 모노·스테레오와 같은 FramePublisher + MJPEG 스트림을 쓴다.

효율 (카메라 grab 부담 줄이기):
    1) 카메라마다 프레임 속도 상한(multiview.max_fps)을 걸어 GigE 대역폭과 PC 색 변환 부담을 줄인다.
    2) 화면 합성은 preview_fps 로만 하고, 새 프레임이 온 칸만 다시 축소한다.
    3) 합친 한 장을 한 번만 JPEG 로 만들어 MJPEG 하나로 보낸다 (브라우저 연결 수 제한 회피).
    4) 원본 해상도 영상은 요청할 때만(칸별 스냅샷) 인코딩한다.

칸별 실행 제어 (core.MultiCamera): 칸마다 실행/정지, 실행 방식(연속·주기·수동·외부 신호), 시작 지연, fps.
트리거로 찍는 칸은 '자동 저장'을 켜면 새로 찍힌 장마다 데이터셋에 저장한다 (app/autosave.py AutoSaver).
"""
from __future__ import annotations

import datetime as dt
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from calib.guide import generate_targets
from core import (CONFIG_DIR, MAX_CAMERAS, RUN_MODE_TYPES, TRIGGER_LINES, CameraError, CameraSlot, MultiCamera,
                  ProfileError, RunStatus, discover_cameras, list_profiles, load_app_config, load_board)
from core.multi import value_for_count
from .autosave import AutoSaver
from .grid import GAP, GRID_SIZES, GridComposer, TileLabel, grid_cells, grid_layout
from .service import ServiceError
from .streaming import FramePublisher

log = logging.getLogger(__name__)

DEFAULTS = {"stream_width": 1600, "max_fps": 10.0, "preview_fps": 10.0}  # app.yaml multiview 기본값


class MultiViewService:
    """멀티 뷰의 중심 객체. 카메라 묶음(MultiCamera)을 열고, 합성 스레드가 격자 화면을 만들어 공개한다."""

    def __init__(self, fake: bool = False, config_dir: Path = CONFIG_DIR, board_name: str | None = None,
                 jpeg_quality: int = 80, stream_width: int | None = None, max_fps: float | None = None,
                 preview_fps: float | None = None):
        """설정(app.yaml 의 multiview)을 읽고 상태를 준비한다. 카메라는 connect() 에서 연다.

        인자:
            fake: True 면 실제 카메라 검색 없이 연습용 가상 카메라(최대 8대)만 쓴다.
            config_dir: 설정 폴더.
            board_name: 가상 카메라가 그릴 보드 이름 (None 이면 app.yaml 의 active_board).
            jpeg_quality: 웹 영상 JPEG 품질.
            stream_width: 합친 화면 가로 크기 (None 이면 app.yaml multiview.stream_width).
            max_fps: 카메라별 프레임 속도 상한 (None 이면 app.yaml multiview.max_fps, 0 이면 상한 없음).
            preview_fps: 화면 갱신 속도 (None 이면 app.yaml multiview.preview_fps).
        """
        self.fake = fake  # 연습 모드 (가상 카메라)
        self.config_dir = Path(config_dir)  # 설정 폴더
        app_cfg = load_app_config(self.config_dir)
        cfg = {**DEFAULTS, **(app_cfg.get("multiview") or {})}
        self.board_name = board_name or app_cfg.get("active_board")  # 가상 카메라용 보드 이름
        self.stream_width = int(stream_width or cfg["stream_width"])  # 합친 화면 가로 (px)
        mf = cfg["max_fps"] if max_fps is None else max_fps
        self.max_fps = float(mf) if mf else None  # 카메라별 프레임 속도 상한 (None = 프로파일 값 그대로)
        self.preview_fps = max(1.0, float(preview_fps or cfg["preview_fps"]))  # 화면 갱신 속도 상한
        # {카메라 수: GigE 패킷 간 지연(틱)}. 여러 대가 한 네트워크 카드를 나눠 쓸 때 패킷 손실을 막는다
        self.inter_packet_delay: dict[int, int] | None = cfg.get("inter_packet_delay") or None
        # {카메라 수: 프레임 속도 상한}. 여러 대가 나눠 쓰는 대역폭에 맞춰 max_fps 보다 더 낮출 때 쓴다
        self.max_fps_by_count: dict[int, int] | None = cfg.get("max_fps_by_count") or None
        self.pub: FramePublisher[None] = FramePublisher(jpeg_quality)  # 화면 JPEG 공개
        self.composer = GridComposer(self.stream_width)  # 격자 합성기

        self.group: MultiCamera | None = None  # 열린 카메라 묶음 (없으면 None)
        self.layout: int | None = None  # 사용자가 고른 칸 수 (None = 카메라 수로 자동)
        self.focus: int | None = None  # 크게 볼 칸 번호 (None = 격자 전체)
        self.selected: int | None = None  # 설정 패널에서 고른 칸 번호 (테두리 강조)
        self.error: str | None = None  # 마지막 연결 오류
        self._lock = threading.RLock()  # group / 화면 상태 보호
        self._stop = threading.Event()  # 합성 스레드 종료 신호
        self._worker: threading.Thread | None = None  # 합성 스레드
        self._fps: dict[int, tuple[int, float, float]] = {}  # 칸 → (지난 프레임 번호, 지난 시각, 받은 fps)
        self._board = None  # 가상 카메라용 보드 (처음 쓸 때 읽음)
        self._last_key: tuple | None = None  # 지난 화면의 칸별 프레임 번호 (바뀐 것이 있을 때만 다시 공개)
        # 수집(라벨링용 저장) 연결: create_app 이 채운다. None 이면 저장 기능을 쓸 수 없다
        self.image_sink: Callable[[np.ndarray, dict], str] | None = None  # (사진, 촬영 정보) → 사진 ID
        self.calibration_lookup: Callable[[str], str | None] | None = None  # 시리얼 → 사용 중인 캘리브레이션 버전
        self.autosaver = AutoSaver(self._lock, self._autosave_group, self._save_auto)  # 자동 저장 스레드와 현황

    # ================================================================== 시작 / 종료
    def start(self) -> None:
        """합성 스레드를 시작한다 (카메라는 열지 않는다. 멀티 뷰는 사용자가 고를 때만 연결)."""
        if self._worker is not None:
            return
        self._stop.clear()
        self._worker = threading.Thread(target=self._run, name="multiview", daemon=True)
        self._worker.start()
        self.autosaver.start()

    def stop(self) -> None:
        """합성 스레드를 멈추고 카메라를 모두 닫는다."""
        self._stop.set()
        if self._worker is not None:
            self._worker.join(timeout=3)
            self._worker = None
        self.autosaver.stop()
        self._close_group()

    # ================================================================== 장치
    def devices(self) -> dict:
        """고를 수 있는 카메라 목록 (연습 모드면 가상 카메라 8대).

        반환:
            {devices: [...], pylon_error, max_cameras, selected: [지금 열린 장치 ID]}.
        """
        found = discover_cameras(include_pylon=not self.fake, config_dir=self.config_dir,
                                 practice_count=MAX_CAMERAS)
        with self._lock:
            open_ids = [s.device.get("id") for s in self.group.slots] if self.group else []
        return {**found, "max_cameras": MAX_CAMERAS, "selected": open_ids}

    def owns_devices(self) -> bool:
        """카메라를 쥐고 있는지 (모드 전환 관리자가 쓴다).

        반환:
            열린 묶음이 있으면 True.
        """
        with self._lock:
            return self.group is not None

    def _fake_kwargs(self, index: int, device: dict) -> dict:
        """가상 카메라 칸마다 다른 자리에 보드를 고정해서 보여주는 FakeCamera 인자.

        인자:
            index: 칸 번호.
            device: 장치 dict (쓰지 않음).

        반환:
            FakeCamera 생성자 인자 dict (board, seed, pose_provider, reuse_same_pose).
        """
        if self._board is None:
            self._board = load_board(self.board_name, self.config_dir)
        holder: dict[str, Any] = {}

        def pose():
            """이 칸 가상 카메라의 고정 보드 자세 (처음 부를 때 카메라 프로파일로 계산).

            반환:
                (rvec, tvec).
            """
            if "pose" not in holder:
                cam = self.group.slots[index].cam if self.group else None
                if cam is None:   # 아직 칸에 등록되기 전이면 빈 화면
                    return None
                prof = cam.profile
                targets = generate_targets(self._board, prof.approx_camera_matrix(), prof.image_size)
                t = targets[(index * 7) % len(targets)]
                holder["pose"] = (np.asarray(t.rvec, float), np.asarray(t.tvec, float))
            return holder["pose"]

        return {"board": self._board, "seed": index, "pose_provider": pose, "reuse_same_pose": True}

    def fps_limit_for(self, count: int) -> float | None:
        """카메라 수에 맞는 프레임 속도 상한: max_fps 와 max_fps_by_count 표 값 중 작은 값.

        인자:
            count: 여는 카메라 수.

        반환:
            상한 (fps). 둘 다 없으면 None (프로파일 값 그대로).
        """
        limits = [v for v in (self.max_fps, value_for_count(self.max_fps_by_count, count)) if v]
        return float(min(limits)) if limits else None

    def connect(self, device_ids: list[str], profiles: dict[str, str] | None = None) -> dict:
        """고른 카메라들(최대 8대)을 연다. 이미 열린 묶음이 있으면 닫고 새로 연다.

        인자:
            device_ids: 장치 ID 목록 (화면 칸 순서).
            profiles: {장치 ID: 프로파일 이름} (선택, 없으면 장치에 맞는 프로파일 자동).

        반환:
            status().

        예외:
            ServiceError: 고른 카메라가 없거나 8대를 넘거나, 목록에 없거나, 한 대도 못 열었을 때.
        """
        ids = [str(d) for d in device_ids if d]
        if not ids:
            raise ServiceError("멀티 뷰로 볼 카메라를 하나 이상 고르세요.")
        if len(ids) > MAX_CAMERAS:
            raise ServiceError(f"멀티 뷰는 최대 {MAX_CAMERAS}대까지 볼 수 있습니다 (고른 수: {len(ids)}).")
        known = {d["id"]: d for d in discover_cameras(include_pylon=not self.fake, config_dir=self.config_dir,
                                                       practice_count=MAX_CAMERAS)["devices"]}
        missing = [i for i in ids if i not in known]
        if missing:
            raise ServiceError(f"목록에 없는 카메라입니다: {', '.join(missing)}")
        for name in (profiles or {}).values():
            if name and name not in list_profiles(self.config_dir):
                raise ServiceError(f"없는 프로파일입니다: {name}")
        with self._lock:
            self._close_group()
            try:
                group = MultiCamera([known[i] for i in ids], config_dir=self.config_dir,
                                    max_fps=self.fps_limit_for(len(ids)),
                                    profiles=profiles, fake_kwargs_for=self._fake_kwargs,
                                    inter_packet_delay=self.inter_packet_delay)
                self.group = group   # 가상 카메라 자세 계산이 group 을 참조하므로 먼저 둔다
                group.open()
                group.start_stream()
            except (CameraError, ProfileError) as e:
                self._close_group()
                self.error = str(e)
                raise ServiceError(str(e)) from e
            self.error = None
            self.focus = self.selected = None
            if self.layout is not None and self.layout < len(ids):
                self.layout = None
        log.info("멀티 뷰 연결: %d대", len(ids))
        return self.status()

    def disconnect(self, force: bool = False) -> dict:  # noqa: ARG002
        """모든 카메라를 닫는다 (멀티 뷰는 저장할 세션이 없어 확인 없이 닫는다).

        인자:
            force: 다른 모드와 같은 인터페이스를 위한 인자 (쓰지 않음).

        반환:
            status().
        """
        with self._lock:
            self._close_group()
            self.error = None
        return self.status()

    def _close_group(self) -> None:
        """열린 묶음을 닫고 화면 캐시를 비운다."""
        with self._lock:
            group, self.group = self.group, None
            self.focus = self.selected = None
            self._fps.clear()
            self.autosaver.reset()
            self._last_key = None
            self.composer.forget()
        if group is not None:
            group.close()
        self.pub.clear()

    def _require_group(self) -> MultiCamera:
        """열린 묶음 (없으면 ServiceError).

        반환:
            MultiCamera.

        예외:
            ServiceError: 멀티 뷰가 연결되어 있지 않을 때.
        """
        if self.group is None:
            raise ServiceError("멀티 뷰가 연결되어 있지 않습니다.")
        return self.group

    def _check_index(self, index: int) -> int:
        """칸 번호 확인.

        인자:
            index: 칸 번호 (0 부터).

        반환:
            같은 번호.

        예외:
            ServiceError: 없는 번호일 때.
        """
        group = self._require_group()
        if not 0 <= index < len(group.slots):
            raise ServiceError(f"없는 칸 번호입니다: {index + 1}")
        return index

    # ================================================================== 칸별 설정
    def reopen(self, index: int, profile: str | None = None) -> dict:
        """칸 하나를 다시 연다 (끊긴 카메라 재연결, 또는 프로파일 바꾸기).

        인자:
            index: 칸 번호.
            profile: 바꿀 프로파일 이름 (None 이면 그대로, '' 이면 자동 선택으로).

        반환:
            status().

        예외:
            ServiceError: 칸 번호·프로파일이 잘못되었을 때.
        """
        if profile and profile not in list_profiles(self.config_dir):
            raise ServiceError(f"없는 프로파일입니다: {profile}")
        with self._lock:
            self._check_index(index)
            slot = self.group.open_slot(index, profile_name=profile)
            self._fps.pop(index, None)
            self._last_key = None  # 다음 합성 때 바로 다시 그린다
        if slot.error:
            raise ServiceError(f"{index + 1}번 칸을 열지 못했습니다: {slot.error}")
        return self.status()

    def set_camera(self, index: int, exposure_us: float | None = None, gain_db: float | None = None) -> dict:
        """칸 하나의 노출·게인을 지금 연결에만 바꾼다 (프로파일 파일은 그대로).

        인자:
            index: 칸 번호.
            exposure_us: 노출 시간 (µs, 선택).
            gain_db: 게인 (dB, 선택).

        반환:
            status().

        예외:
            ServiceError: 칸이 없거나 열려 있지 않거나 값이 범위 밖일 때.
        """
        if exposure_us is not None and not 10 <= exposure_us <= 10_000_000:
            raise ServiceError("노출은 10 ~ 10,000,000 µs 사이로 입력하세요.")
        if gain_db is not None and not 0 <= gain_db <= 48:
            raise ServiceError("게인은 0 ~ 48 dB 사이로 입력하세요.")
        with self._lock:
            self._check_index(index)
            try:
                if exposure_us is not None:
                    self.group.set_exposure(index, exposure_us)
                if gain_db is not None:
                    self.group.set_gain(index, gain_db)
            except CameraError as e:
                raise ServiceError(str(e)) from e
            self._last_key = None  # 다음 합성 때 바로 다시 그린다
        return self.status()

    def _with_group(self, action: Callable[[MultiCamera], Any]) -> dict:
        """묶음에 할 일을 잠금 안에서 하고 카메라 오류를 ServiceError 로 바꾼 뒤 status() 를 돌려준다.

        인자:
            action: 묶음을 받아 일을 하는 함수 (예: lambda g: g.start_slot(1)).

        반환:
            status().

        예외:
            ServiceError: 연결이 없거나 칸 번호·값이 잘못되었거나 카메라가 거부했을 때.
        """
        with self._lock:
            group = self._require_group()
            try:
                action(group)
            except CameraError as e:
                raise ServiceError(str(e)) from e
            self._last_key = None  # 다음 합성 때 바로 다시 그린다
        return self.status()

    def _targets(self, indexes: list[int] | None) -> list[int]:
        """칸 번호 목록을 확인한다 (None 이면 모든 칸).

        인자:
            indexes: 칸 번호 목록 또는 None.

        반환:
            확인한 칸 번호 목록.
        """
        group = self._require_group()
        return list(range(len(group.slots))) if indexes is None else [self._check_index(i) for i in indexes]

    def set_run(self, index: int, settings: dict[str, Any]) -> dict:
        """칸 하나의 실행 방식(연속/주기/수동/외부 신호, fps, 간격, 시작 지연, 자동 저장)을 바꾼다.
        실행 중이면 새 방식으로 다시 시작한다 (시작 지연부터 다시 셈). 지금 연결에만 적용.

        인자:
            index: 칸 번호.
            settings: RunSettings 항목 dict (빠진 항목·None 은 지금 값 그대로, fps 0 은 자동).

        반환:
            status().
        """
        with self._lock:
            self._check_index(index)
            changes = {k: v for k, v in settings.items() if v is not None}
            if "fps" in settings and not settings.get("fps"):
                changes["fps"] = None   # 0 / 빈 값 = 자동 (프로파일과 상한 중 작은 값)
            try:
                run = self.group.slots[index].run.updated(**changes)
            except CameraError as e:
                raise ServiceError(str(e)) from e
            if run.autosave and self.image_sink is None:
                raise ServiceError("데이터셋 저장 기능이 연결되어 있지 않아 자동 저장을 켤 수 없습니다.")
            self.autosaver.reset(index)
            return self._with_group(lambda g: g.configure_slot(index, run))

    def start_slots(self, indexes: list[int] | None = None) -> dict:
        """칸들을 실행한다 (None 이면 모든 칸). 칸마다 자기 시작 지연 뒤에 찍기 시작한다.

        인자:
            indexes: 칸 번호 목록.

        반환:
            status().
        """
        with self._lock:
            targets = self._targets(indexes)
            return self._with_group(lambda g: [g.start_slot(i) for i in targets])

    def stop_slots(self, indexes: list[int] | None = None) -> dict:
        """칸들을 멈춘다 (카메라는 열어 둔 채, None 이면 모든 칸).

        인자:
            indexes: 칸 번호 목록.

        반환:
            status().
        """
        with self._lock:
            targets = self._targets(indexes)
            return self._with_group(lambda g: [g.stop_slot(i) for i in targets])

    def trigger(self, index: int) -> dict:
        """칸 하나에 지금 한 장 찍기 신호를 보낸다 (방식이 한 장 찍기를 허용할 때).

        인자:
            index: 칸 번호.

        반환:
            status().
        """
        with self._lock:
            self._check_index(index)
            return self._with_group(lambda g: g.trigger_slot(index))

    def set_view(self, layout: int | None = None, focus: int | None = None, selected: int | None = None) -> dict:
        """화면 배치를 바꾼다: 칸 수(자동 또는 1/2/4/6/8), 한 칸 크게 보기, 고른 칸 강조.

        인자:
            layout: 칸 수 (None 또는 0 = 카메라 수로 자동). 카메라 수보다 작으면 오류.
            focus: 크게 볼 칸 번호 (-1 또는 None = 격자 전체).
            selected: 설정 패널에서 고른 칸 번호 (-1 또는 None = 없음).

        반환:
            status().

        예외:
            ServiceError: 지원하지 않는 칸 수, 카메라 수보다 적은 칸 수, 없는 칸 번호.
        """
        with self._lock:
            n = len(self.group.slots) if self.group else 0
            if layout:
                if layout not in GRID_SIZES:
                    raise ServiceError(f"칸 수는 {', '.join(map(str, GRID_SIZES))} 중 하나입니다.")
                if layout < n:
                    raise ServiceError(f"카메라 {n}대를 {layout}칸에 다 넣을 수 없습니다.")
            self.layout = layout or None
            for name, value in (("focus", focus), ("selected", selected)):
                if value is None or value < 0:
                    setattr(self, name, None)
                else:
                    self._check_index(value)
                    setattr(self, name, value)
            self._last_key = None  # 다음 합성 때 바로 다시 그린다
        return self.status()

    # ================================================================== 화면 합성
    def _cells(self, n: int) -> int:
        """지금 쓸 칸 수 (한 칸 크게 보기 > 사용자가 고른 칸 수 > 카메라 수로 자동).

        인자:
            n: 카메라 수.

        반환:
            칸 수.
        """
        if self.focus is not None:
            return 1
        return self.layout or grid_cells(max(1, n))

    def _measure_fps(self, frames: list[tuple[int, np.ndarray | None]]) -> None:
        """칸별 받은 프레임 속도를 잰다 (프레임 번호 증가량 / 시간, 지수 이동 평균).

        인자:
            frames: 칸 순서대로 (프레임 번호, 이미지).
        """
        now = time.monotonic()
        for i, (fid, _img) in enumerate(frames):
            prev = self._fps.get(i)
            if prev is None:
                self._fps[i] = (fid, now, 0.0)
                continue
            pid, pt, fps = prev
            if now - pt >= 1.0:
                inst = (fid - pid) / (now - pt)
                self._fps[i] = (fid, now, inst if fps == 0 else 0.6 * fps + 0.4 * inst)

    def _labels(self) -> list[TileLabel]:
        """칸별 글자 (번호·이름·시리얼, fps·해상도, 오류).

        반환:
            TileLabel 목록 (칸 순서).
        """
        out = []
        for slot in self.group.slots:
            fps = self._fps.get(slot.index, (0, 0, 0.0))[2]
            size = f"{slot.info.get('width')}x{slot.info.get('height')}" if slot.info else ""
            exp = slot.profile.acquisition.exposure_us if slot.profile else None
            detail = f"{fps:4.1f} fps · {size}" + (f" · {exp:g} µs" if exp else "") if slot.ok else ""
            run = self.group.run_status(slot.index)
            if run.state in ("stopped", "waiting"):
                detail = run.text
            elif run.state == "running" and run.can_trigger:   # 트리거로 찍는 칸은 장 수를 보여 준다
                detail = f"{run.text} · {size}"
            out.append(TileLabel(title=f"{slot.index + 1} · {slot.device.get('name') or ''} · {slot.device.get('serial')}",
                                 detail=detail, error=slot.error, selected=self.selected == slot.index))
        return out

    def _placeholder(self) -> np.ndarray:
        """연결 전 안내 화면 (빈 격자).

        반환:
            BGR 이미지.
        """
        msg = self.error or "오른쪽에서 카메라를 고르고 '멀티 뷰 연결'을 누르세요 (최대 8대)."
        return self.composer.compose([(0, None)], [TileLabel(title="멀티 뷰", error=msg)], cells=1)

    def render(self, force: bool = True) -> np.ndarray | None:
        """지금 화면 한 장을 만든다. force=False 면 새 프레임이 온 칸이 없을 때 합성을 건너뛴다 (CPU 절약).

        인자:
            force: True 면 변화가 없어도 만든다.

        반환:
            BGR 이미지, 건너뛰었으면 None.
        """
        with self._lock:
            group = self.group
            if group is None:   # 안내 화면은 바뀔 일이 적으므로 1초에 한 번만 다시 그린다
                if not force and self._last_key == ():
                    return None
                self._last_key = ()
                return self._placeholder()
            for idx in group.check_lost():
                log.error("멀티 뷰 %d번 카메라 끊김: %s", idx + 1, group.slots[idx].error)
            frames = group.latest_frames()
            self._measure_fps(frames)
            key = tuple(f for f, _ in frames)
            if not force and key == self._last_key:
                return None
            self._last_key = key
            order = [self.focus] if self.focus is not None else None
            return self.composer.compose(frames, self._labels(), cells=self._cells(len(frames)), order=order)

    def _run(self) -> None:
        """합성 스레드: preview_fps 간격으로 새 프레임이 있으면 격자를 다시 만들어 공개한다.
        연결이 없으면 1초마다 안내 화면을 공개한다.
        """
        period = 1.0 / self.preview_fps
        last_pub = 0.0
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                # 새 프레임이 있을 때만 보내되, 영상이 멈춰도(끊김 표시·설정 변경 등) 1초마다는 갱신한다
                vis = self.render(force=t0 - last_pub >= 1.0)
                if vis is not None:
                    self.pub.publish(vis, None)
                    self.pub.tick()
                    last_pub = t0
            except Exception:
                log.exception("멀티 뷰 화면 합성 오류")
            self._stop.wait(max(0.0, period - (time.monotonic() - t0)))

    # ================================================================== 수집 (라벨링용 저장)
    def capture(self, note: str = "", indexes: list[int] | None = None) -> dict:
        """정상인 칸들의 최신 원본 프레임을 데이터셋에 한꺼번에 저장한다 (같은 묶음 ID 로).

        촬영 정보: 카메라 시리얼·모델·프로파일·노출·게인·픽셀 포맷, 칸 번호, 프레임 번호, 사용 중인 캘리브레이션 버전, 메모,
        프레임 시각 (captured_at = 그 프레임을 PC 가 받은 시각, frame_recv_ns, camera_timestamp),
        묶음 안 시각 차이 group_spread_ms (카메라끼리 동기 촬영이 아니라 각자 최신 프레임이므로 이 값만큼 어긋날 수 있다).

        인자:
            note: 메모 (선택).
            indexes: 저장할 칸 번호 (None 이면 정상인 칸 모두).

        반환:
            {group_id, saved: [{index, item_id}], skipped: [{index, reason}], spread_ms}.

        예외:
            ServiceError: 연결이 없거나 저장 기능이 연결되지 않았거나 저장할 영상이 하나도 없을 때.
        """
        if self.image_sink is None:
            raise ServiceError("데이터셋 저장 기능이 연결되어 있지 않습니다.")
        with self._lock:
            group = self._require_group()
            targets = list(range(len(group.slots))) if indexes is None else [self._check_index(i) for i in indexes]
            shots = []
            for i in targets:
                slot = group.slots[i]
                fid, img, recv_ns, cam_ts = slot.latest_frame_meta()
                shots.append((slot, group.run_status(i), fid, img, recv_ns, cam_ts))
        group_id = uuid.uuid4().hex[:12]
        saved, skipped = [], []
        # 받은 시각(monotonic)을 벽시계 시각으로 바꾸는 기준
        wall_ns, mono_ns = time.time_ns(), time.monotonic_ns()
        good = [s for s in shots if s[0].ok and s[3] is not None]
        recvs = [s[4] for s in good if s[4]]
        spread_ms = round((max(recvs) - min(recvs)) / 1e6, 1) if len(recvs) > 1 else 0.0
        for slot, run, fid, img, recv_ns, cam_ts in shots:   # 파일 쓰기는 잠금 밖에서 (화면 합성을 막지 않게)
            if not slot.ok or img is None:
                skipped.append({"index": slot.index, "reason": slot.error or "영상 없음"})
                continue
            meta = self._frame_meta(slot, run, fid, recv_ns, cam_ts, group_id, note, (wall_ns, mono_ns))
            meta["group_spread_ms"] = spread_ms
            saved.append({"index": slot.index, "item_id": self.image_sink(img, meta)})
        if not saved:
            raise ServiceError("저장할 영상이 없습니다 (" + ", ".join(f"{s['index'] + 1}번: {s['reason']}" for s in skipped) + ")")
        log.info("멀티 뷰 수집: %d장 (묶음 %s, 칸 사이 시각 차 %.1f ms)", len(saved), group_id, spread_ms)
        return {"group_id": group_id, "saved": saved, "skipped": skipped, "spread_ms": spread_ms}

    def _frame_meta(self, slot: CameraSlot, run: RunStatus, fid: int, recv_ns: int, cam_ts: int, group_id: str,
                    note: str, clock: tuple[int, int]) -> dict[str, Any]:
        """저장할 사진 한 장의 촬영 정보.

        인자:
            slot: 칸.
            run: 그 칸의 실행 상태 (실행 방식, 찍은 장 수).
            fid: 프레임 번호.
            recv_ns: PC 가 받은 시각 (time.monotonic_ns 기준).
            cam_ts: 카메라 타임스탬프 tick.
            group_id: 묶음 ID.
            note: 메모.
            clock: (벽시계 ns, monotonic ns) 같은 순간에 잰 짝 (받은 시각을 벽시계로 바꾸는 기준).

        반환:
            촬영 정보 dict.
        """
        wall_ns, mono_ns = clock
        serial = str(slot.info.get("serial") or slot.device.get("serial"))
        acq = slot.profile.acquisition
        meta = {"camera_serial": serial, "camera_model": slot.info.get("model"), "profile": slot.profile.name,
                "exposure_us": acq.exposure_us, "gain_db": acq.gain_db, "pixel_format": acq.pixel_format,
                "slot": slot.index, "device_id": slot.device.get("id"), "frame_id": fid,
                "group_id": group_id, "simulated": bool(slot.device.get("placeholder")), "note": note[:300],
                "frame_recv_ns": int(recv_ns), "camera_timestamp": int(cam_ts),
                "run_mode": run.mode, "trigger_count": run.triggers,
                "calibration_version": self.calibration_lookup(serial) if self.calibration_lookup else None}
        if recv_ns:
            frame_wall = dt.datetime.fromtimestamp((wall_ns - (mono_ns - recv_ns)) / 1e9)
            meta["captured_at"] = frame_wall.isoformat(timespec="milliseconds")
        return meta

    def _autosave_group(self) -> MultiCamera | None:
        """자동 저장기가 볼 묶음 (저장 기능이 연결되지 않았으면 None). 서비스 잠금 안에서 불린다.

        반환:
            MultiCamera 또는 None.
        """
        return self.group if self.image_sink is not None else None

    def _save_auto(self, slot: CameraSlot, fid: int, img: np.ndarray, recv_ns: int, cam_ts: int) -> None:
        """자동 저장 한 장: 촬영 정보를 만들어 데이터셋에 쓴다 (자동 저장 스레드에서, 잠금 밖).

        인자:
            slot: 칸.
            fid: 프레임 번호.
            img: 사진.
            recv_ns: PC 가 받은 시각 (time.monotonic_ns 기준).
            cam_ts: 카메라 타임스탬프 tick.
        """
        sink = self.image_sink
        if sink is None:
            return
        with self._lock:
            group = self.group
            run = group.run_status(slot.index) if group is not None else None
        if run is None:
            return
        meta = self._frame_meta(slot, run, fid, recv_ns, cam_ts, f"auto-{slot.index + 1}", "자동 저장",
                                (time.time_ns(), time.monotonic_ns()))
        sink(img, meta)

    # ================================================================== 조회
    def snapshot_jpeg(self, index: int, width: int | None = None) -> bytes:
        """칸 하나의 최신 원본 프레임을 JPEG 로 (나중에 라벨링·저장 기능이 쓸 수 있는 원본 접근 통로).

        인자:
            index: 칸 번호.
            width: 줄일 가로 크기 (None 이면 원본 크기).

        반환:
            JPEG 바이트.

        예외:
            ServiceError: 칸이 없거나 아직 영상이 없을 때.
        """
        with self._lock:
            self._check_index(index)
            _fid, img = self.group.slots[index].latest_frame()
        if img is None:
            raise ServiceError(f"{index + 1}번 칸에 아직 영상이 없습니다.")
        if width and width < img.shape[1]:
            img = cv2.resize(img, (int(width), int(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise ServiceError("JPEG 인코딩에 실패했습니다.")
        return jpg.tobytes()

    def status(self) -> dict:
        """화면(웹)에 보낼 상태.

        반환:
            {connected, fake, max_cameras, grid_sizes, layout, cells, cols, rows, focus, selected,
             max_fps, inter_packet_delay, preview_fps, display_fps, error, slots: [...], profiles: [...], run_modes, trigger_lines,
             tiles: [{index, x, y, w, h}]}.
        """
        with self._lock:
            group = self.group
            n = len(group.slots) if group else 0
            cells = self._cells(n) if n else 1
            cols, rows = grid_layout(cells)
            slots = []
            if group:
                for s in group.slots:
                    d = group.slot_summary(s.index)
                    d["fps"] = round(self._fps.get(s.index, (0, 0, 0.0))[2], 1)
                    d["incomplete"] = int(getattr(s.cam, "incomplete_frames", 0)) if s.cam else 0
                    sv = self.autosaver.stats(s.index)
                    d["autosave_saved"], d["autosave_skipped"] = sv["saved"], sv["skipped"]
                    d["autosave_error"] = sv["error"]
                    slots.append(d)
            return {
                "connected": group is not None, "fake": self.fake, "max_cameras": MAX_CAMERAS,
                "grid_sizes": list(GRID_SIZES), "layout": self.layout, "cells": cells, "cols": cols, "rows": rows,
                "focus": self.focus, "selected": self.selected,
                # 연결 중이면 카메라 수에 맞춰 실제로 건 상한·패킷 간 지연, 아니면 설정값
                "max_fps": group.max_fps if group else self.max_fps,
                "inter_packet_delay": group.shared_delay if group else None,
                "preview_fps": self.preview_fps, "display_fps": round(self.pub.fps, 1), "error": self.error,
                "slots": slots, "profiles": list_profiles(self.config_dir),
                "run_modes": {k: m.to_dict() for k, m in RUN_MODE_TYPES.items()}, "trigger_lines": list(TRIGGER_LINES), "tiles": self._tiles(cells, n),
            }

    def _tiles(self, cells: int, n: int) -> list[dict[str, Any]]:
        """화면 안에서 각 카메라 칸의 위치 (웹이 칸 위에 제어 버튼을 겹쳐 놓을 때 쓴다).

        인자:
            cells: 칸 수.
            n: 카메라 수.

        반환:
            [{index, x, y, w, h}] (합친 화면 크기에 대한 비율 0~1).
        """
        if not n:
            return []
        order = [self.focus] if self.focus is not None else list(range(n))
        cols, _ = grid_layout(cells)
        cw, ch = self.composer.cell_size(cells)
        W, H = self.composer.canvas_size(cells)
        return [{"index": idx, "x": (pos % cols) * (cw + GAP) / W, "y": (pos // cols) * (ch + GAP) / H,
                 "w": cw / W, "h": ch / H} for pos, idx in enumerate(order)]
