"""가이드 기반 자동 촬영 판정 (UI 와 분리).

OpenCV 창(app/guided.py)과 나중의 웹 UI 가 같은 로직을 쓴다.

    session = GuidedSession(profile, board, calib_cfg, out_dir)
    while ...:
        state = session.feed(frame)      # 판정 결과 + 안내 문구, 조건을 만족하면 자동 촬영
        draw(state)
    report = session.calibrate()        # 이상치 제거 + 재촬영 요청까지
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from core.profile import BoardSpec, CameraProfile
from .evaluate import OutlierReport, calibrate_with_outlier_removal
from .guide import GuideTarget, generate_targets, random_capture_order
from .patterns import detect_checkerboard
# 판정 데이터·판정기는 스테레오와 공유하므로 view_check.py 에 있다 (기존 import 경로 호환을 위해 다시 내보냄)
from .view_check import DEFAULT_GUIDE_CFG, Check, Cues, FrameState, ViewChecker  # noqa: F401

log = logging.getLogger(__name__)
_TARGET_RE = re.compile(r"_t(\d+)_")
_INDEX_RE = re.compile(r"^(?:img|pair)_(\d+)_")


def target_id_from_name(name: str) -> int | None:
    """가이드 촬영 사진 이름에서 목표 번호를 꺼낸다 (예: 'img_003_t02_front.png' → 2).

    인자:
        name: 사진(또는 쌍) 이름.

    반환:
        목표 번호, 가이드 없이 찍은 사진이면 None.
    """
    m = _TARGET_RE.search(name)
    return int(m.group(1)) if m else None


def name_index(name: str) -> int:
    """사진(또는 쌍) 이름의 일련번호 (예: 'img_003_t02_front.png' → 3, 없으면 0).

    인자:
        name: 이름.

    반환:
        번호.
    """
    m = _INDEX_RE.match(name)
    return int(m.group(1)) if m else 0

class GuidedSession:
    """가이드 촬영 세션. 목표 목록을 만들고, 프레임마다 판정해서 조건이 맞으면 자동 저장하고,
    다 모이면 이상치 제거까지 포함한 캘리브레이션을 한다. 화면(UI)과 분리되어 있다.
    """
    def __init__(self, profile: CameraProfile, board: BoardSpec, calib_cfg: dict,
                 out_dir: str | Path, approx_K: np.ndarray | None = None,
                 rng: np.random.Generator | None = None):
        """프로파일·보드·기준값으로 가이드 목표(3x3 위치 x 5포즈)를 만들고 촬영 폴더를 준비한다.

        인자:
            profile: 카메라 프로파일 (CameraProfile). None 이면 기본값/현재 값을 쓴다.
            board: 체커보드 사양 (BoardSpec: 내부 코너 수, 칸 크기 mm).
            calib_cfg: calibration.yaml 내용 (load_calibration_config()).
            out_dir: 사진과 session.json 을 저장할 폴더 (없으면 만든다).
            approx_K: 가이드·자세 추정용 카메라 행렬. None 이면 프로파일의 근사 행렬.
            rng: 기울임 촬영 순서를 섞을 난수 생성기. None 이면 세션마다 새로 섞는다 (테스트에서는 시드를 고정).

        예외:
            ProfileError: 렌즈 초점거리가 없어 근사 행렬을 못 만들 때.
        """
        self.profile = profile  # 카메라 프로파일 (해상도, 근사 K 계산용)
        self.board = board  # 체커보드 사양
        self.cfg = calib_cfg  # calibration.yaml 전체
        self.gcfg = {**DEFAULT_GUIDE_CFG, **(calib_cfg.get("guide") or {})}  # 가이드 기준값 (기본값 + calibration.yaml 의 guide)
        self.out_dir = Path(out_dir)  # 사진·session.json 저장 폴더
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.K = approx_K if approx_K is not None else profile.approx_camera_matrix()  # 가이드·자세 추정용 카메라 행렬 (근사)
        self.image_size = profile.image_size  # (가로, 세로) px
        self.targets = generate_targets(  # 가이드 목표 목록 (GuideTarget 45개)
            board, self.K, self.image_size,
            grid=(self.gcfg["grid_cols"], self.gcfg["grid_rows"]),
            tilt_deg=self.gcfg["tilt_deg"], board_fill=self.gcfg["board_fill"],
            distance_mm=self.gcfg.get("working_distance_mm"))
        self.order = random_capture_order(  # 찍는 순서 (목표 id 목록: 정면 전부 → 기울임 무작위)
            self.targets, rng if rng is not None else np.random.default_rng())
        cap = calib_cfg["capture"]
        self.target_images = int(cap["target_images"])  # 목표 촬영 장수 (도달하면 자동 계산)
        self.min_images = int(cap["min_images"])  # 캘리브레이션 최소 장수
        self.view = ViewChecker(board, self.K, self.image_size, self.gcfg, calib_cfg)  # 화면 판정기 (정지 이력 포함)
        self.captures: list[dict] = []     # {name, target_id, corners}
        self.current: GuideTarget | None = None  # 지금 맞춰야 할 목표 (없으면 None = 모든 목표 끝)
        self.last_report: OutlierReport | None = None  # 마지막 캘리브레이션 리포트
        self._cooldown_until = 0.0  # 이 시각 전에는 자동 촬영 안 함 (연속 촬영 방지)
        self.revision = 0  # 사진을 저장할 때마다 +1 (장수가 같아도 사진이 바뀌었는지 알 수 있게)
        self._auto_calibrated_rev = -1  # 마지막으로 자동 계산한 시점의 revision
        self._next_idx = 1  # 다음 사진 번호 (이어 찍기에서 가져온 사진 이름과 겹치지 않게)
        self._advance()

    # ------------------------------------------------------------------ 골라서 다시 찍기
    def seed_from(self, prev_dir: str | Path, keep: list[str], redo: list[str]) -> dict:
        """이전 촬영에서 고른 사진만 다시 찍도록 세션을 준비한다.

        keep 사진은 이 세션 폴더로 복사하고 코너를 다시 검출해 그대로 쓴다. redo 사진의 목표는 재촬영 대상으로,
        나머지 목표는 건너뜀으로 둔다. 그러면 redo 위치만 안내하고, 다 찍으면 자동으로 다시 계산한다.

        인자:
            prev_dir: 이전 촬영 폴더 (사진은 그 폴더나 rejected/ 에 있다).
            keep: 그대로 쓸 사진 이름들.
            redo: 다시 찍을 사진 이름들 (이름의 _tNN_ 으로 목표를 찾는다).

        반환:
            {kept: [이름], redo_targets: [목표 id], failed: [검출 실패로 다시 찍게 된 이름]}.

        예외:
            ValueError: 다시 찍을 목표가 하나도 없을 때.
        """
        prev = Path(prev_dir)
        by_id = {t.id: t for t in self.targets}
        redo_ids: list[int] = []
        failed: list[str] = []
        for name in keep:
            src = next((p for p in (prev / name, prev / "rejected" / name) if p.is_file()), None)
            tid = target_id_from_name(name)
            img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED) if src else None
            det = detect_checkerboard(img, self.board, scale=0.5, accurate=True) if img is not None else None
            if det is None:
                failed.append(name)
                if tid in by_id:
                    redo_ids.append(tid)
                continue
            shutil.copy2(src, self.out_dir / name)
            self.captures.append({"name": name, "target_id": tid, "corners": det.corners})
            if tid in by_id:
                by_id[tid].done, by_id[tid].image_name = True, name
        redo_ids += [tid for tid in map(target_id_from_name, redo) if tid in by_id]
        if not redo_ids:
            raise ValueError("다시 찍을 위치를 찾지 못했습니다 (가이드 촬영으로 찍은 사진만 골라서 다시 찍을 수 있습니다).")
        for t in self.targets:
            if t.id in redo_ids:
                t.done, t.recapture, t.skipped = False, True, False
            elif not t.done:
                t.skipped = True
        self._next_idx = max([name_index(c["name"]) for c in self.captures] + [0]) + 1
        self.revision += 1
        self._advance()
        self._save_progress()
        return {"kept": [c["name"] for c in self.captures], "redo_targets": sorted(set(redo_ids)), "failed": failed}

    # ------------------------------------------------------------------ 목표 관리
    def _advance(self) -> None:
        """다음 목표를 고른다: 재촬영 요청이 먼저, 그 다음 아직 안 한 목표를 찍는 순서(order)대로."""
        by_id = {t.id: t for t in self.targets}
        ordered = [by_id[i] for i in self.order]
        pending = [t for t in ordered if t.recapture and not t.done]
        pending += [t for t in ordered if not t.done and not t.skipped and not t.recapture]
        self.current = pending[0] if pending else None
        self.view.reset()

    def set_distance(self, distance_mm: float | None) -> None:
        """가이드 작업 거리를 바꾸고 목표 윤곽을 다시 만든다. 이미 찍은/건너뛴 목표 상태는 그대로 둔다.

        인자:
            distance_mm: 카메라~보드 작업 거리 (mm). None 이면 board_fill 기준으로 돌아간다.
        """
        self.gcfg["working_distance_mm"] = distance_mm
        new = generate_targets(
            self.board, self.K, self.image_size,
            grid=(self.gcfg["grid_cols"], self.gcfg["grid_rows"]),
            tilt_deg=self.gcfg["tilt_deg"], board_fill=self.gcfg["board_fill"],
            distance_mm=distance_mm)
        for old, t in zip(self.targets, new):
            t.done, t.skipped, t.recapture = old.done, old.skipped, old.recapture
            t.image_name, t.meta = old.image_name, old.meta
        cur_id = None if self.current is None else self.current.id
        self.targets = new
        self.current = next((t for t in new if t.id == cur_id), None)
        self.view.reset()

    def skip(self) -> None:
        """현재 목표를 건너뛰고 다음 목표로 넘어간다."""
        if self.current is not None:
            self.current.skipped = True
            self.current.recapture = False
            self._advance()

    @property
    def n_captured(self) -> int:
        """지금까지 저장된(계산에 쓸) 사진 수.

        반환:
            장수.
        """
        return len(self.captures)

    @property
    def can_calibrate(self) -> bool:
        """최소 장수(min_images)를 채워서 캘리브레이션을 할 수 있는지.

        반환:
            n_captured ≥ min_images 면 True.
        """
        return self.n_captured >= self.min_images

    @property
    def finished_capturing(self) -> bool:
        """촬영이 끝났는지: 목표가 더 없거나, 목표 장수를 채웠고 남은 재촬영 요청이 없을 때.

        반환:
            촬영이 끝났으면 True.
        """
        return self.current is None or self.n_captured >= self.target_images and not any(
            t.recapture and not t.done for t in self.targets)

    def should_auto_calibrate(self) -> bool:
        """자동 캘리브레이션을 할 때인지: 촬영이 끝났고, 최소 장수를 채웠고, 마지막 계산 이후 새 사진이 있을 때.

        장수가 아니라 revision(저장 횟수)으로 비교하므로, 재촬영이나 이상치 제거 뒤에 장수가 같아져도
        새 사진이 들어왔으면 바로 다시 계산한다.

        반환:
            지금 계산해야 하면 True.
        """
        return (self.finished_capturing and self.can_calibrate
                and self._auto_calibrated_rev != self.revision)

    def mark_auto_calibrated(self) -> None:
        """지금 사진 상태로 계산했다고 기록한다 (같은 사진으로 두 번 계산하지 않게)."""
        self._auto_calibrated_rev = self.revision

    def progress(self) -> dict:
        """진행 상황(장수, 목표별 완료/건너뜀/재촬영 여부, 현재 목표)을 dict 로 돌려준다.

        반환:
            {captured, target_images, min_images, targets: [{id, pos, pose, done, skipped, recapture}], current}.
        """
        return {
            "captured": self.n_captured, "target_images": self.target_images,
            "min_images": self.min_images,
            "targets": [{"id": t.id, "pos": t.pos, "pose": t.pose, "done": t.done,
                         "skipped": t.skipped, "recapture": t.recapture} for t in self.targets],
            "current": None if self.current is None else self.current.id,
        }

    # ------------------------------------------------------------------ 판정
    def evaluate(self, frame: np.ndarray) -> FrameState:
        """프레임 한 장을 현재 목표 기준으로 판정한다 (저장은 안 함). 실제 판정은 ViewChecker 가 한다.

        인자:
            frame: 카메라 원본 프레임 (흑백 (H,W) 또는 컬러 (H,W,3) uint8, 크기 = 센서 해상도).

        반환:
            FrameState (판정 결과 + 안내).
        """
        return self.view.evaluate(frame, self.current)

    # ------------------------------------------------------------------ 촬영
    def feed(self, frame: np.ndarray, now: float | None = None) -> FrameState:
        """프레임을 판정하고, 조건을 모두 만족하면 자동 촬영한다.

        인자:
            frame: 카메라 원본 프레임 (흑백 (H,W) 또는 컬러 (H,W,3) BGR uint8, 크기 = 센서 해상도).
            now: 현재 시각 (time.monotonic 초). None 이면 지금 시각. 테스트에서 시간을 흉내낼 때 넘긴다.

        반환:
            FrameState. 이번 프레임에 저장했으면 st.captured 에 파일 이름.

        사용 예:
            session = GuidedSession(prof, board, cfg, 'data/captures/test')
            while not session.finished_capturing:
                st = session.feed(cam.grab())
            report = session.calibrate()
        """
        now = time.monotonic() if now is None else now
        st = self.evaluate(frame)
        if st.all_ok and self.current is not None and now >= self._cooldown_until:
            name = self.capture(frame)
            if name:
                st.captured = name
                st.message = f"촬영: {name}"
                self._cooldown_until = now + 0.5
        return st

    def capture(self, frame: np.ndarray, force: bool = False) -> str | None:
        """현재 목표로 저장. 정밀 검출을 다시 해서 실패하면 저장하지 않는다.

        인자:
            frame: 카메라 원본 프레임 (흑백 (H,W) 또는 컬러 (H,W,3) BGR uint8, 크기 = 센서 해상도).
            force: True 면 목표를 '완료'로 바꾸지 않고 사진만 추가.

        반환:
            저장한 파일 이름 (예: 'img_003_t02_front.png'), 정밀 검출 실패면 None.
        """
        det = detect_checkerboard(frame, self.board, scale=0.5, accurate=True)
        if det is None:
            log.warning("정밀 검출 실패로 저장하지 않음")
            return None
        t = self.current
        idx = max(self._next_idx, len(self.captures) + 1)
        self._next_idx = idx + 1
        tag = f"t{t.id:02d}_{t.pose}" if t is not None else "manual"
        name = f"img_{idx:03d}_{tag}.png"
        cv2.imwrite(str(self.out_dir / name), frame)
        self.captures.append({"name": name, "target_id": None if t is None else t.id,
                              "corners": det.corners})
        self.revision += 1
        if t is not None and not force:
            # 같은 목표의 이전 사진이 있으면 (재촬영) 그 사진은 계산에서 뺀다
            old = t.image_name
            if old:
                self.captures = [c for c in self.captures if c["name"] != old]
            t.done, t.recapture, t.image_name = True, False, name
            self._advance()
        self._save_progress()
        return name

    def _save_progress(self) -> None:
        """진행 상황과 촬영 목록을 촬영 폴더의 session.json 에 저장한다 (중단돼도 기록이 남게)."""
        data = self.progress()
        data["order"] = self.order  # 이번 세션에서 섞은 촬영 순서 (목표 id)
        data["captures"] = [{"name": c["name"], "target_id": c["target_id"]} for c in self.captures]
        (self.out_dir / "session.json").write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")

    # ------------------------------------------------------------------ 캘리브레이션
    def calibrate(self) -> OutlierReport:
        """이상치 제거까지 포함한 캘리브레이션.

        - 제거된 사진의 목표는 '완료'로 두되 사진은 rejected/ 로 옮긴다.
        - 빼면 커버리지가 비는 사진(recapture)은 해당 목표를 재촬영 대상으로 되돌린다.

        반환:
            OutlierReport (최종 결과, 제거된 사진, 재촬영 요청).

        예외:
            ValueError: 최소 장수보다 적을 때.
        """
        if not self.can_calibrate:
            raise ValueError(f"최소 {self.min_images}장이 필요합니다 (현재 {self.n_captured}장).")
        o, c = self.cfg["outlier"], self.cfg["coverage"]
        names = [x["name"] for x in self.captures]
        obj = [self.board.object_points()] * len(names)
        img = [x["corners"] for x in self.captures]
        rep = calibrate_with_outlier_removal(
            obj, img, self.image_size, names, factor=o["factor"], min_error_px=o["min_error_px"],
            max_drop_fraction=o["max_drop_fraction"], max_iterations=o["max_iterations"],
            converge_px=o["converge_px"], min_images=min(self.min_images, len(names)),
            grid=(c["grid_cols"], c["grid_rows"]))
        removed = {r["name"] for r in rep.removed}
        if removed:
            rej = self.out_dir / "rejected"
            rej.mkdir(exist_ok=True)
            for n in removed:
                p = self.out_dir / n
                if p.exists():
                    p.replace(rej / n)
            self.captures = [x for x in self.captures if x["name"] not in removed]
        by_name = {t.image_name: t for t in self.targets if t.image_name}
        for r in rep.recapture:
            t = by_name.get(r["name"])
            if t is not None:
                t.done, t.recapture = False, True
        self.last_report = rep
        self._advance()
        self._save_progress()
        return rep
