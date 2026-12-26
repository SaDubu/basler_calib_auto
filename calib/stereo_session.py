"""스테레오 가이드 촬영 세션 (UI 와 분리). 모노 GuidedSession 과 같은 사용법이다.

    session = StereoSession(rig, profiles, board, calib_cfg, out_dir)
    while not session.finished_capturing:
        st = session.feed(rig_cam.latest_pair())   # 두 화면 판정, 둘 다 맞으면 자동 촬영
    report = session.calibrate()                   # 내부 → 외부 + 이상치 → 정렬 → 검증

- 목표 자세는 왼쪽 카메라 기준으로 만들고, 리그 설계값(간격·각도)으로 오른쪽 화면에도 투영한다.
- 두 화면에 모두 보이는 목표만 쓴다 (수렴형 리그의 겹침 영역).
- 화면 한 개의 판정은 모노와 같은 ViewChecker 를 왼쪽/오른쪽 2개 쓴다.
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from core.profile import BoardSpec, CameraProfile
from core.rig import FramePair, RigProfile
from .guide import (POSES, GuideTarget, board_inside_image, board_outline_3d, make_target_pose,
                    transform_target)
from .capture_policy import name_index, target_id_from_name
from .patterns import detect_checkerboard
from .pose import normal_from_rvec, yaw_pitch_from_normal
from .stereo import StereoReport, align_right_corners, run_stereo_calibration, stereo_config
from .view_check import DEFAULT_GUIDE_CFG, FrameState, ViewChecker

log = logging.getLogger(__name__)

ORDER_MAX_PX = 80.0   # 오른쪽 코너 순서 확인: 설계값으로 투영한 위치와의 평균 거리가 이보다 크면 경고


@dataclass
class StereoFrameState:
    """한 쌍의 판정 결과. UI 는 이것만 보고 그린다."""
    left: FrameState                    # 왼쪽 화면 판정
    right: FrameState                   # 오른쪽 화면 판정
    dt_ms: float | None = None          # 두 프레임 시각 차 (ms)
    dt_ok: bool = True                  # 시각 차가 기준 이내인지
    order_px: float | None = None       # 오른쪽 코너를 설계값으로 예측한 위치와의 평균 거리 (px)
    captured: str | None = None         # 이번 쌍에 저장된 이름
    message: str = ""                   # 상태 메시지
    hints: list[str] = field(default_factory=list)     # 한국어 안내 (쌍 전체)
    hints_en: list[str] = field(default_factory=list)  # 영어 안내

    @property
    def all_ok(self) -> bool:
        """두 화면 모두 조건 5개를 통과했고 시각 차도 기준 이내인지.

        반환:
            모두 통과면 True.
        """
        return self.left.all_ok and self.right.all_ok and self.dt_ok

    def to_dict(self) -> dict:
        """웹 UI 전송용.

        반환:
            {left, right, dt_ms, dt_ok, order_px, captured, message, hints, all_ok}.
        """
        return {"left": self.left.to_dict(), "right": self.right.to_dict(), "dt_ms": self.dt_ms,
                "dt_ok": self.dt_ok, "order_px": self.order_px, "captured": self.captured,
                "message": self.message, "hints": self.hints, "all_ok": self.all_ok}


class StereoSession:
    """스테레오 가이드 촬영 세션: 목표(왼쪽 기준) 생성, 쌍 판정·자동 저장, 계산."""

    def __init__(self, rig: RigProfile, profiles: dict[str, CameraProfile], board: BoardSpec,
                 calib_cfg: dict, out_dir: str | Path, intrinsics: dict | None = None,
                 working_range_mm: tuple[float, float] | None = None):
        """리그·프로파일·보드·기준값으로 목표 목록을 만들고 촬영 폴더를 준비한다.

        인자:
            rig: 리그 설정 (설계 간격·각도, 작업 거리, 동기 기준).
            profiles: {'left': 프로파일, 'right': 프로파일}.
            board: 체커보드 사양.
            calib_cfg: calibration.yaml 내용.
            out_dir: 사진 쌍과 session.json 을 저장할 폴더.
            intrinsics: {'left': (K, D), 'right': (K, D)} 이미 아는 내부 파라미터 (모노 결과). 없으면 계산한다.
            working_range_mm: (가까운 거리, 먼 거리) mm. 이번 촬영에서만 리그 설정의 작업 거리 범위 대신 쓴다. None 이면 리그 설정.

        예외:
            ValueError: 두 화면에 모두 보이는 목표를 하나도 만들 수 없을 때 (보드가 너무 크거나 겹침 영역이 작음).
        """
        self.rig = rig  # 리그 설정
        self.profiles = profiles  # 역할별 카메라 프로파일
        self.board = board  # 체커보드 사양
        self.cfg = calib_cfg  # calibration.yaml 전체
        self.scfg, self.accept = stereo_config(calib_cfg)  # 스테레오 설정, 합격 기준
        self.out_dir = Path(out_dir)  # 저장 폴더
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.intrinsics = dict(intrinsics or {})  # 이미 아는 내부 파라미터
        self.image_size = profiles["left"].image_size  # (가로, 세로) px — 같은 모델 전제
        rng = working_range_mm if working_range_mm is not None else rig.rig.working_range_mm
        self.working_range_mm = (float(rng[0]), float(rng[1]))  # 이번 촬영의 작업 거리 범위 (mm)
        self.K = {r: (self.intrinsics[r][0] if r in self.intrinsics else profiles[r].approx_camera_matrix())
                  for r in ("left", "right")}  # 가이드·자세 추정용 카메라 행렬
        self.R0, self.T0 = rig.nominal_extrinsics()  # 설계값 외부 파라미터 (가이드용 근사)
        self.gcfg = {**DEFAULT_GUIDE_CFG, **(calib_cfg.get("guide") or {})}  # 왼쪽 가이드 기준
        self.gcfg_r = {**self.gcfg, "min_iou": float(self.scfg["right_min_iou"])}  # 오른쪽 기준 (설계값 오차 감안)
        self.views = {"left": ViewChecker(board, self.K["left"], self.image_size, self.gcfg, calib_cfg),
                      "right": ViewChecker(board, self.K["right"], self.image_size, self.gcfg_r, calib_cfg)}
        self.max_dt_ms = float(self.scfg.get("max_pair_dt_ms") or rig.sync.max_pair_dt_ms)  # 짝 시각 차 기준
        self.target_pairs = int(self.scfg["target_pairs"])  # 목표 쌍 수
        self.min_pairs = max(6, int(self.scfg["min_pairs"]))  # 계산 최소 쌍 수
        self.targets, self.targets_r = self._make_targets()  # 왼쪽 기준 목표, 오른쪽 투영 목표 {id: GuideTarget}
        if not self.targets:
            raise ValueError("두 카메라 화면에 모두 보이는 가이드 목표가 없습니다. "
                             "리그 간격·각도·작업 거리(working_range_mm)와 보드 크기를 확인하세요.")
        self.captures: list[dict] = []  # {name, target_id, left, right, corners_l, corners_r, dt_ms, flipped}
        self.current: GuideTarget | None = None  # 지금 맞춰야 할 목표 (왼쪽 기준)
        self.last_report: StereoReport | None = None  # 마지막 계산 결과
        self._cooldown_until = 0.0  # 연속 촬영 방지
        self.revision = 0  # 저장할 때마다 +1
        self._auto_calibrated_rev = -1  # 마지막 자동 계산 시점의 revision
        self._next_idx = 1  # 다음 쌍 번호 (이어 찍기에서 가져온 쌍 이름과 겹치지 않게)
        self._advance()

    # ------------------------------------------------------------------ 골라서 다시 찍기
    def seed_from(self, prev_dir: str | Path, keep: list[str], redo: list[str]) -> dict:
        """이전 촬영에서 고른 쌍만 다시 찍도록 세션을 준비한다 (모노 GuidedSession.seed_from 과 같은 방식).

        keep 쌍은 이 세션 폴더로 복사하고 좌우 코너를 다시 검출해 그대로 쓴다. redo 쌍의 목표는 재촬영 대상으로,
        나머지 목표는 건너뜀으로 둔다. 목표 번호가 같으려면 이전 촬영과 같은 리그 설정·작업 거리 범위여야 한다.

        인자:
            prev_dir: 이전 촬영 폴더 (이름_L.png / 이름_R.png, rejected/ 포함).
            keep: 그대로 쓸 쌍 이름들.
            redo: 다시 찍을 쌍 이름들.

        반환:
            {kept: [이름], redo_targets: [목표 id], failed: [검출 실패로 다시 찍게 된 이름]}.

        예외:
            ValueError: 다시 찍을 목표가 하나도 없을 때.
        """
        prev = Path(prev_dir)
        by_id = {t.id: t for t in self.targets}
        redo_ids: list[int] = []
        failed: list[str] = []

        def find(fname: str) -> Path | None:
            """이전 폴더나 rejected/ 에서 파일을 찾는다.

            인자:
                fname: 찾을 사진 파일 이름.

            반환:
                찾은 경로 (원래 폴더를 먼저 본다). 없으면 None.
            """
            return next((p for p in (prev / fname, prev / "rejected" / fname) if p.is_file()), None)

        for name in keep:
            tid = target_id_from_name(name)
            srcs = [find(f"{name}_{s}.png") for s in ("L", "R")]
            imgs = [cv2.imread(str(p), cv2.IMREAD_UNCHANGED) if p else None for p in srcs]
            dets = [detect_checkerboard(i, self.board, scale=0.5, accurate=True) if i is not None else None
                    for i in imgs]
            if any(d is None for d in dets):
                failed.append(name)
                if tid in by_id:
                    redo_ids.append(tid)
                continue
            cr, flipped, d = align_right_corners(dets[1].corners, dets[0].corners, self.board, self.K["left"],
                                                 self.K["right"], self.R0, self.T0)
            for src, side in zip(srcs, ("L", "R")):
                shutil.copy2(src, self.out_dir / f"{name}_{side}.png")
            self.captures.append({"name": name, "target_id": tid, "left": f"{name}_L.png", "right": f"{name}_R.png",
                                  "corners_l": dets[0].corners, "corners_r": cr, "dt_ms": None,
                                  "flipped": flipped, "order_px": round(d, 1)})
            if tid in by_id:
                by_id[tid].done, by_id[tid].image_name = True, name
        redo_ids += [tid for tid in map(target_id_from_name, redo) if tid in by_id]
        if not redo_ids:
            raise ValueError("다시 찍을 위치를 찾지 못했습니다 (가이드 촬영으로 찍은 쌍만 골라서 다시 찍을 수 있습니다).")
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

    # ------------------------------------------------------------------ 목표
    def distances(self) -> list[float]:
        """가이드 거리 단계 (작업 거리 범위를 나눈 값, mm).

        반환:
            거리 목록 (가까운 순).
        """
        lo, hi = self.working_range_mm
        n = max(1, int(self.scfg.get("distances", 3)))
        if n == 1:
            return [(lo + hi) / 2]
        # 양 끝에서 조금 안쪽 (기울인 보드가 범위를 벗어나지 않게)
        m = (hi - lo) * 0.08
        return [float(v) for v in np.linspace(lo + m, hi - m, n)]

    def _make_targets(self) -> tuple[list[GuideTarget], dict[int, GuideTarget]]:
        """거리 단계 x 화면 위치(3x3) x 포즈(5) 목표 중 두 화면에 모두 보이는 것만 고른다.
        순서는 포즈와 거리를 번갈아 가며 섞는다.

        반환:
            (왼쪽 기준 목표 목록, {목표 id: 오른쪽 화면 목표}).
        """
        w, h = self.image_size
        g = self.gcfg
        gc, gr = int(g["grid_cols"]), int(g["grid_rows"])
        edge = 0.2
        xs = np.linspace(edge, 1 - edge, gc) * w if gc > 1 else [w / 2]
        ys = np.linspace(edge, 1 - edge, gr) * h if gr > 1 else [h / 2]
        obj = board_outline_3d(self.board)
        Kl, Kr = self.K["left"], self.K["right"]
        by_pose: dict[str, list] = {p[0]: [] for p in POSES}
        for d in self.distances():
            for r in range(gr):
                for c in range(gc):
                    for name, sy, sp in POSES:
                        try:
                            rvec, tvec = make_target_pose(self.board, Kl, self.image_size, (xs[c], ys[r]),
                                                          sy * g["tilt_deg"], sp * g["tilt_deg"],
                                                          g["board_fill"], distance_mm=d)
                        except ValueError:
                            continue
                        outline, _ = cv2.projectPoints(obj, rvec, tvec, Kl, np.zeros(5))
                        yaw, pitch = yaw_pitch_from_normal(normal_from_rvec(rvec))
                        t = GuideTarget(id=-1, pos=(c, r), pose=name, rvec=rvec, tvec=tvec,
                                        outline=outline.reshape(4, 2).astype(np.float32),
                                        yaw_deg=yaw, pitch_deg=pitch, meta={"distance_mm": round(d, 1)})
                        tr = transform_target(t, self.R0, self.T0, Kr, self.board)
                        if not board_inside_image(self.board, tr.rvec, tr.tvec, Kr, self.image_size):
                            continue
                        # 같은 거리·포즈에서 화면 위치가 거의 같은 목표(중앙 쪽으로 밀린 것)는 하나만
                        dup = any(abs(o.meta["distance_mm"] - d) < 1 and np.linalg.norm(
                            o.outline.mean(0) - t.outline.mean(0)) < 0.05 * w for o in by_pose[name])
                        if not dup:
                            by_pose[name].append(t)
        # 순서: 포즈를 돌아가며 (정면 → 왼쪽 멀리 → 오른쪽 멀리 → ...) 하나씩, 각 포즈 안에서는 거리를 번갈아
        # → 몇 쌍만 찍고 계산해도 기울기·거리가 골고루 섞인다 (정면만 모이면 초점거리 추정이 약해짐)
        queues = {}
        for name, _, _ in POSES:
            groups: dict[float, list] = {}
            for t in by_pose[name]:
                groups.setdefault(t.meta["distance_mm"], []).append(t)
            keys = sorted(groups)
            q, k = [], 0
            while any(groups[x] for x in keys):
                x = keys[k % len(keys)]
                if groups[x]:
                    q.append(groups[x].pop(0))
                k += 1
            queues[name] = q
        ordered: list[GuideTarget] = []
        while any(queues.values()):
            for name, _, _ in POSES:
                if queues[name]:
                    ordered.append(queues[name].pop(0))
        right = {}
        for i, t in enumerate(ordered):
            t.id = i
            right[i] = transform_target(t, self.R0, self.T0, Kr, self.board)
        return ordered, right

    def _advance(self) -> None:
        """다음 목표를 고른다: 재촬영 요청 먼저, 그 다음 아직 안 한 목표 순서대로."""
        pending = [t for t in self.targets if t.recapture and not t.done]
        pending += [t for t in self.targets if not t.done and not t.skipped and not t.recapture]
        self.current = pending[0] if pending else None
        for v in self.views.values():
            v.reset()

    @property
    def current_right(self) -> GuideTarget | None:
        """현재 목표를 오른쪽 화면에 투영한 목표.

        반환:
            GuideTarget 또는 None.
        """
        return None if self.current is None else self.targets_r[self.current.id]

    def skip(self) -> None:
        """현재 목표를 건너뛴다."""
        if self.current is not None:
            self.current.skipped = True
            self.current.recapture = False
            self._advance()

    @property
    def n_captured(self) -> int:
        """저장된(계산에 쓸) 쌍 수.

        반환:
            쌍 수.
        """
        return len(self.captures)

    @property
    def can_calibrate(self) -> bool:
        """최소 쌍 수를 채웠는지.

        반환:
            n_captured ≥ min_pairs 면 True.
        """
        return self.n_captured >= self.min_pairs

    @property
    def finished_capturing(self) -> bool:
        """촬영이 끝났는지: 목표가 더 없거나, 목표 쌍 수를 채웠고 남은 재촬영 요청이 없을 때.

        반환:
            끝났으면 True.
        """
        return self.current is None or self.n_captured >= self.target_pairs and not any(
            t.recapture and not t.done for t in self.targets)

    def should_auto_calibrate(self) -> bool:
        """자동 계산할 때인지 (촬영 끝 + 최소 쌍 수 + 마지막 계산 이후 새 쌍).

        반환:
            계산해야 하면 True.
        """
        return (self.finished_capturing and self.can_calibrate
                and self._auto_calibrated_rev != self.revision)

    def mark_auto_calibrated(self) -> None:
        """지금 쌍 상태로 계산했다고 기록한다."""
        self._auto_calibrated_rev = self.revision

    def progress(self) -> dict:
        """진행 상황 dict.

        반환:
            {captured, target_pairs, min_pairs, distances, working_range_mm, targets: [...], current}.
        """
        return {
            "captured": self.n_captured, "target_pairs": self.target_pairs, "min_pairs": self.min_pairs,
            "distances": [round(d, 1) for d in self.distances()],
            "working_range_mm": list(self.working_range_mm),
            "targets": [{"id": t.id, "pos": t.pos, "pose": t.pose, "distance_mm": t.meta.get("distance_mm"),
                         "done": t.done, "skipped": t.skipped, "recapture": t.recapture} for t in self.targets],
            "current": None if self.current is None else self.current.id,
        }

    def view_session(self, role: str) -> SimpleNamespace:
        """모노 화면 그리기 함수(app.guided.render)에 넘길 '화면 한 개용' 세션 정보.

        인자:
            role: 'left' / 'right'.

        반환:
            n_captured, target_images, gcfg, targets, current, image_size 를 가진 객체.
        """
        if role == "left":
            targets, cur, g = self.targets, self.current, self.gcfg
        else:
            targets = [self.targets_r[t.id] for t in self.targets]
            for t, tr in zip(self.targets, targets):
                tr.done, tr.skipped, tr.recapture = t.done, t.skipped, t.recapture
            cur, g = self.current_right, self.gcfg_r
        return SimpleNamespace(n_captured=self.n_captured, target_images=self.target_pairs, gcfg=g,
                               targets=targets, current=cur, image_size=self.image_size)

    # ------------------------------------------------------------------ 판정 / 촬영
    def evaluate(self, pair: FramePair) -> StereoFrameState:
        """한 쌍을 현재 목표 기준으로 판정한다 (저장은 안 함).

        인자:
            pair: 짝 맞춘 프레임 (FramePair).

        반환:
            StereoFrameState.
        """
        sl = self.views["left"].evaluate(pair.left, self.current)
        sr = self.views["right"].evaluate(pair.right, self.current_right)
        st = StereoFrameState(left=sl, right=sr, dt_ms=round(pair.dt_ms, 3),
                              dt_ok=pair.dt_ms <= self.max_dt_ms)
        if sl.detection is not None and sr.detection is not None:
            _, _, d = align_right_corners(sr.detection.corners, sl.detection.corners, self.board,
                                          self.K["left"], self.K["right"], self.R0, self.T0)
            st.order_px = round(d, 1)
        if self.current is None:
            st.message = "모든 목표를 촬영했습니다."
        elif not st.dt_ok:
            st.hints.append(f"두 카메라 시각 차가 큽니다 ({pair.dt_ms:.1f} ms). 동기화를 확인하세요.")
            st.hints_en.append("Cameras out of sync.")
        elif sl.detection is not None and sr.detection is None:
            st.hints.append("오른쪽 카메라에 보드가 안 보입니다. 두 화면 가운데 쪽으로 옮기세요.")
            st.hints_en.append("Board not visible in the right camera.")
        elif sr.detection is not None and sl.detection is None:
            st.hints.append("왼쪽 카메라에 보드가 안 보입니다. 두 화면 가운데 쪽으로 옮기세요.")
            st.hints_en.append("Board not visible in the left camera.")
        return st

    def feed(self, pair: FramePair | None, now: float | None = None) -> StereoFrameState | None:
        """쌍을 판정하고, 두 화면 모두 조건을 만족하면 자동 촬영한다.

        인자:
            pair: 짝 맞춘 프레임. None 이면 아무것도 하지 않고 None.
            now: 현재 시각 (time.monotonic 초). 테스트에서 시간을 흉내낼 때 넘긴다.

        반환:
            StereoFrameState 또는 None. 이번 쌍을 저장했으면 st.captured 에 이름.
        """
        if pair is None:
            return None
        now = time.monotonic() if now is None else now
        st = self.evaluate(pair)
        if st.all_ok and self.current is not None and now >= self._cooldown_until:
            name = self.capture(pair)
            if name:
                st.captured = name
                st.message = f"촬영: {name}"
                self._cooldown_until = now + 0.5
        return st

    def capture(self, pair: FramePair, force: bool = False) -> str | None:
        """현재 목표로 쌍을 저장한다. 두 화면 모두 정밀 검출에 성공해야 저장한다.
        오른쪽 코너 순서는 왼쪽에 맞춘다.

        인자:
            pair: 짝 맞춘 프레임.
            force: True 면 목표를 '완료'로 바꾸지 않고 쌍만 추가.

        반환:
            저장한 쌍 이름 (예: 'pair_003_t02_front'), 정밀 검출 실패면 None.
        """
        dl = detect_checkerboard(pair.left, self.board, scale=0.5, accurate=True)
        dr = detect_checkerboard(pair.right, self.board, scale=0.5, accurate=True)
        if dl is None or dr is None:
            log.warning("정밀 검출 실패로 저장하지 않음 (왼쪽 %s, 오른쪽 %s)", dl is not None, dr is not None)
            return None
        cr, flipped, d = align_right_corners(dr.corners, dl.corners, self.board, self.K["left"],
                                             self.K["right"], self.R0, self.T0)
        if d > ORDER_MAX_PX:
            log.warning("오른쪽 코너가 설계값 예측과 %.0f px 차이 납니다 (리그 설정 간격·각도 확인)", d)
        t = self.current
        idx = max(self._next_idx, len(self.captures) + 1)
        self._next_idx = idx + 1
        tag = f"t{t.id:02d}_{t.pose}" if t is not None else "manual"
        name = f"pair_{idx:03d}_{tag}"
        cv2.imwrite(str(self.out_dir / f"{name}_L.png"), pair.left)
        cv2.imwrite(str(self.out_dir / f"{name}_R.png"), pair.right)
        self.captures.append({"name": name, "target_id": None if t is None else t.id,
                              "left": f"{name}_L.png", "right": f"{name}_R.png",
                              "corners_l": dl.corners, "corners_r": cr, "dt_ms": round(pair.dt_ms, 3),
                              "flipped": flipped, "order_px": round(d, 1)})
        self.revision += 1
        if t is not None and not force:
            old = t.image_name
            if old:
                self.captures = [c for c in self.captures if c["name"] != old]
            t.done, t.recapture, t.image_name = True, False, name
            self._advance()
        self._save_progress()
        return name

    def _save_progress(self) -> None:
        """진행 상황과 촬영 목록을 session.json 에 저장한다."""
        data = self.progress()
        data["captures"] = [{k: c[k] for k in ("name", "target_id", "left", "right", "dt_ms", "flipped",
                                               "order_px")} for c in self.captures]
        (self.out_dir / "session.json").write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")

    # ------------------------------------------------------------------ 계산
    def calibrate(self) -> StereoReport:
        """스테레오 캘리브레이션 (내부 → 외부 + 쌍별 이상치 → 정렬 → 검증).

        - 이상치로 빠진 쌍은 rejected/ 로 옮긴다.
        - 빼면 커버리지가 비는 쌍은 해당 목표를 재촬영 대상으로 되돌린다.

        반환:
            StereoReport.

        예외:
            ValueError: 최소 쌍 수보다 적을 때.
        """
        if not self.can_calibrate:
            raise ValueError(f"최소 {self.min_pairs}쌍이 필요합니다 (현재 {self.n_captured}쌍).")
        names = [c["name"] for c in self.captures]
        rep = run_stereo_calibration(self.board, [c["corners_l"] for c in self.captures],
                                     [c["corners_r"] for c in self.captures], names, self.image_size,
                                     self.cfg, intrinsics=self.intrinsics or None)
        removed = {r["name"] for r in rep.outlier.removed}
        if removed:
            rej = self.out_dir / "rejected"
            rej.mkdir(exist_ok=True)
            for c in self.captures:
                if c["name"] in removed:
                    for f in (c["left"], c["right"]):
                        p = self.out_dir / f
                        if p.exists():
                            p.replace(rej / f)
            self.captures = [c for c in self.captures if c["name"] not in removed]
        by_name = {t.image_name: t for t in self.targets if t.image_name}
        for r in rep.outlier.recapture:
            t = by_name.get(r["name"])
            if t is not None:
                t.done, t.recapture = False, True
        self.last_report = rep
        self._advance()
        self._save_progress()
        return rep
