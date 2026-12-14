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
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from core.profile import BoardSpec, CameraProfile
from .evaluate import OutlierReport, calibrate_with_outlier_removal
from .guide import GuideTarget, generate_targets, polygon_iou
from .patterns import Detection, detect_checkerboard, sharpness
from .pose import BoardPose, angle_between, estimate_pose

log = logging.getLogger(__name__)

DEFAULT_GUIDE_CFG = {
    "grid_cols": 3, "grid_rows": 3, "tilt_deg": 30.0, "board_fill": 0.4,
    "working_distance_mm": None,
    "min_iou": 0.6, "max_tilt_err_deg": 10.0, "max_roll_deg": 30.0,
}


@dataclass
class Check:
    """자동 촬영 조건 하나의 판정 결과 (통과 여부, 측정값, 기준값)."""
    ok: bool  # 통과 여부
    value: float | None = None  # 측정값 (없으면 None)
    limit: float | None = None  # 기준값


@dataclass
class Cues:
    """화면에 그림으로 보여줄 안내 (UI 독립 데이터, 좌표는 원본 해상도)."""
    corner_pairs: list[tuple[list[float], list[float]]] = field(default_factory=list)  # (현재 코너, 목표 코너)
    move: tuple[float, float] | None = None       # 보드 중심 -> 목표 중심 (px)
    distance: str | None = None                   # "closer" / "farther" / None
    push_edge: str | None = None                  # 뒤로 밀어야 할 모서리: left/right/top/bottom
    edges: dict[str, list[list[float]]] = field(default_factory=dict)  # 현재 보드의 화면상 모서리 4개
    tilt_now: tuple[float, float] | None = None   # (yaw, pitch) 현재
    tilt_goal: tuple[float, float] | None = None  # (yaw, pitch) 목표


@dataclass
class FrameState:
    """한 프레임의 판정 결과. UI 는 이것만 보고 그린다."""
    detection: Detection | None = None  # 검출 결과 (보드가 안 보이면 None)
    pose: BoardPose | None = None  # 추정 자세 (없으면 None)
    target: GuideTarget | None = None  # 이 프레임을 판정한 목표
    iou: Check = field(default_factory=lambda: Check(False))  # 위치: 목표와의 겹침 ≥ min_iou
    tilt: Check = field(default_factory=lambda: Check(False))  # 기울기: 목표와의 차이 ≤ max_tilt_err_deg
    roll: Check = field(default_factory=lambda: Check(False))  # 수평: 화면 안 회전 ≤ max_roll_deg
    still: Check = field(default_factory=lambda: Check(False))  # 정지: 코너 이동 < still_max_motion_px
    sharp: Check = field(default_factory=lambda: Check(False))  # 선명도 ≥ min_sharpness
    hints: list[str] = field(default_factory=list)       # 한국어 안내 문구
    hints_en: list[str] = field(default_factory=list)  # 영어 안내 문구 (hints 와 같은 순서)
    cues: Cues = field(default_factory=Cues)  # 그림 안내 데이터
    captured: str | None = None                            # 이번 프레임에 저장된 파일 이름
    message: str = ""  # 상태 메시지

    @property
    def all_ok(self) -> bool:
        """자동 촬영 조건 5개(위치/기울기/수평/정지/선명)를 모두 통과했는지.

        반환:
            5개 조건 모두 통과면 True.
        """
        return all(c.ok for c in (self.iou, self.tilt, self.roll, self.still, self.sharp))

    def to_dict(self) -> dict:
        """웹 UI 전송용.

        반환:
            JSON 으로 보낼 수 있는 dict (검출 윤곽, 목표 윤곽, 조건 5개, 안내 문구, 그림 안내).
        """
        def c(x: Check):
            """Check 를 JSON 으로 보낼 수 있는 dict 로 바꾼다.

            인자:
                x: Check.

            반환:
                {ok, value, limit}.
            """
            return {"ok": x.ok, "value": x.value, "limit": x.limit}
        return {
            "detected": self.detection is not None,
            "outline": None if self.detection is None else self.detection.outline.tolist(),
            "target_id": None if self.target is None else self.target.id,
            "target_outline": None if self.target is None else self.target.outline.tolist(),
            "iou": c(self.iou), "tilt": c(self.tilt), "roll": c(self.roll),
            "still": c(self.still), "sharp": c(self.sharp),
            "hints": self.hints, "captured": self.captured, "message": self.message,
            "cues": {
                "corner_pairs": self.cues.corner_pairs, "move": self.cues.move,
                "distance": self.cues.distance, "push_edge": self.cues.push_edge,
                "edges": self.cues.edges, "tilt_now": self.cues.tilt_now,
                "tilt_goal": self.cues.tilt_goal,
            },
        }


class GuidedSession:
    """가이드 촬영 세션. 목표 목록을 만들고, 프레임마다 판정해서 조건이 맞으면 자동 저장하고,
    다 모이면 이상치 제거까지 포함한 캘리브레이션을 한다. 화면(UI)과 분리되어 있다.
    """
    def __init__(self, profile: CameraProfile, board: BoardSpec, calib_cfg: dict,
                 out_dir: str | Path, approx_K: np.ndarray | None = None):
        """프로파일·보드·기준값으로 가이드 목표(3x3 위치 x 5포즈)를 만들고 촬영 폴더를 준비한다.

        인자:
            profile: 카메라 프로파일 (CameraProfile). None 이면 기본값/현재 값을 쓴다.
            board: 체커보드 사양 (BoardSpec: 내부 코너 수, 칸 크기 mm).
            calib_cfg: calibration.yaml 내용 (load_calibration_config()).
            out_dir: 사진과 session.json 을 저장할 폴더 (없으면 만든다).
            approx_K: 가이드·자세 추정용 카메라 행렬. None 이면 프로파일의 근사 행렬.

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
        cap = calib_cfg["capture"]
        self.still_frames = int(cap["still_frames"])  # 정지 판정에 필요한 연속 프레임 수
        self.still_px = float(cap["still_max_motion_px"])  # 정지 판정 코너 이동량 상한 (px)
        self.min_sharp = float(cap["min_sharpness"])  # 선명도(Laplacian 분산) 하한
        self.target_images = int(cap["target_images"])  # 목표 촬영 장수 (도달하면 자동 계산)
        self.min_images = int(cap["min_images"])  # 캘리브레이션 최소 장수
        # 미리보기 검출 해상도: 설정값과 '가로 800px 이상' 중 큰 쪽 (저해상도 카메라 대비)
        self.preview_scale = min(1.0, max(float(calib_cfg.get("detection", {}).get("preview_scale", 0.25)),  # 라이브 검출용 축소 비율
                                          800.0 / self.image_size[0]))
        self._hist: deque[np.ndarray] = deque(maxlen=self.still_frames + 1)  # 최근 프레임들의 코너 좌표 (정지 판정용)
        self.captures: list[dict] = []     # {name, target_id, corners}
        self.current: GuideTarget | None = None  # 지금 맞춰야 할 목표 (없으면 None = 모든 목표 끝)
        self.last_report: OutlierReport | None = None  # 마지막 캘리브레이션 리포트
        self._cooldown_until = 0.0  # 이 시각 전에는 자동 촬영 안 함 (연속 촬영 방지)
        self._advance()

    # ------------------------------------------------------------------ 목표 관리
    def _advance(self) -> None:
        """다음 목표를 고른다: 재촬영 요청이 먼저, 그 다음 아직 안 한 목표 순서대로."""
        # 재촬영 요청이 있으면 먼저, 그 다음 아직 안 한 목표 순서대로
        pending = [t for t in self.targets if t.recapture and not t.done]
        pending += [t for t in self.targets if not t.done and not t.skipped and not t.recapture]
        self.current = pending[0] if pending else None
        self._hist.clear()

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
        self._hist.clear()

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
    def _motion(self) -> float | None:
        """직전 두 프레임 사이 코너 평균 이동량(px). 프레임이 부족하면 None.

        반환:
            px 또는 None.
        """
        if len(self._hist) < 2:
            return None
        a, b = self._hist[-2], self._hist[-1]
        return float(np.mean(np.linalg.norm(a - b, axis=1)))

    def _still_ok(self) -> tuple[bool, float | None]:
        """최근 still_frames 프레임 동안 코너 이동이 모두 기준 미만인지 (rolling shutter 대응 정지 판정).

        반환:
            (정지 여부, 마지막 이동량 px 또는 None).
        """
        if len(self._hist) < self.still_frames:
            return False, self._motion()
        h = list(self._hist)[-self.still_frames:]
        motions = [float(np.mean(np.linalg.norm(h[i] - h[i - 1], axis=1))) for i in range(1, len(h))]
        return max(motions) < self.still_px, motions[-1]

    def evaluate(self, frame: np.ndarray) -> FrameState:
        """프레임 한 장을 판정한다 (저장은 안 함): 보드 검출, 자세 추정, 정지·선명도·수평·위치(IoU)·기울기 검사,
        그리고 화면 안내(_make_hints)를 만든다.

        인자:
            frame: 카메라 원본 프레임 (흑백 uint8 배열, 크기 = 센서 해상도).

        반환:
            FrameState (판정 결과 + 안내).
        """
        st = FrameState(target=self.current)
        det = detect_checkerboard(frame, self.board, scale=self.preview_scale, accurate=False)
        if det is None and self.preview_scale < 1.0:
            # 축소 이미지에서 못 찾으면 (보드가 작거나 많이 기울었을 때) 해상도를 올려서 한 번 더
            det = detect_checkerboard(frame, self.board, scale=min(1.0, self.preview_scale * 2),
                                      accurate=False)
        if det is None:
            self._hist.clear()
            st.hints.append("보드가 보이지 않습니다. 보드 전체가 화면에 들어오게 해 주세요.")
            st.hints_en.append("Board not found. Show the whole board.")
            return st
        st.detection = det
        pts = det.corners.reshape(-1, 2)
        if self._hist and self._hist[-1].shape != pts.shape:
            self._hist.clear()
        # 코너 순서가 180° 뒤집혀 검출되면 정지 판정이 깨지므로 이전 프레임에 맞춘다
        if self._hist and np.mean(np.linalg.norm(self._hist[-1] - pts, axis=1)) > \
                np.mean(np.linalg.norm(self._hist[-1] - pts[::-1], axis=1)):
            pts = pts[::-1].copy()
        self._hist.append(pts)
        pose = estimate_pose(det, self.board, self.K)
        st.pose = pose
        g = self.gcfg
        still, motion = self._still_ok()
        st.still = Check(still, motion, self.still_px)
        sh = sharpness(frame, det)
        st.sharp = Check(sh >= self.min_sharp, sh, self.min_sharp)
        roll_ok = pose is not None and abs(pose.roll_deg) <= g["max_roll_deg"]
        st.roll = Check(roll_ok, None if pose is None else pose.roll_deg, g["max_roll_deg"])
        t = self.current
        if t is None:
            st.message = "모든 목표를 촬영했습니다."
            return st
        iou = polygon_iou(det.outline, t.outline)
        st.iou = Check(iou >= g["min_iou"], iou, g["min_iou"])
        if pose is not None:
            terr = angle_between(pose.normal, t.normal)
            st.tilt = Check(terr <= g["max_tilt_err_deg"], terr, g["max_tilt_err_deg"])
        self._make_hints(st, det, pose, t)
        return st

    @staticmethod
    def _match_corners(cur: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """현재 사각형 코너 순서를 목표 코너에 가장 가깝게 맞춘다 (코너 순서 뒤집힘 대비).

        인자:
            cur: 검출 사각형 (4, 2).
            goal: 목표 사각형 (4, 2).

        반환:
            목표 코너 순서에 맞춘 검출 사각형 (4, 2).
        """
        best, best_d = cur, None
        for seq in (cur, cur[::-1]):
            for k in range(4):
                c = np.roll(seq, k, axis=0)
                d = float(np.sum(np.linalg.norm(c - goal, axis=1)))
                if best_d is None or d < best_d:
                    best, best_d = c, d
        return best

    @staticmethod
    def _screen_edges(quad: np.ndarray) -> dict[str, list[list[float]]]:
        """사각형의 네 모서리를 화면 기준 left/right/top/bottom 으로 이름 붙인다.

        인자:
            quad: 사각형 (4, 2) px.

        반환:
            {'left'|'right'|'top'|'bottom': [[x1, y1], [x2, y2]]}.
        """
        segs = [(quad[i], quad[(i + 1) % 4]) for i in range(4)]
        mids = [(a + b) / 2 for a, b in segs]
        out = {}
        out["left"] = segs[int(np.argmin([m[0] for m in mids]))]
        out["right"] = segs[int(np.argmax([m[0] for m in mids]))]
        out["top"] = segs[int(np.argmin([m[1] for m in mids]))]
        out["bottom"] = segs[int(np.argmax([m[1] for m in mids]))]
        return {k: [a.tolist(), b.tolist()] for k, (a, b) in out.items()}

    def _make_hints(self, st: FrameState, det: Detection, pose: BoardPose | None,
                    t: GuideTarget) -> None:
        """짧은 문구 + 그림 안내 데이터. 한 번에 한 가지(이동 -> 기울이기 -> 멈추기)만 안내한다.

        인자:
            st: 채울 FrameState (hints, hints_en, cues 를 여기에 쓴다).
            det: 체커보드 검출 결과 (Detection). None 이면 검출 실패.
            pose: 추정 자세 (없으면 None).
            t: 현재 목표 (GuideTarget).
        """
        ko, en, cue = st.hints, st.hints_en, st.cues
        cur = self._match_corners(det.outline.reshape(4, 2), t.outline.reshape(4, 2))
        cue.edges = self._screen_edges(det.outline.reshape(4, 2))
        if pose is not None:
            cue.tilt_now = (pose.yaw_deg, pose.pitch_deg)
        cue.tilt_goal = (t.yaw_deg, t.pitch_deg)
        if not st.iou.ok:
            cue.corner_pairs = [(a.tolist(), b.tolist()) for a, b in zip(cur, t.outline.reshape(4, 2))]
            c_d, c_t = cur.mean(axis=0), t.outline.mean(axis=0)
            cue.move = (float(c_t[0] - c_d[0]), float(c_t[1] - c_d[1]))
            a_d, a_t = cv2.contourArea(cur), cv2.contourArea(t.outline)
            span = float(np.ptp(t.outline[:, 0]))
            arrows = ""
            if abs(cue.move[0]) > 0.1 * span:
                arrows += "→" if cue.move[0] > 0 else "←"
            if abs(cue.move[1]) > 0.1 * span:
                arrows += "↓" if cue.move[1] > 0 else "↑"
            if arrows:
                ko.append(f"{arrows} 주황 점선 쪽으로 옮기기")
                en.append(f"{arrows} move to the orange box")
            if a_d > 0 and a_t / a_d > 1.25:
                cue.distance = "closer"
                ko.append("카메라 쪽으로 당기기")
                en.append("Bring it closer")
            elif a_d > 0 and a_d / a_t > 1.25:
                cue.distance = "farther"
                ko.append("카메라에서 떨어뜨리기")
                en.append("Move it away")
            if not ko:
                ko.append("주황 점선에 맞추기")
                en.append("Fit the orange box")
        elif pose is not None and not st.tilt.ok:
            dyaw = t.yaw_deg - pose.yaw_deg
            dpitch = t.pitch_deg - pose.pitch_deg
            if abs(dyaw) >= abs(dpitch):
                cue.push_edge = "left" if dyaw > 0 else "right"
            else:
                cue.push_edge = "bottom" if dpitch > 0 else "top"
            ko.append("빨간 모서리를 뒤로 밀기")
            en.append("Push the red edge back")
        elif not st.roll.ok:
            ko.append("보드를 수평으로")
            en.append("Level the board")
        elif not st.still.ok:
            ko.append("그대로 멈추기")
            en.append("Hold still")
        elif not st.sharp.ok:
            ko.append("초점/조명 확인")
            en.append("Check focus / light")

    # ------------------------------------------------------------------ 촬영
    def feed(self, frame: np.ndarray, now: float | None = None) -> FrameState:
        """프레임을 판정하고, 조건을 모두 만족하면 자동 촬영한다.

        인자:
            frame: 카메라 원본 프레임 (흑백 uint8 배열, 크기 = 센서 해상도).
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
            frame: 카메라 원본 프레임 (흑백 uint8 배열, 크기 = 센서 해상도).
            force: True 면 목표를 '완료'로 바꾸지 않고 사진만 추가.

        반환:
            저장한 파일 이름 (예: 'img_003_t02_front.png'), 정밀 검출 실패면 None.
        """
        det = detect_checkerboard(frame, self.board, scale=0.5, accurate=True)
        if det is None:
            log.warning("정밀 검출 실패로 저장하지 않음")
            return None
        t = self.current
        idx = len(self.captures) + 1
        tag = f"t{t.id:02d}_{t.pose}" if t is not None else "manual"
        name = f"img_{idx:03d}_{tag}.png"
        cv2.imwrite(str(self.out_dir / name), frame)
        self.captures.append({"name": name, "target_id": None if t is None else t.id,
                              "corners": det.corners})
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
