"""카메라 화면 한 개의 자동 촬영 판정 (모노·스테레오 공용).

GuidedSession(모노)은 ViewChecker 1개, StereoSession(스테레오)은 왼쪽/오른쪽 2개를 쓴다.
카메라 1대의 정지 판정 이력(최근 코너 좌표)을 이 객체가 갖고 있다.

    checker = ViewChecker(board, K, image_size, guide_cfg, calib_cfg)
    st = checker.evaluate(frame, target)   # FrameState: 검출, 자세, 조건 5개, 안내 문구
    checker.reset()                        # 목표가 바뀌면 정지 이력을 지운다
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from core.profile import BoardSpec
from .guide import GuideTarget, polygon_iou
from .patterns import Detection, detect_checkerboard, sharpness, to_gray
from .pose import BoardPose, angle_between, estimate_pose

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


class ViewChecker:
    """카메라 화면 한 개의 판정기: 보드 검출 -> 코너 순서 맞춤 -> 정지 이력 -> 선명도 -> 수평 -> 위치(IoU) -> 기울기,
    그리고 화면 안내 문구·그림 데이터를 만든다. 저장이나 목표 진행은 하지 않는다 (세션이 한다).
    """
    def __init__(self, board: BoardSpec, K: np.ndarray, image_size: tuple[int, int],
                 guide_cfg: dict, calib_cfg: dict):
        """판정 기준값을 읽고 정지 이력을 준비한다.

        인자:
            board: 체커보드 사양 (BoardSpec: 내부 코너 수, 칸 크기 mm).
            K: 자세 추정용 카메라 행렬 3x3 (캘리브레이션 전에는 프로파일의 근사 행렬).
            image_size: 이미지 크기 (가로, 세로) px.
            guide_cfg: 가이드 기준값 dict (min_iou, max_tilt_err_deg, max_roll_deg). 세션과 같은 dict 를 공유한다.
            calib_cfg: calibration.yaml 내용 (capture, detection 섹션을 쓴다).
        """
        cap = calib_cfg["capture"]
        self.board = board  # 체커보드 사양
        self.K = K  # 자세 추정용 카메라 행렬
        self.image_size = tuple(image_size)  # (가로, 세로) px
        self.gcfg = guide_cfg  # 가이드 기준값 (세션과 공유하는 dict)
        self.still_frames = int(cap["still_frames"])  # 정지 판정에 필요한 연속 프레임 수
        self.still_px = float(cap["still_max_motion_px"])  # 정지 판정 코너 이동량 상한 (px)
        self.min_sharp = float(cap["min_sharpness"])  # 선명도(Laplacian 분산) 하한
        # 미리보기 검출 해상도: 설정값과 '가로 800px 이상' 중 큰 쪽 (저해상도 카메라 대비)
        self.preview_scale = min(1.0, max(float(calib_cfg.get("detection", {}).get("preview_scale", 0.25)),  # 라이브 검출용 축소 비율
                                          800.0 / self.image_size[0]))
        self._hist: deque[np.ndarray] = deque(maxlen=self.still_frames + 1)  # 최근 프레임들의 코너 좌표 (정지 판정용)

    def reset(self) -> None:
        """정지 판정 이력을 지운다 (목표가 바뀌었을 때)."""
        self._hist.clear()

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

    def evaluate(self, frame: np.ndarray, target: GuideTarget | None) -> FrameState:
        """프레임 한 장을 판정한다 (저장은 안 함): 보드 검출, 자세 추정, 정지·선명도·수평·위치(IoU)·기울기 검사,
        그리고 화면 안내(_make_hints)를 만든다.

        인자:
            frame: 카메라 원본 프레임 (흑백 (H,W) 또는 컬러 (H,W,3) uint8, 크기 = 센서 해상도).
            target: 맞춰야 할 목표 (이 카메라 화면 기준 윤곽). None 이면 위치·기울기 검사는 하지 않는다.

        반환:
            FrameState (판정 결과 + 안내).
        """
        st = FrameState(target=target)
        gray = to_gray(frame)  # 컬러 프레임이면 판정용으로 한 번만 흑백 변환 (원본 프레임은 그대로)
        det = detect_checkerboard(gray, self.board, scale=self.preview_scale, accurate=False)
        if det is None and self.preview_scale < 1.0:
            # 축소 이미지에서 못 찾으면 (보드가 작거나 많이 기울었을 때) 해상도를 올려서 한 번 더
            det = detect_checkerboard(gray, self.board, scale=min(1.0, self.preview_scale * 2),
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
        sh = sharpness(gray, det)
        st.sharp = Check(sh >= self.min_sharp, sh, self.min_sharp)
        roll_ok = pose is not None and abs(pose.roll_deg) <= g["max_roll_deg"]
        st.roll = Check(roll_ok, None if pose is None else pose.roll_deg, g["max_roll_deg"])
        t = target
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
