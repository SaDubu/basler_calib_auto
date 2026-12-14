"""가이드 목표 생성.

화면을 3x3 위치로 나누고, 위치마다 5개 포즈(정면 + 상하좌우로 약 30° 기울임)를 만든다.
각 목표는 실제 보드 치수와 근사 카메라 행렬로 화면에 투영한 사각형(기울이면 사다리꼴)이다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from core.profile import BoardSpec
from .pose import normal_from_rvec, yaw_pitch_from_normal

# (이름, yaw, pitch 부호). yaw>0: 왼쪽이 멀어짐, pitch>0: 아래쪽이 멀어짐
POSES = [
    ("front", 0, 0),
    ("left_far", 1, 0),
    ("right_far", -1, 0),
    ("top_far", 0, -1),
    ("bottom_far", 0, 1),
]
POSE_LABEL_KO = {
    "front": "정면",
    "left_far": "왼쪽을 멀리",
    "right_far": "오른쪽을 멀리",
    "top_far": "위쪽을 멀리",
    "bottom_far": "아래쪽을 멀리",
}
POSE_LABEL_EN = {
    "front": "front", "left_far": "left side away", "right_far": "right side away",
    "top_far": "top side away", "bottom_far": "bottom side away",
}


@dataclass
class GuideTarget:
    """가이드 목표 하나: 화면 위치(3x3 칸), 포즈(정면/기울임), 목표 자세(rvec, tvec), 화면상 윤곽, 진행 상태."""
    id: int  # 목표 번호 (촬영 순서)
    pos: tuple[int, int]          # (col, row) 위치 격자
    pose: str                     # POSES 이름
    rvec: np.ndarray  # 목표 보드 회전 벡터
    tvec: np.ndarray  # 목표 보드 위치 (mm)
    outline: np.ndarray           # (4,2) 내부 코너 기준 사각형 (화면 좌표)
    yaw_deg: float  # 목표 좌우 기울기 (°)
    pitch_deg: float  # 목표 상하 기울기 (°)
    done: bool = False  # 촬영 완료
    skipped: bool = False  # 사용자가 건너뜀
    recapture: bool = False  # 이상치 제거로 재촬영 요청됨
    image_name: str | None = None  # 이 목표로 찍은 사진 파일 이름
    meta: dict = field(default_factory=dict)  # 추가 정보 (예비)

    @property
    def normal(self) -> np.ndarray:
        """목표 보드 면의 법선 벡터 (기울기 차이 계산용).

        반환:
            단위 법선 (3,).
        """
        return normal_from_rvec(self.rvec)

    @property
    def label_ko(self) -> str:
        """사람이 읽는 목표 이름 (예: '왼쪽 위 · 왼쪽을 멀리').

        반환:
            예: '왼쪽 위 · 왼쪽을 멀리'.
        """
        names = [["왼쪽 위", "위", "오른쪽 위"], ["왼쪽", "가운데", "오른쪽"],
                 ["왼쪽 아래", "아래", "오른쪽 아래"]]
        c, r = self.pos
        return f"{names[r][c]} · {POSE_LABEL_KO[self.pose]}"

    @property
    def label_en(self) -> str:
        """영어 목표 이름 (한글 글꼴이 없을 때).

        반환:
            예: 'pos(0,0) left side away'.
        """
        return f"pos({self.pos[0]},{self.pos[1]}) {POSE_LABEL_EN[self.pose]}"


def board_outline_3d(board: BoardSpec) -> np.ndarray:
    """내부 코너 바깥 4점 (Detection.outline 과 같은 순서).

    인자:
        board: 체커보드 사양 (BoardSpec: 내부 코너 수, 칸 크기 mm).

    반환:
        (4, 3) float32, 단위 mm.
    """
    w = (board.inner_cols - 1) * board.square_mm
    h = (board.inner_rows - 1) * board.square_mm
    return np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]], np.float32)


def board_full_3d(board: BoardSpec) -> np.ndarray:
    """바깥 칸까지 포함한 보드 4점 (화면 안에 들어오는지 확인용).

    인자:
        board: 체커보드 사양 (BoardSpec: 내부 코너 수, 칸 크기 mm).

    반환:
        (4, 3) float32, 단위 mm.
    """
    s = board.square_mm
    w = board.inner_cols * s
    h = board.inner_rows * s
    return np.array([[-s, -s, 0], [w, -s, 0], [w, h, 0], [-s, h, 0]], np.float32)


def _rot(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """yaw(좌우), pitch(상하) 기울기 각도로 회전 행렬을 만든다.

    인자:
        yaw_deg: 좌우 기울기 (°). + 면 왼쪽 모서리가 카메라에서 멀어짐.
        pitch_deg: 상하 기울기 (°). + 면 아래쪽 모서리가 카메라에서 멀어짐.

    반환:
        3x3 회전 행렬.
    """
    # yaw: y축 회전 (+ 면 오른쪽이 가까워짐 = 왼쪽이 멀어짐), pitch: x축 회전 (+ 면 아래쪽이 멀어짐)
    ry = cv2.Rodrigues(np.array([0, np.radians(yaw_deg), 0]))[0]
    rx = cv2.Rodrigues(np.array([np.radians(pitch_deg), 0, 0]))[0]
    return rx @ ry


def make_target_pose(board: BoardSpec, K: np.ndarray, image_size: tuple[int, int],
                     center_uv: tuple[float, float], yaw_deg: float, pitch_deg: float,
                     board_fill: float, margin_px: float = 20,
                     distance_mm: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """화면 위치 center_uv 에 보드 중심이 오고 보드 폭이 화면의 board_fill 정도인 포즈.

    distance_mm 를 주면 board_fill 대신 "카메라~보드 거리"로 크기를 정한다 (실제 작업 거리에 맞출 때).

    화면 밖으로 나가면 보드를 화면 중앙 쪽으로 옮기고, 그래도 안 되면 조금 멀리 둔다.

    인자:
        board: 체커보드 사양 (BoardSpec: 내부 코너 수, 칸 크기 mm).
        K: 카메라 행렬 3x3 (fx, fy, cx, cy 단위 px). 캘리브레이션 전에는 프로파일의 근사 행렬.
        image_size: 이미지 크기 (가로, 세로) px.
        center_uv: 보드 중심을 둘 화면 위치 (u, v) px.
        yaw_deg: 좌우 기울기 (°). + 면 왼쪽 모서리가 카메라에서 멀어짐.
        pitch_deg: 상하 기울기 (°). + 면 아래쪽 모서리가 카메라에서 멀어짐.
        board_fill: 목표 보드 폭 / 화면 폭 비율 (예: 0.4).
        margin_px: 보드 바깥 칸과 화면 가장자리 사이 최소 여백 (px).
        distance_mm: 카메라에서 보드 중심까지 목표 거리 (mm). None 이면 board_fill 로 계산.

    반환:
        (rvec, tvec).

    예외:
        ValueError: 60번 조정해도 화면 안에 안 들어갈 때 (board_fill 을 줄일 것).
    """
    w, h = image_size
    R = _rot(yaw_deg, pitch_deg)
    full = board_full_3d(board)
    c3 = board_outline_3d(board).mean(axis=0)
    bw = float(full[1, 0] - full[0, 0])
    z = float(distance_mm) if distance_mm else K[0, 0] * bw / (board_fill * w)
    u, v = center_uv
    for _ in range(60):
        c_cam = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
        t = c_cam - R @ c3
        rvec = cv2.Rodrigues(R)[0].reshape(3)
        p, _ = cv2.projectPoints(full, rvec, t, K, np.zeros(5))
        p = p.reshape(-1, 2)
        if (p[:, 0].min() >= margin_px and p[:, 1].min() >= margin_px
                and p[:, 0].max() <= w - margin_px and p[:, 1].max() <= h - margin_px):
            return rvec, t
        u += (K[0, 2] - u) * 0.15
        v += (K[1, 2] - v) * 0.15
        z *= 1.03
    raise ValueError("목표 포즈가 화면 안에 들어가지 않습니다. board_fill 을 줄이세요.")


def generate_targets(board: BoardSpec, K: np.ndarray, image_size: tuple[int, int],
                     grid: tuple[int, int] = (3, 3), tilt_deg: float = 30.0,
                     board_fill: float = 0.4, edge: float = 0.2,
                     distance_mm: float | None = None) -> list[GuideTarget]:
    """목표 목록. 순서: 정면 9개 -> 기울임 포즈 (위치를 섞어서 골고루).

    인자:
        board: 체커보드 사양 (BoardSpec: 내부 코너 수, 칸 크기 mm).
        K: 카메라 행렬 3x3 (fx, fy, cx, cy 단위 px). 캘리브레이션 전에는 프로파일의 근사 행렬.
        image_size: 이미지 크기 (가로, 세로) px.
        grid: 격자 칸 수 (가로, 세로).
        tilt_deg: 기울임 목표 각도 (°).
        board_fill: 목표 보드 폭 / 화면 폭 비율 (예: 0.4).
        edge: 가장자리 위치를 화면 끝에서 얼마나 안쪽에 둘지 (화면 비율).
        distance_mm: 카메라~보드 목표 거리 (mm). 주면 board_fill 대신 이 거리로 가이드 크기를 정한다.

    반환:
        GuideTarget 목록 (기본 3x3x5 = 45개).

    사용 예:
        targets = generate_targets(board, K, (2592, 1944))
        print(len(targets), targets[0].label_ko)
    """
    w, h = image_size
    gc, gr = grid
    xs = np.linspace(edge, 1 - edge, gc) * w if gc > 1 else [w / 2]
    ys = np.linspace(edge, 1 - edge, gr) * h if gr > 1 else [h / 2]
    obj = board_outline_3d(board)
    targets: list[GuideTarget] = []
    positions = [(c, r) for r in range(gr) for c in range(gc)]
    order = [(p, POSES[0]) for p in positions]
    for k, pose in enumerate(POSES[1:]):
        # 위치 순서를 포즈마다 돌려서 같은 위치가 연달아 나오지 않게 한다
        rot = positions[k * 2 % len(positions):] + positions[: k * 2 % len(positions)]
        order += [(p, pose) for p in rot]
    for i, ((c, r), (name, sy, sp)) in enumerate(order):
        rvec, tvec = make_target_pose(board, K, image_size, (xs[c], ys[r]),
                                      sy * tilt_deg, sp * tilt_deg, board_fill,
                                      distance_mm=distance_mm)
        outline, _ = cv2.projectPoints(obj, rvec, tvec, K, np.zeros(5))
        yaw, pitch = yaw_pitch_from_normal(normal_from_rvec(rvec))
        targets.append(GuideTarget(id=i, pos=(c, r), pose=name, rvec=rvec, tvec=tvec,
                                   outline=outline.reshape(4, 2).astype(np.float32),
                                   yaw_deg=yaw, pitch_deg=pitch))
    return targets


def polygon_iou(a: np.ndarray, b: np.ndarray) -> float:
    """두 볼록 사각형의 IoU.

    인자:
        a: 첫 사각형 (4, 2) px.
        b: 둘째 사각형 (4, 2) px.

    반환:
        0~1 (1 = 완전히 겹침).
    """
    a = cv2.convexHull(a.reshape(-1, 2).astype(np.float32))
    b = cv2.convexHull(b.reshape(-1, 2).astype(np.float32))
    inter, _ = cv2.intersectConvexConvex(a, b)
    ua = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / ua) if ua > 0 else 0.0
