"""체커보드 검출."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from core.profile import BoardSpec


@dataclass
class Detection:
    """체커보드 검출 결과: 원본 해상도 코너 좌표와 패턴 크기."""
    corners: np.ndarray        # (N,1,2) float32, 원본 해상도 좌표
    pattern_size: tuple[int, int]  # (내부 코너 가로, 세로)

    @property
    def outline(self) -> np.ndarray:
        """보드 바깥쪽 4개 코너 (4,2): 좌상, 우상, 우하, 좌하 (검출 순서 기준).

        반환:
            (4, 2) float32: 첫 코너, 첫 줄 끝, 마지막 코너, 마지막 줄 처음.
        """
        c = self.corners.reshape(-1, 2)
        cols, rows = self.pattern_size
        return np.array([c[0], c[cols - 1], c[-1], c[-cols]], np.float32)


def to_gray(img: np.ndarray) -> np.ndarray:
    """컬러 이미지면 흑백으로 바꾼다 (코너 검출·선명도 계산 내부용. 화면·저장 영상은 컬러 그대로 둔다).

    인자:
        img: 입력 이미지 (numpy 배열, 흑백 (H,W) 또는 컬러 (H,W,3), uint8).

    반환:
        (H, W) 흑백 이미지.
    """
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


_to_gray = to_gray  # 예전 이름 (호환용)


def detect_checkerboard(img: np.ndarray, board: BoardSpec, scale: float = 1.0,
                        accurate: bool = True) -> Detection | None:
    """내부 코너가 전부 검출되면 Detection, 아니면 None.

    scale < 1 이면 축소 이미지에서 먼저 찾고 원본 해상도에서 서브픽셀 보정한다 (미리보기용).
    accurate=True 면 findChessboardCornersSB (정확도 높음, 느림) 를 사용한다.

    인자:
        img: 입력 이미지 (numpy 배열, 흑백 (H,W) 또는 컬러 (H,W,3), uint8).
        board: 체커보드 사양 (BoardSpec: 내부 코너 수, 칸 크기 mm).
        scale: 먼저 찾을 축소 비율 (0~1). 1 이면 원본에서 바로 찾는다.
        accurate: True 면 정밀 검출기(findChessboardCornersSB)를 먼저 쓴다. 실패하면 일반 검출기.

    반환:
        Detection (코너는 원본 해상도 좌표) 또는 None.

    사용 예:
        det = detect_checkerboard(img, board, scale=0.3, accurate=False)   # 미리보기용
        if det: print(det.outline)
    """
    gray = to_gray(img)
    ps = board.pattern_size
    small = gray if scale >= 1.0 else cv2.resize(gray, None, fx=scale, fy=scale,
                                                 interpolation=cv2.INTER_AREA)
    corners = None
    if accurate:
        ok, c = cv2.findChessboardCornersSB(
            small, ps, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
            | cv2.CALIB_CB_ACCURACY)
        if ok:
            corners = c
    if corners is None:
        ok, c = cv2.findChessboardCorners(
            small, ps, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FAST_CHECK)
        if not ok:
            return None
        corners = c
    corners = corners.astype(np.float32)
    if scale < 1.0:
        corners /= scale
    # 원본 해상도 서브픽셀 보정. 창 크기는 칸 크기에 맞춘다.
    pts = corners.reshape(-1, 2)
    sq_px = float(np.median(np.linalg.norm(np.diff(pts[: ps[0]], axis=0), axis=1)))
    win = int(max(3, min(15, sq_px * 0.25)))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    corners = cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), crit)
    return Detection(corners=corners, pattern_size=ps)


def sharpness(img: np.ndarray, det: Detection | None = None) -> float:
    """선명도 (Laplacian 분산). det 가 있으면 보드 영역만 계산.

    인자:
        img: 입력 이미지 (numpy 배열, 흑백 (H,W) 또는 컬러 (H,W,3), uint8).
        det: 체커보드 검출 결과 (Detection). None 이면 검출 실패.

    반환:
        Laplacian 분산 (클수록 선명). 기준값은 calibration.yaml 의 min_sharpness.
    """
    gray = to_gray(img)
    if det is not None:
        x, y, w, h = cv2.boundingRect(det.corners.reshape(-1, 2))
        gray = gray[max(y, 0): y + h, max(x, 0): x + w]
        if gray.size == 0:
            return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def draw_detection(img: np.ndarray, det: Detection | None) -> np.ndarray:
    """검출된 코너를 이미지 위에 그린다 (수동 촬영 미리보기용).

    인자:
        img: 입력 이미지 (numpy 배열, 흑백 (H,W) 또는 컬러 (H,W,3), uint8).
        det: 체커보드 검출 결과 (Detection). None 이면 검출 실패.

    반환:
        코너를 그린 BGR 이미지 (원본은 바꾸지 않음).
    """
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    if det is not None:
        cv2.drawChessboardCorners(vis, det.pattern_size, det.corners, True)
    return vis
