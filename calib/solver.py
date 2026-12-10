"""cv2.calibrateCamera 실행."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class CalibrationResult:
    """cv2.calibrateCamera 결과: 카메라 행렬 K, 왜곡 계수, RMS, 사진별 오차 등."""
    camera_matrix: np.ndarray            # K (3,3)
    dist_coeffs: np.ndarray              # (1,5) k1 k2 p1 p2 k3
    rms: float                           # 전체 RMS 재투영 오차 (px)
    per_view_errors: np.ndarray          # 사진별 RMS 재투영 오차 (px)
    image_size: tuple[int, int]          # (w, h)
    image_names: list[str]  # 계산에 쓴 사진 이름 (per_view_errors 와 같은 순서)
    rvecs: list[np.ndarray] = field(default_factory=list)  # 사진별 보드 회전 벡터
    tvecs: list[np.ndarray] = field(default_factory=list)  # 사진별 보드 위치 (mm)
    std_intrinsics: np.ndarray | None = None  # 내부 파라미터 표준편차 (fx, fy, cx, cy, ...)

    def summary(self) -> dict:
        """사람이 보는 요약 (RMS, fx, fy, cx, cy, 왜곡 계수, 장수, 표준편차).

        반환:
            {rms_px, fx, fy, cx, cy, dist, n_images, std?}.
        """
        K, d = self.camera_matrix, self.dist_coeffs.ravel()
        out = {
            "rms_px": round(float(self.rms), 4),
            "fx": float(K[0, 0]), "fy": float(K[1, 1]),
            "cx": float(K[0, 2]), "cy": float(K[1, 2]),
            "dist": [float(x) for x in d],
            "n_images": len(self.image_names),
        }
        if self.std_intrinsics is not None:
            s = self.std_intrinsics.ravel()
            out["std"] = {"fx": float(s[0]), "fy": float(s[1]), "cx": float(s[2]), "cy": float(s[3])}
        return out


def per_view_rms(obj_pts, img_pts, rvecs, tvecs, K, dist) -> np.ndarray:
    """사진별 RMS 재투영 오차를 직접 계산한다.

    인자:
        obj_pts: 사진별 보드 3D 코너 좌표 목록. 각 원소 (N,3) float32, 단위 mm, z=0.
        img_pts: 사진별 검출 코너 좌표 목록. 각 원소 (N,1,2) float32, 단위 px.
        rvecs: 사진별 회전 벡터.
        tvecs: 사진별 이동 벡터.
        K: 카메라 행렬 3x3 (fx, fy, cx, cy 단위 px). 캘리브레이션 전에는 프로파일의 근사 행렬.
        dist: 왜곡 계수 (k1, k2, p1, p2, k3). None 이면 왜곡 없음.

    반환:
        (사진 수,) px.
    """
    errs = []
    for o, i, r, t in zip(obj_pts, img_pts, rvecs, tvecs):
        p, _ = cv2.projectPoints(o, r, t, K, dist)
        errs.append(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - i.reshape(-1, 2)) ** 2, axis=1))))
    return np.array(errs)


def calibrate(obj_pts: list[np.ndarray], img_pts: list[np.ndarray], image_size: tuple[int, int],
              image_names: list[str] | None = None, flags: int = 0) -> CalibrationResult:
    """코너 좌표들로 cv2.calibrateCameraExtended 를 실행해 CalibrationResult 를 만든다 (최소 3장).

    인자:
        obj_pts: 사진별 보드 3D 코너 좌표 목록. 각 원소 (N,3) float32, 단위 mm, z=0.
        img_pts: 사진별 검출 코너 좌표 목록. 각 원소 (N,1,2) float32, 단위 px.
        image_size: 이미지 크기 (가로, 세로) px.
        image_names: 사진 이름 목록. None 이면 img000, img001 ...
        flags: cv2.calibrateCamera 플래그 (0 = 기본, 5개 왜곡 계수 모두 추정).

    반환:
        CalibrationResult.

    예외:
        ValueError: 3장 미만일 때.

    사용 예:
        res = calibrate(obj_pts, img_pts, (2592, 1944))
        print(res.summary())
    """
    if len(obj_pts) < 3:
        raise ValueError("캘리브레이션에는 최소 3장이 필요합니다 (권장 15장 이상).")
    names = image_names or [f"img{i:03d}" for i in range(len(obj_pts))]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-7)
    rms, K, dist, rvecs, tvecs, std_in, _std_ex, pve = cv2.calibrateCameraExtended(
        obj_pts, img_pts, image_size, None, None, flags=flags, criteria=crit)
    return CalibrationResult(
        camera_matrix=K, dist_coeffs=dist.reshape(1, -1), rms=float(rms),
        per_view_errors=pve.ravel().astype(float), image_size=tuple(image_size),
        image_names=list(names), rvecs=list(rvecs), tvecs=list(tvecs), std_intrinsics=std_in)
