"""스테레오 캘리브레이션 계산과 검증 (카메라 비의존, 코너 좌표만 받는다).

흐름 (run_stereo_calibration):
1. 검증용 쌍을 따로 떼어 둔다 (학습에 쓰지 않음)
2. 카메라별 내부 파라미터: 주어진 값(모노 결과) 또는 쌍 사진으로 모노와 같은 방식(이상치 제거 포함)으로 계산
3. 외부 파라미터: 내부 고정 stereoCalibrate + 쌍별 이상치 제거 (모노와 같은 select_outliers 규칙)
4. (선택) 결합 미세 조정: 내부까지 함께 조정, 검증 지표가 좋아질 때만 채택
5. 정렬(rectify)
6. 검증: 에피폴라 오차, 정렬 후 행 차이, 삼각측량한 칸 길이·대각선·평면도

    rep = run_stereo_calibration(board, corners_l, corners_r, names, (2048, 1536), calib_cfg)
    print(rep.result.baseline_mm, rep.validation['passed'])
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from core.profile import BoardSpec
from .evaluate import calibrate_with_outlier_removal, coverage_cells, select_outliers

CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-7)

DEFAULT_STEREO_CFG = {
    "target_pairs": 20, "min_pairs": 12, "holdout_fraction": 0.2, "min_holdout": 3,
    "right_min_iou": 0.4, "rectify_alpha": 0.0, "rectify_zero_disparity": False, "refine": "fixed",
    "max_pair_dt_ms": None, "distances": 3,
}
DEFAULT_STEREO_ACCEPT = {
    "max_rms_px": 0.3, "max_epipolar_mean_px": 0.15, "max_row_err_p95_px": 0.25,
    "max_length_err_pct": 0.1, "max_plane_rms_mm": 0.1,
}


def stereo_config(calib_cfg: dict) -> tuple[dict, dict]:
    """calibration.yaml 의 stereo / acceptance_stereo 섹션을 기본값과 합쳐 돌려준다.

    인자:
        calib_cfg: calibration.yaml 내용.

    반환:
        (stereo 설정, 스테레오 합격 기준).
    """
    return ({**DEFAULT_STEREO_CFG, **(calib_cfg.get("stereo") or {})},
            {**DEFAULT_STEREO_ACCEPT, **(calib_cfg.get("acceptance_stereo") or {})})


# ====================================================================== 결과 데이터
@dataclass
class StereoResult:
    """stereoCalibrate 결과: 두 카메라 내부 파라미터, 외부 파라미터(R, T), E, F, 오차."""
    K1: np.ndarray  # 왼쪽 카메라 행렬
    D1: np.ndarray  # 왼쪽 왜곡 계수 (1, 5)
    K2: np.ndarray  # 오른쪽 카메라 행렬
    D2: np.ndarray  # 오른쪽 왜곡 계수 (1, 5)
    R: np.ndarray   # 왼쪽 → 오른쪽 회전 (X_오른쪽 = R·X_왼쪽 + T)
    T: np.ndarray   # 왼쪽 → 오른쪽 이동 (3, 1) mm
    E: np.ndarray   # 기본 행렬 (essential)
    F: np.ndarray   # 기초 행렬 (fundamental, 왜곡 보정된 픽셀 좌표 기준)
    rms: float      # 전체 재투영 RMS (px)
    per_pair_errors: np.ndarray  # (N, 2) 쌍별 [왼쪽, 오른쪽] RMS (px)
    pair_names: list[str]        # 쌍 이름
    image_size: tuple[int, int]  # (가로, 세로) px
    mode: str = "fixed"          # fixed = 내부 고정, joint = 내부까지 함께 조정

    @property
    def baseline_mm(self) -> float:
        """두 카메라 중심 사이 거리 (mm).

        반환:
            |T|.
        """
        return float(np.linalg.norm(self.T))

    @property
    def angle_deg(self) -> float:
        """두 카메라 사이 회전 각도 (°, 수렴형이면 두 카메라 toe-in 합).

        반환:
            회전 각도.
        """
        return float(np.degrees(np.linalg.norm(cv2.Rodrigues(self.R)[0])))

    def summary(self) -> dict:
        """사람이 보는 요약.

        반환:
            {rms_px, baseline_mm, angle_deg, T_mm, n_pairs, max_pair_error_px, mode}.
        """
        return {
            "rms_px": round(self.rms, 4), "baseline_mm": round(self.baseline_mm, 3),
            "angle_deg": round(self.angle_deg, 3),
            "T_mm": [round(float(v), 3) for v in self.T.ravel()],
            "n_pairs": len(self.pair_names),
            "max_pair_error_px": round(float(self.per_pair_errors.max()), 4) if len(self.pair_names) else None,
            "mode": self.mode,
        }


def stereo_calibrate(obj_pts: list[np.ndarray], img_l: list[np.ndarray], img_r: list[np.ndarray],
                     K1: np.ndarray, D1: np.ndarray, K2: np.ndarray, D2: np.ndarray,
                     image_size: tuple[int, int], pair_names: list[str] | None = None,
                     fix_intrinsic: bool = True) -> StereoResult:
    """cv2.stereoCalibrateExtended 로 외부 파라미터(R, T)를 구한다 (최소 3쌍).

    인자:
        obj_pts: 쌍별 보드 3D 코너 좌표 (N,3) float32 mm.
        img_l: 쌍별 왼쪽 코너 (N,1,2) float32 px.
        img_r: 쌍별 오른쪽 코너 (같은 순서로 맞춰져 있어야 함).
        K1: 왼쪽 카메라 행렬. D1: 왼쪽 왜곡 계수.
        K2: 오른쪽 카메라 행렬. D2: 오른쪽 왜곡 계수.
        image_size: (가로, 세로) px.
        pair_names: 쌍 이름. None 이면 pair000 ...
        fix_intrinsic: True 면 내부 파라미터 고정, False 면 내부까지 함께 미세 조정 (초기값으로 사용).

    반환:
        StereoResult.

    예외:
        ValueError: 3쌍 미만일 때.
    """
    if len(obj_pts) < 3:
        raise ValueError("스테레오 캘리브레이션에는 최소 3쌍이 필요합니다.")
    names = pair_names or [f"pair{i:03d}" for i in range(len(obj_pts))]
    flags = cv2.CALIB_FIX_INTRINSIC if fix_intrinsic else cv2.CALIB_USE_INTRINSIC_GUESS
    out = cv2.stereoCalibrateExtended(
        obj_pts, img_l, img_r, K1.copy(), D1.copy(), K2.copy(), D2.copy(), tuple(image_size),
        np.eye(3), np.zeros((3, 1)), flags=flags, criteria=CRITERIA)
    rms, k1, d1, k2, d2, R, T, E, F, _rv, _tv, pve = out
    return StereoResult(K1=k1, D1=d1.reshape(1, -1), K2=k2, D2=d2.reshape(1, -1), R=R,
                        T=T.reshape(3, 1), E=E, F=F, rms=float(rms),
                        per_pair_errors=np.asarray(pve, float).reshape(-1, 2), pair_names=list(names),
                        image_size=tuple(image_size), mode="fixed" if fix_intrinsic else "joint")


@dataclass
class StereoOutlierReport:
    """쌍별 이상치 제거 결과 (모노 OutlierReport 와 같은 형식)."""
    result: StereoResult
    removed: list[dict] = field(default_factory=list)    # [{name, error_px, iteration, threshold_px}]
    recapture: list[dict] = field(default_factory=list)  # 빼면 커버리지가 비어 남긴 쌍
    history: list[dict] = field(default_factory=list)    # 반복별 {iteration, rms, n, threshold_px}
    stop_reason: str = ""

    def to_dict(self) -> dict:
        """리포트용 dict.

        반환:
            {removed, recapture, history, stop_reason, per_pair_errors}.
        """
        return {"removed": self.removed, "recapture": self.recapture, "history": self.history,
                "stop_reason": self.stop_reason,
                "per_pair_errors": {n: [round(float(e[0]), 4), round(float(e[1]), 4)] for n, e in
                                    zip(self.result.pair_names, self.result.per_pair_errors)}}


def stereo_calibrate_with_outlier_removal(
        obj_pts, img_l, img_r, K1, D1, K2, D2, image_size, pair_names, factor: float = 2.0,
        min_error_px: float = 0.3, max_drop_fraction: float = 0.1, max_iterations: int = 5,
        converge_px: float = 0.01, min_pairs: int = 12, grid: tuple[int, int] = (8, 6),
        protect_coverage: bool = True, fix_intrinsic: bool = True) -> StereoOutlierReport:
    """stereoCalibrate -> 쌍별 이상치 제거 -> 재계산 반복. 이상치 규칙은 모노와 같은 select_outliers.

    쌍의 오차는 왼쪽/오른쪽 RMS 중 큰 값, 커버리지는 왼쪽·오른쪽 격자 칸을 따로 센다.

    인자:
        obj_pts, img_l, img_r, K1, D1, K2, D2, image_size, pair_names: stereo_calibrate 와 같음.
        factor, min_error_px, max_drop_fraction, max_iterations, converge_px: 모노 이상치 규칙과 같음.
        min_pairs: 이 쌍 수 아래로는 빼지 않는다.
        grid: 커버리지 격자 (가로, 세로).
        protect_coverage: True 면 빼면 화면 칸이 비는 쌍은 빼지 않는다.
        fix_intrinsic: stereo_calibrate 와 같음.

    반환:
        StereoOutlierReport.
    """
    idx = list(range(len(obj_pts)))
    removed, recapture, history = [], [], []
    seen: set[str] = set()
    stop = "max_iterations"
    res = None
    for it in range(max_iterations + 1):
        res = stereo_calibrate([obj_pts[i] for i in idx], [img_l[i] for i in idx], [img_r[i] for i in idx],
                               K1, D1, K2, D2, image_size, [pair_names[i] for i in idx], fix_intrinsic)
        history.append({"iteration": it, "rms": round(res.rms, 5), "n": len(idx)})
        if it > 0 and abs(history[-2]["rms"] - res.rms) < converge_px:
            stop = "converged"
            break
        if it == max_iterations:
            break
        errs = res.per_pair_errors.max(axis=1)
        cells = None
        if protect_coverage:
            cells = [{("L",) + c for c in coverage_cells(img_l[i], image_size, grid)}
                     | {("R",) + c for c in coverage_cells(img_r[i], image_size, grid)} for i in idx]
        sel = select_outliers(errs, cells, factor=factor, min_error_px=min_error_px,
                              max_drop_fraction=max_drop_fraction, min_keep=min_pairs)
        history[-1]["threshold_px"] = round(sel.threshold, 4)
        for k, lost in sel.protected:
            name = pair_names[idx[k]]
            if name not in seen:
                seen.add(name)
                recapture.append({"name": name, "error_px": round(float(errs[k]), 4),
                                  "uncovered_cells": sorted(lost)})
        for k in sel.drop:
            removed.append({"name": pair_names[idx[k]], "error_px": round(float(errs[k]), 4),
                            "iteration": it, "threshold_px": round(sel.threshold, 4)})
        if sel.stop:
            stop = sel.stop
            break
        drop = {idx[k] for k in sel.drop}
        idx = [i for i in idx if i not in drop]
    return StereoOutlierReport(result=res, removed=removed, recapture=recapture, history=history,
                               stop_reason=stop)


# ====================================================================== 정렬
@dataclass
class Rectification:
    """stereoRectify 결과."""
    R1: np.ndarray  # 왼쪽 정렬 회전
    R2: np.ndarray  # 오른쪽 정렬 회전
    P1: np.ndarray  # 왼쪽 정렬 투영 행렬 3x4
    P2: np.ndarray  # 오른쪽 정렬 투영 행렬 3x4
    Q: np.ndarray   # 시차 → 3D 변환 4x4
    roi1: tuple     # 왼쪽 유효 영역 (x, y, w, h)
    roi2: tuple     # 오른쪽 유효 영역
    alpha: float    # 0 = 유효 영역만, 1 = 원본 전체 보존
    zero_disparity: bool = False  # 두 화면 주점을 같게 맞췄는지


def rectify(res: StereoResult, alpha: float = 0.0, zero_disparity: bool = False) -> Rectification:
    """두 화면의 같은 점이 같은 행에 오도록 정렬 변환을 구한다.

    수렴형(안쪽으로 모은) 리그에서 zero_disparity=True 로 하면 두 주점을 화면 가운데로 맞추느라
    화면이 크게 확대된다 (예: 각 8° 모은 12 mm 리그에서 약 4.6배). 그래서 기본은 False 다.
    False 면 두 화면 주점의 x 가 달라서 시차에 일정한 차이(P2[0,2]-P1[0,2])가 더해지지만,
    3D 계산(Q 행렬, 삼각측량)에는 그대로 반영되므로 결과는 같다.

    인자:
        res: 스테레오 결과.
        alpha: 0 = 검은 테두리 없이 유효 영역만, 1 = 원본 화면 전체 보존.
        zero_disparity: True 면 두 화면 주점을 같게 (평행 리그용).

    반환:
        Rectification.
    """
    flags = cv2.CALIB_ZERO_DISPARITY if zero_disparity else 0
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        res.K1, res.D1, res.K2, res.D2, tuple(res.image_size), res.R, res.T,
        flags=flags, alpha=float(alpha))
    return Rectification(R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, roi1=tuple(int(v) for v in roi1),
                         roi2=tuple(int(v) for v in roi2), alpha=float(alpha),
                         zero_disparity=bool(zero_disparity))


def rectify_maps(res: StereoResult, rect: Rectification) -> tuple:
    """정렬 이미지를 만들 remap 표 (왼쪽, 오른쪽).

    인자:
        res: 스테레오 결과.
        rect: 정렬 결과.

    반환:
        ((map1x, map1y), (map2x, map2y)).
    """
    size = tuple(res.image_size)
    m1 = cv2.initUndistortRectifyMap(res.K1, res.D1, rect.R1, rect.P1, size, cv2.CV_32FC1)
    m2 = cv2.initUndistortRectifyMap(res.K2, res.D2, rect.R2, rect.P2, size, cv2.CV_32FC1)
    return m1, m2


# ====================================================================== 검증 지표
def _undistort_px(pts: np.ndarray, K: np.ndarray, D: np.ndarray, R=None, P=None) -> np.ndarray:
    """코너 좌표를 왜곡 보정(필요하면 정렬)한 픽셀 좌표로.

    인자:
        pts: (N,1,2) 또는 (N,2) px.
        K: 카메라 행렬. D: 왜곡 계수.
        R: 정렬 회전 (없으면 None). P: 새 투영 행렬 (없으면 K).

    반환:
        (N, 2) px.
    """
    p = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(p, K, D, R=R, P=K if P is None else P).reshape(-1, 2)


def fundamental_from(res: StereoResult) -> np.ndarray:
    """K1, K2, R, T 로 기초 행렬 F 를 다시 계산한다 (왜곡 보정된 픽셀 좌표 기준).

    인자:
        res: 스테레오 결과.

    반환:
        3x3 F.
    """
    t = res.T.ravel()
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(res.K2).T @ tx @ res.R @ np.linalg.inv(res.K1)
    return F / F[2, 2] if abs(F[2, 2]) > 1e-12 else F


def epipolar_errors(img_l: np.ndarray, img_r: np.ndarray, res: StereoResult) -> np.ndarray:
    """대응점이 상대 화면의 에피폴라선에서 떨어진 거리 (px, 양방향 평균). 왜곡 보정한 좌표로 계산.

    인자:
        img_l: 왼쪽 코너 (N,1,2). img_r: 오른쪽 코너 (같은 순서).
        res: 스테레오 결과.

    반환:
        (N,) px.
    """
    F = fundamental_from(res)
    x1 = np.hstack([_undistort_px(img_l, res.K1, res.D1), np.ones((len(img_l), 1))])
    x2 = np.hstack([_undistort_px(img_r, res.K2, res.D2), np.ones((len(img_r), 1))])
    l2 = x1 @ F.T          # 오른쪽 화면의 선
    l1 = x2 @ F            # 왼쪽 화면의 선
    d2 = np.abs(np.sum(l2 * x2, axis=1)) / np.hypot(l2[:, 0], l2[:, 1])
    d1 = np.abs(np.sum(l1 * x1, axis=1)) / np.hypot(l1[:, 0], l1[:, 1])
    return (d1 + d2) / 2


def rectified_points(img_l, img_r, res: StereoResult, rect: Rectification) -> tuple[np.ndarray, np.ndarray]:
    """코너를 정렬 화면 좌표로 옮긴다.

    인자:
        img_l: 왼쪽 코너. img_r: 오른쪽 코너.
        res: 스테레오 결과. rect: 정렬 결과.

    반환:
        (왼쪽 (N,2), 오른쪽 (N,2)) px.
    """
    return (_undistort_px(img_l, res.K1, res.D1, rect.R1, rect.P1),
            _undistort_px(img_r, res.K2, res.D2, rect.R2, rect.P2))


def rectified_row_errors(img_l, img_r, res: StereoResult, rect: Rectification) -> np.ndarray:
    """정렬 후 대응 코너의 행(y) 차이 |y_L - y_R| (원본 픽셀 크기로 환산한 px). 0 에 가까울수록 정렬이 정확하다.

    정렬 화면은 확대/축소될 수 있으므로 (P1 초점거리 ≠ K 초점거리) 원본 픽셀 크기로 되돌려서 비교한다.

    인자:
        img_l: 왼쪽 코너. img_r: 오른쪽 코너.
        res: 스테레오 결과. rect: 정렬 결과.

    반환:
        (N,) px.
    """
    a, b = rectified_points(img_l, img_r, res, rect)
    scale = (res.K1[1, 1] + res.K2[1, 1]) / 2 / rect.P1[1, 1]
    return np.abs(a[:, 1] - b[:, 1]) * scale


def triangulate(img_l, img_r, res: StereoResult, rect: Rectification) -> np.ndarray:
    """대응 코너를 삼각측량해 3D 좌표를 구한다 (정렬된 왼쪽 카메라 좌표계, mm).

    인자:
        img_l: 왼쪽 코너. img_r: 오른쪽 코너.
        res: 스테레오 결과. rect: 정렬 결과.

    반환:
        (N, 3) mm.
    """
    a, b = rectified_points(img_l, img_r, res, rect)
    X = cv2.triangulatePoints(rect.P1, rect.P2, a.T, b.T)
    return (X[:3] / X[3]).T


def board_metrics(pts3d: np.ndarray, board: BoardSpec) -> dict:
    """삼각측량한 보드 코너로 알려진 길이와 평면도를 검사한다.

    인자:
        pts3d: (N, 3) mm, 보드 코너 순서 (행 우선).
        board: 체커보드 사양 (칸 크기 = 정답 길이).

    반환:
        {square_err_mean_mm, square_err_max_mm, diag_mm, diag_err_mm, diag_err_pct, plane_rms_mm, depth_mm}.
    """
    cols, rows = board.inner_cols, board.inner_rows
    P = pts3d.reshape(rows, cols, 3)
    d = np.concatenate([np.linalg.norm(P[:, 1:] - P[:, :-1], axis=2).ravel(),
                        np.linalg.norm(P[1:, :] - P[:-1, :], axis=2).ravel()])
    sq_err = np.abs(d - board.square_mm)
    true_diag = board.square_mm * np.hypot(cols - 1, rows - 1)
    diag = (np.linalg.norm(P[-1, -1] - P[0, 0]) + np.linalg.norm(P[-1, 0] - P[0, -1])) / 2
    c = pts3d.mean(axis=0)
    _, s, vt = np.linalg.svd(pts3d - c)
    resid = (pts3d - c) @ vt[2]
    return {
        "square_err_mean_mm": float(sq_err.mean()), "square_err_max_mm": float(sq_err.max()),
        "diag_mm": float(diag), "diag_err_mm": float(diag - true_diag),
        "diag_err_pct": float(abs(diag - true_diag) / true_diag * 100),
        "plane_rms_mm": float(np.sqrt(np.mean(resid ** 2))), "depth_mm": float(c[2]),
    }


def split_holdout(n: int, fraction: float, min_holdout: int = 3, min_train: int = 3) -> tuple[list, list]:
    """검증용으로 떼어 둘 쌍을 고르게 고른다 (k 번째마다, 재현 가능).

    인자:
        n: 전체 쌍 수.
        fraction: 검증용 비율 (0~1). 0 이면 떼어 두지 않는다.
        min_holdout: 떼어 둘 때 최소 개수.
        min_train: 학습에 남겨야 할 최소 개수.

    반환:
        (학습 위치 목록, 검증 위치 목록).
    """
    if fraction <= 0 or n - min_holdout < min_train:
        return list(range(n)), []
    k = max(min_holdout, int(round(n * fraction)))
    k = min(k, n - min_train)
    hold = sorted({int(round(i * n / k + n / (2 * k))) % n for i in range(k)})
    train = [i for i in range(n) if i not in hold]
    return train, hold


def validate(img_l: list, img_r: list, names: list[str], res: StereoResult, rect: Rectification,
             board: BoardSpec, acceptance: dict) -> dict:
    """검증 지표를 계산하고 합격 기준과 비교한다.

    인자:
        img_l: 검증 쌍의 왼쪽 코너 목록. img_r: 오른쪽 코너 목록.
        names: 검증 쌍 이름.
        res: 스테레오 결과. rect: 정렬 결과.
        board: 체커보드 사양.
        acceptance: 합격 기준 (DEFAULT_STEREO_ACCEPT 형식).

    반환:
        {n_pairs, epipolar_mean_px, epipolar_max_px, row_err_mean_px, row_err_p95_px,
         length_err_pct, square_err_mean_mm, plane_rms_mm, per_pair: [...], checks: {...}, passed}.
    """
    per, epi, rows, lens, planes, sqs = [], [], [], [], [], []
    for n, a, b in zip(names, img_l, img_r):
        e = epipolar_errors(a, b, res)
        r = rectified_row_errors(a, b, res, rect)
        m = board_metrics(triangulate(a, b, res, rect), board)
        epi.append(e)
        rows.append(r)
        lens.append(m["diag_err_pct"])
        planes.append(m["plane_rms_mm"])
        sqs.append(m["square_err_mean_mm"])
        per.append({"name": n, "epipolar_mean_px": round(float(e.mean()), 4),
                    "row_err_max_px": round(float(r.max()), 4),
                    **{k: round(v, 4) for k, v in m.items()}})
    if not per:
        return {"n_pairs": 0, "passed": False, "checks": {}, "per_pair": [],
                "note": "검증할 쌍이 없습니다."}
    epi_a, row_a = np.concatenate(epi), np.concatenate(rows)
    out = {
        "n_pairs": len(per),
        "epipolar_mean_px": round(float(epi_a.mean()), 4), "epipolar_max_px": round(float(epi_a.max()), 4),
        "row_err_mean_px": round(float(row_a.mean()), 4),
        "row_err_p95_px": round(float(np.percentile(row_a, 95)), 4),
        "length_err_pct": round(float(np.mean(lens)), 4),
        "square_err_mean_mm": round(float(np.mean(sqs)), 4),
        "plane_rms_mm": round(float(np.mean(planes)), 4),
        "per_pair": per,
    }
    a = acceptance
    checks = {
        "rms": {"ok": res.rms <= a["max_rms_px"], "value": round(res.rms, 4), "limit": a["max_rms_px"]},
        "epipolar": {"ok": out["epipolar_mean_px"] <= a["max_epipolar_mean_px"],
                     "value": out["epipolar_mean_px"], "limit": a["max_epipolar_mean_px"]},
        "row_alignment": {"ok": out["row_err_p95_px"] <= a["max_row_err_p95_px"],
                          "value": out["row_err_p95_px"], "limit": a["max_row_err_p95_px"]},
        "length": {"ok": out["length_err_pct"] <= a["max_length_err_pct"],
                   "value": out["length_err_pct"], "limit": a["max_length_err_pct"]},
        "plane": {"ok": out["plane_rms_mm"] <= a["max_plane_rms_mm"],
                  "value": out["plane_rms_mm"], "limit": a["max_plane_rms_mm"]},
    }
    out["checks"] = checks
    out["passed"] = all(c["ok"] for c in checks.values())
    return out


# ====================================================================== 전체 흐름
@dataclass
class StereoReport:
    """스테레오 캘리브레이션 전체 결과."""
    result: StereoResult                 # 채택한 결과
    rect: Rectification                  # 정렬
    outlier: StereoOutlierReport         # 쌍별 이상치 제거 기록
    validation: dict                     # 검증 지표 (검증용 쌍 기준)
    holdout: list[str]                   # 검증용으로 떼어 둔 쌍 이름
    intrinsics_source: dict              # {'left': 'given'|'computed', 'right': ...}
    mono: dict = field(default_factory=dict)       # 쌍 사진으로 계산한 내부 파라미터 리포트 {역할: OutlierReport}
    refine: dict = field(default_factory=dict)     # 결합 조정 시도 기록
    warnings: list[str] = field(default_factory=list)  # 사용자에게 보여줄 경고

    @property
    def passed(self) -> bool:
        """합격 여부 (검증 지표 기준).

        반환:
            모든 기준 통과면 True.
        """
        return bool(self.validation.get("passed"))

    def to_dict(self) -> dict:
        """report.json 에 넣을 dict.

        반환:
            요약, 이상치, 검증, 경고 등.
        """
        return {
            "summary": self.result.summary(), "passed": self.passed,
            "validation": self.validation, "outlier": self.outlier.to_dict(),
            "holdout": self.holdout, "intrinsics_source": self.intrinsics_source,
            "mono": {k: {"rms": round(v.result.rms, 4), "coverage": round(v.coverage, 4), **v.to_dict()}
                     for k, v in self.mono.items()},
            "refine": self.refine, "warnings": self.warnings,
            "rectify": {"alpha": self.rect.alpha, "zero_disparity": self.rect.zero_disparity,
                        "roi_left": self.rect.roi1, "roi_right": self.rect.roi2},
        }


def run_stereo_calibration(board: BoardSpec, img_l: list[np.ndarray], img_r: list[np.ndarray],
                           names: list[str], image_size: tuple[int, int], calib_cfg: dict,
                           intrinsics: dict | None = None,
                           mono_extra: dict | None = None) -> StereoReport:
    """스테레오 캘리브레이션 전체 흐름 (검증용 분리 → 내부 → 외부+이상치 → 결합 조정(선택) → 정렬 → 검증).

    인자:
        board: 체커보드 사양.
        img_l: 쌍별 왼쪽 코너 (N,1,2). img_r: 쌍별 오른쪽 코너 (왼쪽과 같은 순서로 맞춰져 있어야 함).
        names: 쌍 이름.
        image_size: (가로, 세로) px.
        calib_cfg: calibration.yaml 내용 (outlier, coverage, stereo, acceptance_stereo).
        intrinsics: {'left': (K, D), 'right': (K, D)} 이미 아는 내부 파라미터 (모노 결과). 없는 쪽은 계산한다.
        mono_extra: {'left': [코너...], 'right': [코너...]} 내부 파라미터 계산에 더 쓸 카메라별 단독 사진 코너.

    반환:
        StereoReport.

    예외:
        ValueError: 쌍이 너무 적을 때.

    사용 예:
        rep = run_stereo_calibration(board, cl, cr, names, (2048, 1536), load_calibration_config())
    """
    scfg, acc = stereo_config(calib_cfg)
    o, c = calib_cfg["outlier"], calib_cfg["coverage"]
    grid = (c["grid_cols"], c["grid_rows"])
    n = len(names)
    if n < 6:
        raise ValueError(f"쌍이 너무 적습니다 ({n}쌍). 최소 6쌍, 권장 {scfg['target_pairs']}쌍 이상.")
    train, hold = split_holdout(n, float(scfg["holdout_fraction"]), int(scfg["min_holdout"]))
    obj = board.object_points()
    tl, tr, tn = [img_l[i] for i in train], [img_r[i] for i in train], [names[i] for i in train]
    hl, hr, hn = [img_l[i] for i in hold], [img_r[i] for i in hold], [names[i] for i in hold]

    # ---- 1. 내부 파라미터
    intrinsics = dict(intrinsics or {})
    src, mono = {}, {}
    for role, pts in (("left", tl), ("right", tr)):
        if role in intrinsics:
            src[role] = "given"
            continue
        extra = list((mono_extra or {}).get(role) or [])
        all_pts = pts + extra
        nm = [f"{role}_{x}" for x in tn] + [f"{role}_extra{i:03d}" for i in range(len(extra))]
        rep = calibrate_with_outlier_removal(
            [obj] * len(all_pts), all_pts, image_size, nm, factor=o["factor"],
            min_error_px=o["min_error_px"], max_drop_fraction=o["max_drop_fraction"],
            max_iterations=o["max_iterations"], converge_px=o["converge_px"],
            min_images=min(int(calib_cfg["capture"]["min_images"]), len(all_pts)), grid=grid)
        intrinsics[role] = (rep.result.camera_matrix, rep.result.dist_coeffs)
        src[role] = "computed"
        mono[role] = rep
    (K1, D1), (K2, D2) = intrinsics["left"], intrinsics["right"]

    # ---- 2. 외부 파라미터 + 쌍별 이상치 제거
    min_pairs = min(int(scfg["min_pairs"]), len(train))
    orep = stereo_calibrate_with_outlier_removal(
        [obj] * len(train), tl, tr, K1, D1, K2, D2, image_size, tn, factor=o["factor"],
        min_error_px=o["min_error_px"], max_drop_fraction=o["max_drop_fraction"],
        max_iterations=o["max_iterations"], converge_px=o["converge_px"], min_pairs=min_pairs, grid=grid)
    res = orep.result
    rect = rectify(res, float(scfg["rectify_alpha"]), bool(scfg["rectify_zero_disparity"]))
    val_l, val_r, val_n = (hl, hr, hn) if hold else (tl, tr, tn)
    validation = validate(val_l, val_r, val_n, res, rect, board, acc)
    if not hold:
        validation["note"] = "검증용 쌍이 없어 학습 쌍으로 계산했습니다 (지표가 실제보다 좋게 나올 수 있음)."

    # ---- 3. (선택) 결합 미세 조정
    refine = {"mode": scfg["refine"], "adopted": False}
    if scfg["refine"] == "joint":
        keep = set(res.pair_names)
        jl = [p for p, nm_ in zip(tl, tn) if nm_ in keep]
        jr = [p for p, nm_ in zip(tr, tn) if nm_ in keep]
        jn = [nm_ for nm_ in tn if nm_ in keep]
        joint = stereo_calibrate([obj] * len(jn), jl, jr, res.K1, res.D1, res.K2, res.D2, image_size,
                                 jn, fix_intrinsic=False)
        jrect = rectify(joint, float(scfg["rectify_alpha"]), bool(scfg["rectify_zero_disparity"]))
        jval = validate(val_l, val_r, val_n, joint, jrect, board, acc)
        fx_change = max(abs(joint.K1[0, 0] / res.K1[0, 0] - 1), abs(joint.K2[0, 0] / res.K2[0, 0] - 1))
        better = (jval.get("epipolar_mean_px", 1e9) <= validation.get("epipolar_mean_px", 1e9)
                  and jval.get("length_err_pct", 1e9) <= validation.get("length_err_pct", 1e9))
        refine.update({"joint_rms": round(joint.rms, 4), "fixed_rms": round(res.rms, 4),
                       "fx_change_pct": round(fx_change * 100, 4),
                       "joint_validation": {k: jval.get(k) for k in
                                            ("epipolar_mean_px", "row_err_p95_px", "length_err_pct",
                                             "plane_rms_mm")}})
        if better and fx_change < 0.005:
            res, rect, validation = joint, jrect, jval
            refine["adopted"] = True

    warnings = []
    if res.T.ravel()[0] > 0:
        warnings.append("T 의 x 성분이 양수입니다. 왼쪽/오른쪽 카메라가 바뀌었을 수 있습니다.")
    if orep.recapture:
        warnings.append(f"오차가 크지만 빼면 화면 칸이 비는 쌍이 {len(orep.recapture)}개 있습니다. 재촬영을 권장합니다.")
    return StereoReport(result=res, rect=rect, outlier=orep, validation=validation,
                        holdout=hn, intrinsics_source=src, mono=mono, refine=refine, warnings=warnings)


def align_right_corners(corners_r: np.ndarray, corners_l: np.ndarray, board: BoardSpec,
                        K_l: np.ndarray, K_r: np.ndarray, R: np.ndarray, T: np.ndarray,
                        D_l: np.ndarray | None = None) -> tuple[np.ndarray, bool, float]:
    """오른쪽 코너 번호 순서를 왼쪽과 맞춘다 (체커보드는 180° 돌려도 비슷해 보여 순서가 뒤집힐 수 있음).

    왼쪽 코너로 보드 자세를 구하고, (근사) R, T 로 오른쪽 화면에 투영한 위치와
    오른쪽 코너를 그대로 / 뒤집어서 비교해 더 가까운 쪽을 고른다.

    인자:
        corners_r: 오른쪽 코너 (N,1,2).
        corners_l: 왼쪽 코너 (N,1,2).
        board: 체커보드 사양.
        K_l: 왼쪽 카메라 행렬 (근사값 가능). K_r: 오른쪽 카메라 행렬.
        R: 왼쪽 → 오른쪽 회전 (설계값 가능). T: 왼쪽 → 오른쪽 이동 (mm).
        D_l: 왼쪽 왜곡 계수 (없으면 None).

    반환:
        (맞춘 오른쪽 코너 (N,1,2), 뒤집었는지, 투영 위치와의 평균 거리 px).
    """
    obj = board.object_points()
    ok, rvec, tvec = cv2.solvePnP(obj, corners_l.reshape(-1, 1, 2).astype(np.float64), K_l,
                                  None if D_l is None else D_l)
    if not ok:
        return corners_r.reshape(-1, 1, 2).astype(np.float32), False, float("inf")
    Rb = cv2.Rodrigues(rvec)[0]
    R = np.asarray(R, np.float64)
    r2 = cv2.Rodrigues(R @ Rb)[0]
    t2 = R @ tvec.reshape(3) + np.asarray(T, np.float64).reshape(3)
    pred, _ = cv2.projectPoints(obj, r2, t2, K_r, np.zeros(5))
    pred = pred.reshape(-1, 2)
    cr = corners_r.reshape(-1, 2)
    d_same = float(np.mean(np.linalg.norm(cr - pred, axis=1)))
    d_flip = float(np.mean(np.linalg.norm(cr[::-1] - pred, axis=1)))
    if d_flip < d_same:
        return cr[::-1].reshape(-1, 1, 2).astype(np.float32), True, d_flip
    return cr.reshape(-1, 1, 2).astype(np.float32), False, d_same
