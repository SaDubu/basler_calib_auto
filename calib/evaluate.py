"""결과 검증: 커버리지 계산, 재투영 오차가 큰 사진 자동 제거 후 재계산."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .solver import CalibrationResult, calibrate


def coverage_cells(corners: np.ndarray, image_size: tuple[int, int], grid: tuple[int, int]) -> set:
    """한 장의 코너들이 덮는 격자 칸 집합.

    인자:
        corners: 한 장의 코너 좌표 (N,1,2) px.
        image_size: 이미지 크기 (가로, 세로) px.
        grid: 격자 칸 수 (가로, 세로).

    반환:
        (열, 행) 튜플 집합.
    """
    w, h = image_size
    gc, gr = grid
    pts = corners.reshape(-1, 2)
    cx = np.clip((pts[:, 0] / w * gc).astype(int), 0, gc - 1)
    cy = np.clip((pts[:, 1] / h * gr).astype(int), 0, gr - 1)
    return set(zip(cx.tolist(), cy.tolist()))


def coverage(img_pts: list[np.ndarray], image_size: tuple[int, int],
             grid: tuple[int, int] = (8, 6)) -> float:
    """전체 사진의 코너가 덮는 격자 비율 (0~1).

    인자:
        img_pts: 사진별 검출 코너 좌표 목록. 각 원소 (N,1,2) float32, 단위 px.
        image_size: 이미지 크기 (가로, 세로) px.
        grid: 격자 칸 수 (가로, 세로).

    반환:
        0~1.
    """
    cells = set()
    for c in img_pts:
        cells |= coverage_cells(c, image_size, grid)
    return len(cells) / (grid[0] * grid[1])


@dataclass
class OutlierReport:
    """이상치 제거 캘리브레이션의 결과: 최종 결과, 제거된 사진, 재촬영 요청, 반복 기록, 커버리지."""
    result: CalibrationResult                      # 최종 결과
    removed: list[dict] = field(default_factory=list)       # [{name, error_px, iteration}]
    recapture: list[dict] = field(default_factory=list)     # 빼면 커버리지가 비어서 재촬영 요청
    history: list[dict] = field(default_factory=list)       # 반복별 {iteration, rms, n, threshold_px}
    coverage: float = 0.0  # 최종 사진들의 화면 커버리지 (0~1)
    stop_reason: str = ""  # 반복을 멈춘 이유 (converged, no_outliers, min_images ...)

    def to_dict(self) -> dict:
        """리포트(report.json)에 넣을 수 있게 dict 로 바꾼다 (사진별 오차 포함).

        반환:
            {removed, recapture, history, coverage, stop_reason, per_view_errors}.
        """
        return {
            "removed": self.removed, "recapture": self.recapture, "history": self.history,
            "coverage": round(self.coverage, 4), "stop_reason": self.stop_reason,
            "per_view_errors": {n: round(float(e), 4) for n, e in
                                zip(self.result.image_names, self.result.per_view_errors)},
        }


@dataclass
class OutlierSelection:
    """한 번의 이상치 고르기 결과 (select_outliers)."""
    threshold: float | None = None  # 이번 기준 (px). 판단하지 못했으면 None
    drop: list[int] = field(default_factory=list)  # 뺄 항목의 위치 (입력 목록 기준)
    protected: list[tuple[int, set]] = field(default_factory=list)  # 이상치지만 빼면 칸이 비어 남긴 항목 (위치, 비는 칸)
    stop: str | None = None  # 더 뺄 것이 없을 때 이유 (no_outliers / min_images / only_protected_outliers)


def select_outliers(errors: np.ndarray, cells: list[set] | None = None, factor: float = 2.0,
                    min_error_px: float = 0.5, max_drop_fraction: float = 0.1,
                    min_keep: int = 15) -> OutlierSelection:
    """이상치 고르기 규칙 (모노 사진별 / 스테레오 쌍별 공용). 계산은 하지 않고 '무엇을 뺄지'만 정한다.

    규칙:
    - 이상치 후보: 오차 > max(중앙값 x factor, min_error_px), 오차가 큰 것부터
    - 한 번에 최대 max_drop_fraction 비율(최소 1개)만, min_keep 아래로는 빼지 않음
    - cells 를 주면, 빼면 화면 격자 칸이 비게 되는 항목은 빼지 않고 protected 에 올림

    인자:
        errors: 항목별 오차 (px), 길이 N.
        cells: 항목별로 덮는 격자 칸 집합 (길이 N). None 이면 커버리지 보호를 하지 않는다.
            스테레오는 왼쪽/오른쪽 칸을 구분해서 넣는다 (예: ('L', 열, 행)).
        factor: 이상치 기준 배수 (중앙값 x factor).
        min_error_px: 이 값 이하 오차는 이상치로 보지 않는다 (px).
        max_drop_fraction: 한 번에 뺄 수 있는 최대 비율 (0~1).
        min_keep: 이 개수 아래로는 빼지 않는다.

    반환:
        OutlierSelection.

    사용 예:
        sel = select_outliers(np.array([0.2, 0.21, 0.9]), min_keep=2, min_error_px=0.3)
        print(sel.drop)   # [2]
    """
    errs = np.asarray(errors, dtype=float)
    n = len(errs)
    thr = max(float(np.median(errs)) * factor, min_error_px)
    out = OutlierSelection(threshold=thr)
    cand = [int(k) for k in np.argsort(-errs) if errs[k] > thr]
    if not cand:
        out.stop = "no_outliers"
        return out
    budget = min(max(1, int(n * max_drop_fraction)), n - min_keep)
    if budget <= 0:
        out.stop = "min_images"
        return out
    for k in cand:
        if len(out.drop) >= budget:
            break
        if cells is not None:
            others = set()
            for j in range(n):
                if j != k and j not in out.drop:
                    others |= cells[j]
            lost = cells[k] - others
            if lost:
                out.protected.append((k, lost))
                continue
        out.drop.append(k)
    if not out.drop:
        out.stop = "only_protected_outliers"
    return out


def calibrate_with_outlier_removal(
    obj_pts: list[np.ndarray],
    img_pts: list[np.ndarray],
    image_size: tuple[int, int],
    image_names: list[str],
    factor: float = 2.0,
    min_error_px: float = 0.5,
    max_drop_fraction: float = 0.1,
    max_iterations: int = 5,
    converge_px: float = 0.01,
    min_images: int = 15,
    grid: tuple[int, int] = (8, 6),
    protect_coverage: bool = True,
    flags: int = 0,
) -> OutlierReport:
    """캘리브레이션 -> 이상치 제거 -> 재계산 을 반복한다.

    이상치: 사진별 오차 > max(중앙값 x factor, min_error_px)
    - 한 번에 가장 나쁜 사진부터 최대 max_drop_fraction 비율만 제거
    - min_images 아래로는 제거하지 않음
    - 제거하면 화면 격자 칸이 비게 되는 사진은 제거하지 않고 recapture 목록에 올림

    인자:
        obj_pts: 사진별 보드 3D 코너 좌표 목록. 각 원소 (N,3) float32, 단위 mm, z=0.
        img_pts: 사진별 검출 코너 좌표 목록. 각 원소 (N,1,2) float32, 단위 px.
        image_size: 이미지 크기 (가로, 세로) px.
        image_names: 사진 파일 이름 목록 (img_pts 와 같은 순서).
        factor: 이상치 기준 배수 (중앙값 x factor).
        min_error_px: 이 값 이하 오차는 이상치로 보지 않는다 (px).
        max_drop_fraction: 한 번에 뺄 수 있는 최대 비율 (0~1).
        max_iterations: 최대 반복 횟수.
        converge_px: RMS 변화가 이보다 작으면 멈춘다 (px).
        min_images: 이 장수 아래로는 빼지 않는다.
        grid: 커버리지 계산용 격자 (가로, 세로).
        protect_coverage: True 면 빼면 화면 칸이 비는 사진은 빼지 않고 재촬영 요청.
        flags: cv2.calibrateCamera 플래그 (0 = 기본, 5개 왜곡 계수 모두 추정).

    반환:
        OutlierReport.

    예외:
        ValueError: 사진이 3장 미만일 때 (solver.calibrate).

    사용 예:
        rep = calibrate_with_outlier_removal(obj_pts, img_pts, (2592, 1944), names)
        print(rep.result.rms, [r['name'] for r in rep.removed])
    """
    idx = list(range(len(obj_pts)))
    removed, recapture, history = [], [], []
    recapture_names: set[str] = set()
    stop = "max_iterations"
    res = None
    for it in range(max_iterations + 1):
        res = calibrate([obj_pts[i] for i in idx], [img_pts[i] for i in idx], image_size,
                        [image_names[i] for i in idx], flags=flags)
        history.append({"iteration": it, "rms": round(res.rms, 5), "n": len(idx)})
        if it > 0 and abs(history[-2]["rms"] - res.rms) < converge_px:
            stop = "converged"
            break
        if it == max_iterations:
            break
        errs = res.per_view_errors
        cells = ([coverage_cells(img_pts[i], image_size, grid) for i in idx]
                 if protect_coverage else None)
        sel = select_outliers(errs, cells, factor=factor, min_error_px=min_error_px,
                              max_drop_fraction=max_drop_fraction, min_keep=min_images)
        if sel.threshold is not None:
            history[-1]["threshold_px"] = round(sel.threshold, 4)   # 이번 반복의 이상치 기준 (결과 화면 그래프용)
        for k, lost in sel.protected:
            name = image_names[idx[k]]
            if name not in recapture_names:
                recapture_names.add(name)
                recapture.append({"name": name, "error_px": round(float(errs[k]), 4),
                                  "uncovered_cells": sorted(lost)})
        for k in sel.drop:
            removed.append({"name": image_names[idx[k]], "error_px": round(float(errs[k]), 4),
                            "iteration": it, "threshold_px": round(sel.threshold, 4)})
        if sel.stop:
            stop = sel.stop
            break
        drop = [idx[k] for k in sel.drop]
        idx = [i for i in idx if i not in drop]
    cov = coverage([img_pts[i] for i in idx], image_size, grid)
    return OutlierReport(result=res, removed=removed, recapture=recapture, history=history,
                         coverage=cov, stop_reason=stop)
