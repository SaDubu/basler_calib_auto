"""calib: 캘리브레이션 알고리즘 (카메라 비의존, 이미지만 받는다)."""
from .patterns import Detection, detect_checkerboard, draw_detection, sharpness
from .solver import CalibrationResult, calibrate
from .evaluate import OutlierReport, calibrate_with_outlier_removal, coverage
from .io import (ResultIntegrityError, get_active_result, list_results, load_result, save_result,
                 set_active_result, verify_result)

__all__ = [
    "Detection", "detect_checkerboard", "draw_detection", "sharpness",
    "CalibrationResult", "calibrate",
    "OutlierReport", "calibrate_with_outlier_removal", "coverage",
    "save_result", "load_result", "list_results", "verify_result", "ResultIntegrityError",
    "set_active_result", "get_active_result",
]
