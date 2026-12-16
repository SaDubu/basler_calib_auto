"""스테레오 캘리브레이션 결과 저장/불러오기.

- 결과는 data/results_stereo/<리그 이름>/<날짜_시간>/ 에 버전별로 저장하고 덮어쓰지 않는다.
- 버전 폴더·해시(manifest.json)·읽기 전용 규칙은 모노와 같은 함수(io.save_version)를 쓴다.
- 목록/무결성 검사/사용할 버전 지정은 io.list_results / verify_result / set_active_result 를
  리그 이름을 키로 해서 그대로 쓴다.

파일:
  stereo.yaml  : OpenCV FileStorage (K1, D1, K2, D2, R, T, E, F, R1, R2, P1, P2, Q, 이미지 크기, 시리얼)
  report.json  : 검증 지표, 쌍별 오차, 이상치, 사용한 모노 결과, 리그 설정 사본
  left.yaml / right.yaml : ROS camera_info 형식 내보내기
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from .io import save_version, verify_result, write_json
from .stereo import Rectification, StereoReport, StereoResult

STEREO_FILE = "stereo.yaml"
REPORT_FILE = "report.json"


def _ros_camera_info(name: str, size: tuple[int, int], K: np.ndarray, D: np.ndarray,
                     R: np.ndarray, P: np.ndarray) -> dict:
    """ROS camera_info YAML 형식 dict (image_pipeline 의 camera_calibration 과 같은 구조).

    인자:
        name: 카메라 이름.
        size: (가로, 세로) px.
        K: 카메라 행렬. D: 왜곡 계수. R: 정렬 회전. P: 정렬 투영 행렬 3x4.

    반환:
        dict.
    """
    def m(a: np.ndarray) -> dict:
        """행렬을 ROS 형식 {rows, cols, data} 로 바꾼다.

        인자:
            a: 행렬.

        반환:
            dict.
        """
        a = np.asarray(a, float)
        a2 = a.reshape(a.shape[0], -1) if a.ndim == 2 else a.reshape(1, -1)
        return {"rows": int(a2.shape[0]), "cols": int(a2.shape[1]),
                "data": [float(v) for v in a2.ravel()]}

    return {"image_width": int(size[0]), "image_height": int(size[1]), "camera_name": name,
            "camera_matrix": m(K), "distortion_model": "plumb_bob",
            "distortion_coefficients": m(np.asarray(D).reshape(1, -1)),
            "rectification_matrix": m(R), "projection_matrix": m(P)}


def save_stereo_result(report: StereoReport, results_root: str | Path, rig_name: str,
                       serials: dict[str, str] | None = None, meta: dict[str, Any] | None = None,
                       files: dict[str, bytes] | None = None) -> Path:
    """스테레오 결과를 새 버전 폴더에 저장하고 그 경로를 반환한다 (덮어쓰지 않음, 저장 후 읽기 전용).

    인자:
        report: run_stereo_calibration 결과.
        results_root: 스테레오 결과 최상위 폴더 (보통 data/results_stereo).
        rig_name: 리그 이름 (결과 폴더 이름).
        serials: {'left': 시리얼, 'right': 시리얼}.
        meta: 함께 기록할 정보 (리그 설정, 프로파일, 보드, 사용한 모노 결과 버전·해시 등).
        files: 함께 저장할 추가 파일 {이름: 바이트} (예: 정렬 확인 이미지).

    반환:
        새로 만든 버전 폴더 경로.

    사용 예:
        out = save_stereo_result(rep, 'data/results_stereo', 'mavs_lite', {'left': 'A', 'right': 'B'})
    """
    r: StereoResult = report.result
    rect: Rectification = report.rect
    serials = serials or {}

    def write(out: Path, ts: str) -> None:
        """stereo.yaml, report.json, ROS 내보내기, 추가 파일을 쓴다.

        인자:
            out: 버전 폴더.
            ts: 시각 문자열.
        """
        fs = cv2.FileStorage(str(out / STEREO_FILE), cv2.FILE_STORAGE_WRITE)
        fs.write("calibration_time", ts)
        fs.write("rig_name", str(rig_name))
        fs.write("left_serial", str(serials.get("left", "")))
        fs.write("right_serial", str(serials.get("right", "")))
        fs.write("image_width", int(r.image_size[0]))
        fs.write("image_height", int(r.image_size[1]))
        for k in ("K1", "D1", "K2", "D2", "R", "T", "E", "F"):
            fs.write(k, np.asarray(getattr(r, k), np.float64))
        for k in ("R1", "R2", "P1", "P2", "Q"):
            fs.write(k, np.asarray(getattr(rect, k), np.float64))
        fs.write("rms_reprojection_error", float(r.rms))
        fs.write("baseline_mm", float(r.baseline_mm))
        fs.write("n_pairs", len(r.pair_names))
        fs.write("passed", int(report.passed))
        fs.release()
        write_json(out / REPORT_FILE, {
            "version": out.name, "rig_name": str(rig_name), "serials": serials,
            "pairs": r.pair_names, "meta": meta or {}, **report.to_dict()})
        size = r.image_size
        for role, K, D, R, P in (("left", r.K1, r.D1, rect.R1, rect.P1), ("right", r.K2, r.D2, rect.R2, rect.P2)):
            info = _ros_camera_info(f"{rig_name}_{role}", size, K, D, R, P)
            (out / f"{role}.yaml").write_text(yaml.safe_dump(info, sort_keys=False), encoding="utf-8")
        for name, data in (files or {}).items():
            (out / name).write_bytes(data)

    return save_version(results_root, rig_name, write)


def load_stereo_result(path: str | Path, verify: bool = True) -> dict[str, Any]:
    """스테레오 결과 폴더를 읽는다. verify=True 면 저장 이후 바뀌었는지 먼저 검사한다.

    인자:
        path: 결과 버전 폴더.
        verify: True 면 무결성 검사.

    반환:
        {K1, D1, K2, D2, R, T, E, F, R1, R2, P1, P2, Q, image_size, rig_name, serials, rms, baseline_mm, report, path}.

    예외:
        ResultIntegrityError: verify=True 이고 파일이 바뀌었을 때.

    사용 예:
        s = load_stereo_result('data/results_stereo/mavs_lite/20261214_120000')
        Q = s['Q']
    """
    path = Path(path)
    if verify:
        verify_result(path)
    fs = cv2.FileStorage(str(path / STEREO_FILE), cv2.FILE_STORAGE_READ)
    out: dict[str, Any] = {k: fs.getNode(k).mat() for k in
                           ("K1", "D1", "K2", "D2", "R", "T", "E", "F", "R1", "R2", "P1", "P2", "Q")}
    out["image_size"] = (int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real()))
    out["rig_name"] = fs.getNode("rig_name").string()
    out["serials"] = {"left": fs.getNode("left_serial").string(), "right": fs.getNode("right_serial").string()}
    out["rms"] = fs.getNode("rms_reprojection_error").real()
    out["baseline_mm"] = fs.getNode("baseline_mm").real()
    fs.release()
    out["report"] = json.loads((path / REPORT_FILE).read_text(encoding="utf-8"))
    out["path"] = str(path)
    return out
