"""캘리브레이션 결과 저장/불러오기.

- 결과는 data/results/<카메라 시리얼>/<날짜_시간>/ 에 버전별로 저장하고 덮어쓰지 않는다.
- manifest.json 에 각 파일의 SHA-256 을 저장해서, 손으로 수정되면 불러올 때 감지한다.
- 저장 후 파일을 읽기 전용으로 바꾼다.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .solver import CalibrationResult

RESULT_FILE = "calibration.yaml"   # OpenCV FileStorage 형식 (다른 프로그램에서 읽기 쉬움)
REPORT_FILE = "report.json"        # 사람이 보는 리포트 + 메타데이터
MANIFEST_FILE = "manifest.json"


class ResultIntegrityError(Exception):
    """결과 파일이 저장 이후 변경됨."""


def _sha256(path: Path) -> str:
    """파일의 SHA-256 해시 (결과 파일 변경 감지용).

    인자:
        path: 결과 버전 폴더 또는 파일 경로.

    반환:
        16진수 해시 문자열.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _jsonable(o: Any):
    """json.dumps 가 못 다루는 값(numpy 배열/숫자, Path, set)을 JSON 으로 바꾼다.

    인자:
        o: 변환할 값.

    반환:
        JSON 으로 쓸 수 있는 값.

    예외:
        TypeError: 모르는 형식.
    """
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def new_version_dir(results_root: str | Path, key: str) -> tuple[Path, str]:
    """결과 최상위 폴더 아래 key 폴더에 새 버전 폴더(날짜_시간)를 만든다. 같은 이름이 있으면 _2, _3 ... 을 붙인다.

    인자:
        results_root: 결과 최상위 폴더 (보통 data/results).
        key: 결과 묶음 이름 (모노는 카메라 시리얼, 스테레오는 리그 이름).

    반환:
        (새 버전 폴더 경로, 시각 문자열 'YYYYmmdd_HHMMSS').
    """
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = Path(results_root) / str(key)
    out = base / ts
    n = 1
    while out.exists():
        n += 1
        out = base / f"{ts}_{n}"
    out.mkdir(parents=True)
    return out, ts


def write_json(path: Path, data: dict[str, Any]) -> None:
    """dict 를 보기 좋은 UTF-8 JSON 파일로 쓴다 (numpy 값도 변환).

    인자:
        path: 쓸 파일 경로.
        data: 쓸 내용.
    """
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=_jsonable), encoding="utf-8")


def seal_version(out: Path) -> None:
    """버전 폴더를 '확정'한다: 모든 파일의 SHA-256 을 manifest.json 에 쓰고, 파일을 읽기 전용으로 바꾼다.
    이후 파일이 바뀌면 verify_result 가 감지한다. (모노·스테레오 결과 공용)

    인자:
        out: 버전 폴더 경로 (파일을 모두 쓴 뒤에 부른다).
    """
    hashes = {p.name: _sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
    (out / MANIFEST_FILE).write_text(json.dumps({"sha256": hashes}, indent=2), encoding="utf-8")
    for p in out.iterdir():
        if p.is_file():
            os.chmod(p, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def save_version(results_root: str | Path, key: str, write_fn: Callable[[Path, str], None]) -> Path:
    """새 버전 폴더를 만들고, write_fn 으로 내용을 쓴 다음, 해시 기록 + 읽기 전용으로 확정한다.
    결과를 덮어쓰지 않고 손으로 고칠 수 없게 하는 규칙을 모노·스테레오가 함께 쓰기 위한 함수.

    인자:
        results_root: 결과 최상위 폴더.
        key: 결과 묶음 이름 (모노는 카메라 시리얼, 스테레오는 리그 이름).
        write_fn: write_fn(버전 폴더, 시각 문자열) 형태로 불러 결과 파일들을 쓰는 함수.

    반환:
        새로 만든 버전 폴더 경로.

    사용 예:
        out = save_version('data/results', 'SN1', lambda d, ts: (d / 'a.txt').write_text('x'))
    """
    out, ts = new_version_dir(results_root, key)
    write_fn(out, ts)
    seal_version(out)
    return out


def save_result(result: CalibrationResult, results_root: str | Path, camera_serial: str,
                meta: dict[str, Any] | None = None, extra_report: dict[str, Any] | None = None,
                files: dict[str, bytes] | None = None) -> Path:
    """모노 결과를 새 버전 폴더에 저장하고 그 경로를 반환한다 (저장 규칙은 save_version).

    인자:
        result: 저장할 캘리브레이션 결과.
        results_root: 결과 최상위 폴더 (보통 data/results).
        camera_serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
        meta: 결과에 함께 기록할 정보 (프로파일, 보드, 카메라 설정 등).
        extra_report: report.json 에 덧붙일 내용 (이상치 리포트 등).
        files: 함께 저장할 추가 파일 {이름: 바이트}.

    반환:
        새로 만든 버전 폴더 경로.

    사용 예:
        out = save_result(res, 'data/results', 'TEMP-0001', meta={'passed': True})
    """
    def write(out: Path, ts: str) -> None:
        """calibration.yaml, report.json, 추가 파일을 쓴다.

        인자:
            out: 버전 폴더.
            ts: 시각 문자열.
        """
        fs = cv2.FileStorage(str(out / RESULT_FILE), cv2.FILE_STORAGE_WRITE)
        fs.write("calibration_time", ts)
        fs.write("camera_serial", str(camera_serial))
        fs.write("image_width", int(result.image_size[0]))
        fs.write("image_height", int(result.image_size[1]))
        fs.write("camera_matrix", result.camera_matrix)
        fs.write("distortion_coefficients", result.dist_coeffs)
        fs.write("rms_reprojection_error", float(result.rms))
        fs.write("n_images", len(result.image_names))
        fs.release()
        write_json(out / REPORT_FILE, {
            "version": out.name,
            "camera_serial": str(camera_serial),
            "summary": result.summary(),
            "images": result.image_names,
            "meta": meta or {},
            **(extra_report or {}),
        })
        for name, data in (files or {}).items():
            (out / name).write_bytes(data)

    return save_version(results_root, camera_serial, write)


def verify_result(path: str | Path) -> None:
    """manifest.json 의 해시와 실제 파일을 비교해서, 저장 이후 바뀐 파일이 있으면 ResultIntegrityError.

    인자:
        path: 결과 버전 폴더 또는 파일 경로.

    예외:
        ResultIntegrityError: manifest 가 없거나 파일이 없어졌거나 내용이 바뀌었을 때.
    """
    path = Path(path)
    mf = path / MANIFEST_FILE
    if not mf.is_file():
        raise ResultIntegrityError(f"manifest.json 이 없습니다: {path}")
    hashes = json.loads(mf.read_text(encoding="utf-8"))["sha256"]
    for name, h in hashes.items():
        p = path / name
        if not p.is_file():
            raise ResultIntegrityError(f"파일이 없습니다: {p}")
        if _sha256(p) != h:
            raise ResultIntegrityError(f"저장 이후 변경된 파일: {p}")


def load_result(path: str | Path, verify: bool = True) -> dict[str, Any]:
    """결과 폴더를 읽는다. verify=True 면 변경 여부를 검사한다.

    인자:
        path: 결과 버전 폴더 또는 파일 경로.
        verify: True 면 먼저 무결성 검사.

    반환:
        {camera_matrix, dist_coeffs, rms, image_size, camera_serial, report, path}.

    예외:
        ResultIntegrityError: verify=True 이고 파일이 바뀌었을 때.

    사용 예:
        r = load_result('data/results/TEMP-0001/20261209_114644')
        K, d = r['camera_matrix'], r['dist_coeffs']
    """
    path = Path(path)
    if verify:
        verify_result(path)
    fs = cv2.FileStorage(str(path / RESULT_FILE), cv2.FILE_STORAGE_READ)
    out = {
        "camera_matrix": fs.getNode("camera_matrix").mat(),
        "dist_coeffs": fs.getNode("distortion_coefficients").mat(),
        "rms": fs.getNode("rms_reprojection_error").real(),
        "image_size": (int(fs.getNode("image_width").real()), int(fs.getNode("image_height").real())),
        "camera_serial": fs.getNode("camera_serial").string(),
    }
    fs.release()
    out["report"] = json.loads((path / REPORT_FILE).read_text(encoding="utf-8"))
    out["path"] = str(path)
    return out


def list_results(results_root: str | Path, camera_serial: str | None = None) -> list[Path]:
    """결과 버전 폴더 목록 (manifest.json 이 있는 폴더만). camera_serial 을 주면 그 카메라 것만.

    인자:
        results_root: 결과 최상위 폴더 (보통 data/results).
        camera_serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').

    반환:
        버전 폴더 경로 목록 (카메라별, 이름순).
    """
    root = Path(results_root)
    if not root.is_dir():
        return []
    dirs = [root / camera_serial] if camera_serial else [d for d in root.iterdir() if d.is_dir()]
    out = []
    for d in dirs:
        if d.is_dir():
            out += sorted(p for p in d.iterdir() if (p / MANIFEST_FILE).is_file())
    return out


# ---------------------------------------------------------------- 사용할 결과 버전 지정
ACTIVE_FILE = "active.json"   # data/results/<시리얼>/active.json : 어떤 버전을 쓸지 (값이 아니라 선택만 기록)


def set_active_result(results_root: str | Path, camera_serial: str, version: str) -> dict[str, Any]:
    """사용할 결과 버전을 지정한다. 결과 파일 자체는 건드리지 않고, 무결성 검사를 통과한 버전만 허용.

    인자:
        results_root: 결과 최상위 폴더 (보통 data/results).
        camera_serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
        version: 결과 버전 폴더 이름 (예: '20261209_114644').

    반환:
        {version, set_at}.

    예외:
        FileNotFoundError: 버전이 없을 때. ResultIntegrityError: 결과가 바뀌었을 때.
    """
    base = Path(results_root) / str(camera_serial)
    path = base / version
    if not (path / MANIFEST_FILE).is_file():
        raise FileNotFoundError(f"결과 버전이 없습니다: {camera_serial}/{version}")
    verify_result(path)
    data = {"version": version, "set_at": _dt.datetime.now().isoformat(timespec="seconds")}
    (base / ACTIVE_FILE).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def get_active_result(results_root: str | Path, camera_serial: str) -> str | None:
    """카메라별로 '사용할 버전'으로 지정된 결과 버전 이름 (없으면 None).

    인자:
        results_root: 결과 최상위 폴더 (보통 data/results).
        camera_serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').

    반환:
        버전 이름 또는 None.
    """
    p = Path(results_root) / str(camera_serial) / ACTIVE_FILE
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("version")
    except (ValueError, OSError):
        return None
