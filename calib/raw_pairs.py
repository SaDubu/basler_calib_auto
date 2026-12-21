"""동기 원본 쌍 저장: 체커보드 없이 좌우 프레임을 손실 없이 저장하고 capture.yaml 을 남긴다.

MAVS 3D 복원(별도 프로그램)이 읽는 입력을 만든다. 이 모듈은 카메라를 직접 다루지 않는다
(카메라 접근은 core/, 여기서는 받은 FramePair 와 정보 dict 를 파일로 쓰기만 한다).

폴더 구조 (기본 최상위 폴더: data/mavs_data, app.yaml 의 pairs_dir 또는 --out 으로 변경):
    <루트>/sessions/<장면>/            left_on.png right_on.png left_off.png right_off.png ... capture.yaml
    <루트>/empty_table/<장면>/         left_00.png right_00.png ... capture.yaml        (빈 작업대 기준)
    <루트>/calibration/<리그>_<버전>/  stereo.yaml left.yaml right.yaml report.json manifest.json (사용한 보정의 사본)

규칙:
- 원본은 축소·크롭·왜곡 보정 없이 받은 그대로 PNG(무손실)로 저장하고, 저장 후 읽기 전용으로 바꾼다.
- 같은 이름의 파일을 덮어쓰지 않는다 (같은 장면·같은 패턴 상태를 다시 찍으면 _02, _03 ...).
- capture.yaml 은 장면 하나에 하나이며, 찍을 때마다 pairs 목록에 항목이 붙는다.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import stat
import tempfile
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from .io import MANIFEST_FILE, get_active_result, list_results, verify_result

PAIRS_DIRNAME = "mavs_data"        # data/ 아래 기본 폴더 이름
KIND_SCENE = "scene"               # 물체 장면 → sessions/<장면>/
KIND_EMPTY = "empty_table"         # 빈 작업대 기준 → empty_table/<장면>/
KIND_DIRS = {KIND_SCENE: "sessions", KIND_EMPTY: "empty_table"}
PATTERN_STATES = ("on", "off")     # 점 패턴(조명) 켬 / 끔
CAPTURE_FILE = "capture.yaml"
CLOCK_DOMAIN = "pc_monotonic_ns (수신 시각, 두 카메라 공통) / camera_ticks (카메라별 자체 시계, 서로 비교 불가)"
_NAME_RE = re.compile(r"^[\w][\w.\- ]{0,63}$")
_lock = threading.Lock()           # capture.yaml 갱신을 직렬화한다


def default_pairs_root(app_cfg: dict, data_root: str | Path, project_root: str | Path) -> Path:
    """원본 쌍 최상위 폴더: app.yaml 의 pairs_dir (프로젝트 기준 상대 경로 또는 절대 경로), 없으면 data/mavs_data.

    인자:
        app_cfg: load_app_config 결과.
        data_root: 데이터 폴더 (data).
        project_root: 프로젝트 폴더.

    반환:
        폴더 경로.
    """
    configured = app_cfg.get("pairs_dir")
    return Path(project_root) / configured if configured else Path(data_root) / PAIRS_DIRNAME


def validate_name(name: str, label: str = "장면 이름") -> str:
    """폴더 이름으로 쓸 수 있는 이름인지 확인한다 (경로 문자와 '..' 금지, 64자 이하).

    인자:
        name: 입력 이름.
        label: 오류 문구에 쓸 항목 이름.

    반환:
        앞뒤 공백을 뺀 이름.

    예외:
        ValueError: 비었거나 폴더 이름으로 쓸 수 없을 때.
    """
    n = (name or "").strip()
    if not n or not _NAME_RE.match(n) or ".." in n or n.endswith((".", " ")):
        raise ValueError(f"{label}이 올바르지 않습니다: 글자·숫자·밑줄·하이픈·점·공백만, 64자 이하로 입력하세요.")
    return n


def _sha256_bytes(data: bytes) -> str:
    """바이트열의 SHA-256 해시.

    인자:
        data: 바이트열.

    반환:
        16진수 문자열.
    """
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    """파일의 SHA-256 해시.

    인자:
        path: 파일 경로.

    반환:
        16진수 문자열.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def calibration_passed(path: str | Path) -> bool | None:
    """보정 결과 폴더의 합격 여부 (report.json 의 passed). 기록이 없으면 None.

    인자:
        path: 스테레오 결과 버전 폴더.

    반환:
        True(합격) / False(불합격) / None(알 수 없음).
    """
    rp = Path(path) / "report.json"
    try:
        value = json.loads(rp.read_text(encoding="utf-8")).get("passed")
    except (OSError, ValueError, AttributeError):
        return None
    return None if value is None else bool(value)


def calibration_reference(results_root: str | Path, rig_name: str, version: str | None = None) -> dict | None:
    """원본 쌍에 기록할 보정 결과 정보를 찾는다.

    version 이 없으면 '사용할 버전'(active), 그것도 없으면 합격한 버전 중 가장 새 것을 고른다.
    불합격 결과는 자동으로 고르지 않는다 (사용자가 버전을 직접 지정하거나 active 로 지정한 경우만 쓰고, 경고를 남긴다).

    인자:
        results_root: 스테레오 결과 최상위 폴더 (data/results_stereo).
        rig_name: 리그 이름.
        version: 버전 폴더 이름 (생략 가능).

    반환:
        {calibration_id, version, path, sha256, passed, warning} 또는 None (쓸 수 있는 결과가 없음).
        warning 은 불합격·판정 없음 결과를 쓸 때의 안내 문구 (문제 없으면 None).

    예외:
        ValueError: 지정한 버전이 없거나, 무결성 검사에 실패하거나, 저장된 결과가 모두 불합격일 때.
    """
    base = Path(results_root) / rig_name
    if version is None:
        version = get_active_result(results_root, rig_name)
    if version is None:
        found = list_results(results_root, rig_name)
        if not found:
            return None
        usable = [p for p in found if calibration_passed(p) is not False]
        if not usable:
            raise ValueError(f"리그 {rig_name} 에 저장된 스테레오 보정이 모두 불합격입니다. "
                             "다시 보정하거나, 그래도 쓰려면 --calibration-version 으로 버전을 직접 지정하세요.")
        version = usable[-1].name
    path = base / version
    if not (path / MANIFEST_FILE).is_file():
        raise ValueError(f"보정 결과를 찾을 수 없습니다: {rig_name}/{version}")
    try:
        verify_result(path)
    except Exception as e:  # ResultIntegrityError 등
        raise ValueError(f"보정 결과가 변경되었거나 손상되었습니다 ({rig_name}/{version}): {e}") from e
    stereo = path / "stereo.yaml"
    passed = calibration_passed(path)
    warning = None
    if passed is False:
        warning = f"불합격한 스테레오 보정({rig_name}/{version})을 사용합니다. 3D 복원 정확도를 보장할 수 없습니다."
    return {"calibration_id": f"{rig_name}_{version}", "version": version, "path": path,
            "sha256": _sha256_file(stereo) if stereo.is_file() else None, "passed": passed, "warning": warning}


def _copy_calibration(root: Path, cal: dict) -> str:
    """사용한 보정 결과를 <루트>/calibration/<id>/ 에 복사한다. 기존 사본은 일치할 때만 누락분을 채운다.

    인자:
        root: 원본 쌍 최상위 폴더.
        cal: calibration_reference 결과.

    반환:
        루트 기준 상대 경로 (슬래시 구분).
    """
    dest = root / "calibration" / cal["calibration_id"]
    src = Path(cal["path"])
    names = [n for n in ("stereo.yaml", "left.yaml", "right.yaml", "report.json", MANIFEST_FILE)
             if (src / n).is_file()]
    if dest.exists():
        # 구버전은 좌우 단안 보정이 빠져 있다. 같은 ID에 다른 결과가 섞이면 쓰기 전에 중단한다.
        for name in names:
            if (dest / name).exists() and _sha256_file(dest / name) != _sha256_file(src / name):
                raise ValueError(f"기존 보정 사본이 원본과 다릅니다: {dest / name}")
        for name in names:
            if not (dest / name).exists():
                _write_new(dest / name, (src / name).read_bytes())
        verify_result(dest)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
            tmp = Path(staging) / "result"
            tmp.mkdir()
            for name in names:
                _write_new(tmp / name, (src / name).read_bytes())
            verify_result(tmp)
            tmp.rename(dest)
    return f"calibration/{cal['calibration_id']}"


def _encode_png(img: np.ndarray) -> bytes:
    """이미지를 무손실 PNG 바이트로 만든다 (비트 깊이·채널 그대로, 속도를 위해 압축 단계 1).

    인자:
        img: 프레임 배열.

    반환:
        PNG 바이트.

    예외:
        ValueError: 인코딩 실패.
    """
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("PNG 로 저장할 수 없는 이미지입니다.")
    return buf.tobytes()


def _write_new(path: Path, data: bytes) -> None:
    """새 파일을 쓰고 읽기 전용으로 바꾼다 (임시 이름에 쓴 뒤 옮겨서 반쪽 파일이 남지 않게 한다).

    인자:
        path: 최종 경로 (이미 있으면 안 됨).
        data: 내용.

    예외:
        FileExistsError: 이미 같은 이름이 있을 때.
    """
    if path.exists():
        raise FileExistsError(str(path))
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.chmod(tmp, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
    os.replace(tmp, path)


def _next_names(folder: Path, kind: str, state: str, prior: list[dict]) -> tuple[str, str]:
    """덮어쓰지 않는 새 파일 이름 (왼쪽, 오른쪽)을 정한다.

    인자:
        folder: 장면 폴더.
        kind: scene / empty_table.
        state: 패턴 상태 on / off.
        prior: capture.yaml 에 이미 있는 pairs 항목들.

    반환:
        (왼쪽 파일 이름, 오른쪽 파일 이름).
    """
    if kind == KIND_EMPTY:
        i = len(prior)
        while (folder / f"left_{i:02d}.png").exists() or (folder / f"right_{i:02d}.png").exists():
            i += 1
        return f"left_{i:02d}.png", f"right_{i:02d}.png"
    n = 1
    while True:
        tail = "" if n == 1 else f"_{n:02d}"
        left, right = f"left_{state}{tail}.png", f"right_{state}{tail}.png"
        if not (folder / left).exists() and not (folder / right).exists():
            return left, right
        n += 1


def _roi(info: dict, role: str) -> dict:
    """카메라 정보에서 센서 ROI(오프셋·크기)를 꺼낸다.

    인자:
        info: StereoRig.info() 결과.
        role: left / right.

    반환:
        {offset_x, offset_y, width, height}.
    """
    c = info.get(role) or {}
    return {"offset_x": c.get("offset_x"), "offset_y": c.get("offset_y"),
            "width": c.get("width"), "height": c.get("height")}


def save_raw_pair(root: str | Path, scene_id: str, pair, info: dict, *, rig_name: str,
                  results_root: str | Path | None = None, kind: str = KIND_SCENE,
                  pattern_state: str = "on", working_distance_mm: float | None = None,
                  target_ids: list[str] | None = None, notes: str = "", projector_id: str | None = None,
                  calibration_version: str | None = None, copy_calibration: bool = True,
                  max_pair_dt_ms: float | None = None, empty_table_id: str | None = None) -> dict:
    """동기 쌍 하나를 원본 그대로 저장하고 capture.yaml 에 기록한다.

    인자:
        root: 원본 쌍 최상위 폴더.
        scene_id: 장면 이름 (폴더 이름). 같은 장면에 패턴 on/off 를 따로 찍으면 같은 폴더에 쌓인다.
        pair: FramePair (좌우 프레임과 시각·번호).
        info: StereoRig.info() 결과 (시리얼, 크기, 픽셀 형식, 노출·게인, ROI, 동기 방식).
        rig_name: 리그 이름.
        results_root: 스테레오 결과 최상위 폴더. 주면 보정 정보(calibration_id, sha256)를 기록한다.
        kind: scene 또는 empty_table.
        pattern_state: on / off.
        working_distance_mm: 대략적인 촬영 거리 (mm).
        target_ids: 대상 ID 목록.
        notes: 메모.
        projector_id: 점 패턴 광원 모듈 이름.
        calibration_version: 쓸 보정 버전 (생략하면 사용할 버전 또는 가장 새 버전).
        copy_calibration: True 면 보정 결과 사본을 <루트>/calibration/ 에 둔다.
        max_pair_dt_ms: 짝짓기 허용 시각 차 (기록용).
        empty_table_id: 이 장면이 참조한 빈 작업대 세트 이름 (기록용).

    반환:
        {scene_id, kind, pair_index, pair (capture.yaml 항목), folder, files, warnings}.

    예외:
        ValueError: 이름·패턴 상태·거리가 올바르지 않거나, 같은 장면과 영상 크기가 다르거나, 보정 결과가 손상됐을 때.
    """
    if kind not in KIND_DIRS:
        raise ValueError(f"종류는 {' / '.join(KIND_DIRS)} 중 하나여야 합니다.")
    state = str(pattern_state).lower()
    if state not in PATTERN_STATES:
        raise ValueError("패턴 상태는 on 또는 off 여야 합니다.")
    scene = validate_name(scene_id)
    if working_distance_mm is not None and not 50 <= float(working_distance_mm) <= 10000:
        raise ValueError("작업 거리는 50~10000 mm 여야 합니다.")
    if pair.left.shape != pair.right.shape:
        raise ValueError("좌우 영상 크기가 다릅니다.")
    h, w = pair.left.shape[:2]
    warnings: list[str] = []
    cal = calibration_reference(results_root, rig_name, calibration_version) if results_root else None
    if cal is None:
        warnings.append("저장된 스테레오 보정 결과가 없어 calibration_id 를 비워 둡니다.")
    elif cal["warning"]:
        warnings.append(cal["warning"])

    root = Path(root)
    folder = root / KIND_DIRS[kind] / scene
    left_png, right_png = _encode_png(pair.left), _encode_png(pair.right)  # 잠금 밖에서 미리 인코딩
    serials = {r: (info.get(r) or {}).get("serial") for r in ("left", "right")}
    now = _dt.datetime.now().astimezone()
    with _lock:
        folder.mkdir(parents=True, exist_ok=True)
        cap_path = folder / CAPTURE_FILE
        doc = yaml.safe_load(cap_path.read_text(encoding="utf-8")) if cap_path.is_file() else None
        if doc and (doc.get("image_size_px") != [w, h]):
            raise ValueError(f"이 장면의 영상 크기는 {doc.get('image_size_px')} 인데 지금 영상은 {[w, h]} 입니다. 장면 이름을 바꾸세요.")
        cal_dir = _copy_calibration(root, cal) if (cal and copy_calibration) else None
        prior = (doc or {}).get("pairs") or []
        left_name, right_name = _next_names(folder, kind, state, prior)
        _write_new(folder / left_name, left_png)
        _write_new(folder / right_name, right_png)
        entry: dict[str, Any] = {
            "pair_id": int(pair.pair_id),
            "pattern_state": state,
            "captured_at": now.isoformat(timespec="milliseconds"),
            "files": {"left": left_name, "right": right_name},
            "sha256": {"left": _sha256_bytes(left_png), "right": _sha256_bytes(right_png)},
            "calibration_id": cal["calibration_id"] if cal else None,
            "calibration_sha256": cal["sha256"] if cal else None,
            "calibration_passed": cal["passed"] if cal else None,
            "left_serial": serials["left"], "right_serial": serials["right"],
            "sync_mode": info.get("sync_mode"),
            "trigger_id": pair.trigger_id,
            "frame_ids": {"left": pair.left_frame_id, "right": pair.right_frame_id},
            "timestamps": {"clock_domain": CLOCK_DOMAIN, "unit": "ns",
                           "left_recv_ns": int(pair.t_left_ns), "right_recv_ns": int(pair.t_right_ns),
                           "dt_ms": round(float(pair.dt_ms), 3), "max_pair_dt_ms": max_pair_dt_ms,
                           "left_camera_ticks": pair.left_cam_ts, "right_camera_ticks": pair.right_cam_ts},
            "exposure_us": {r: (info.get(r) or {}).get("exposure_us") for r in ("left", "right")},
            "gain_db": {r: (info.get(r) or {}).get("gain_db") for r in ("left", "right")},
            "gain_raw": {r: (info.get(r) or {}).get("gain_raw") for r in ("left", "right")},
            "working_distance_mm": float(working_distance_mm) if working_distance_mm is not None else None,
            "target_ids": list(target_ids or []),
            "empty_table_id": empty_table_id,
            "notes": notes.strip(),
        }
        if doc is None:
            doc = {
                "scene_id": scene, "kind": kind, "rig": rig_name,
                "created_at": entry["captured_at"],
                "calibration_id": entry["calibration_id"], "calibration_sha256": entry["calibration_sha256"],
                "calibration_dir": cal_dir,
                "left_serial": serials["left"], "right_serial": serials["right"],
                "image_size_px": [int(w), int(h)],
                "sensor_roi": {r: _roi(info, r) for r in ("left", "right")},
                "pixel_format": {
                    "camera": {r: (info.get(r) or {}).get("pixel_format") for r in ("left", "right")},
                    "file": f"{'BGR8' if pair.left.ndim == 3 else 'Mono8'} {pair.left.dtype} "
                            f"({'3채널 컬러, OpenCV BGR 순서' if pair.left.ndim == 3 else '1채널'}), PNG 무손실, 축소·크롭·왜곡 보정 없음",
                },
                "projector_id": projector_id,
                "pairs": [],
            }
        elif projector_id and not doc.get("projector_id"):
            doc["projector_id"] = projector_id
        doc["pairs"].append(entry)
        doc["updated_at"] = entry["captured_at"]
        tmp = cap_path.with_name(cap_path.name + ".tmp")
        tmp.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
        os.replace(tmp, cap_path)
    return {"scene_id": scene, "kind": kind, "pair_index": len(doc["pairs"]), "pair": entry,
            "folder": str(folder), "files": [str(folder / left_name), str(folder / right_name)],
            "warnings": warnings}


def list_raw_pairs(root: str | Path, limit: int = 100) -> list[dict]:
    """저장된 원본 쌍 목록 (최근 것부터). 읽을 수 없는 capture.yaml 은 건너뛴다.

    인자:
        root: 원본 쌍 최상위 폴더.
        limit: 최대 개수.

    반환:
        [{scene_id, kind, pair_id, pattern_state, captured_at, files, working_distance_mm, notes, ...}, ...].
    """
    root = Path(root)
    out: list[dict] = []
    for kind, sub in KIND_DIRS.items():
        base = root / sub
        if not base.is_dir():
            continue
        for cap in base.glob(f"*/{CAPTURE_FILE}"):
            try:
                doc = yaml.safe_load(cap.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                continue
            for i, p in enumerate(doc.get("pairs") or []):
                out.append({"scene_id": doc.get("scene_id", cap.parent.name), "kind": kind, "index": i + 1,
                            "pair_id": p.get("pair_id"), "pattern_state": p.get("pattern_state"),
                            "captured_at": p.get("captured_at"), "files": p.get("files"),
                            "working_distance_mm": p.get("working_distance_mm"),
                            "target_ids": p.get("target_ids") or [], "notes": p.get("notes", ""),
                            "dt_ms": (p.get("timestamps") or {}).get("dt_ms"),
                            "calibration_id": p.get("calibration_id")})
    out.sort(key=lambda r: r["captured_at"] or "", reverse=True)
    return out[:max(1, limit)]


def pair_file_path(root: str | Path, kind: str, scene_id: str, name: str) -> Path:
    """저장된 원본 파일의 안전한 경로 (폴더 밖으로 나가는 이름은 거부한다).

    인자:
        root: 원본 쌍 최상위 폴더.
        kind: scene / empty_table.
        scene_id: 장면 이름.
        name: 파일 이름 (예: left_on.png).

    반환:
        존재하는 파일 경로.

    예외:
        ValueError: 종류·이름이 올바르지 않을 때.
        FileNotFoundError: 파일이 없을 때.
    """
    if kind not in KIND_DIRS:
        raise ValueError("종류가 올바르지 않습니다.")
    scene = validate_name(scene_id)
    if not re.fullmatch(r"(left|right)_[\w]+\.png", name):
        raise ValueError("파일 이름이 올바르지 않습니다.")
    path = Path(root) / KIND_DIRS[kind] / scene / name
    if not path.is_file():
        raise FileNotFoundError(name)
    return path
