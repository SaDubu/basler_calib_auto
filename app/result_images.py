"""저장된 보정 결과에 쓰인 촬영 사진 목록과 축소 이미지 (모노·스테레오 결과 화면에서 조회 전용).

결과 폴더에는 사진이 없고, report.json 의 meta 에 촬영 폴더 경로(session_dir / source_images / source_pairs)가 적혀 있다.
이 모듈은 그 경로에서 report.json 에 이름이 적힌 사진만 찾아 준다 (다른 파일 접근을 막는다).
이상치로 빠진 사진은 촬영 폴더의 rejected/ 로 옮겨져 있을 수 있어 그곳도 찾는다.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core import PROJECT_ROOT

_NAME_RE = re.compile(r"[\w.\-]+")
STATUS_USED = "used"          # 계산에 쓴 사진
STATUS_REMOVED = "removed"    # 이상치로 빠진 사진
STATUS_HOLDOUT = "holdout"    # 계산에는 안 쓰고 검증에만 쓴 쌍 (스테레오)


def _report(result_dir: Path) -> dict:
    """결과 폴더의 report.json 을 읽는다.

    인자:
        result_dir: 결과 버전 폴더.

    반환:
        report dict (없거나 읽을 수 없으면 빈 dict).
    """
    try:
        return json.loads((Path(result_dir) / "report.json").read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        return {}


def _source_dir(meta: dict, keys: tuple[str, ...]) -> Path | None:
    """meta 에 적힌 촬영 폴더 경로 (상대 경로면 프로젝트 폴더 기준).

    인자:
        meta: report.json 의 meta.
        keys: 찾아볼 키 이름들 (앞에 있는 것 우선).

    반환:
        폴더 경로, 적힌 값이 없으면 None.
    """
    for key in keys:
        value = meta.get(key)
        if value:
            p = Path(str(value))
            return p if p.is_absolute() else PROJECT_ROOT / p
    return None


def _find(folder: Path | None, filename: str) -> Path | None:
    """촬영 폴더 또는 그 아래 rejected/ 에서 파일을 찾는다.

    인자:
        folder: 촬영 폴더.
        filename: 파일 이름.

    반환:
        파일 경로 또는 None.
    """
    if folder is None or not _NAME_RE.fullmatch(filename):
        return None
    for p in (folder / filename, folder / "rejected" / filename):
        if p.is_file() and not p.is_symlink():
            return p
    return None


def mono_images(result_dir: str | Path) -> dict[str, Any]:
    """모노 결과에 쓰인 사진 목록 (사용한 사진 + 이상치로 빠진 사진).

    인자:
        result_dir: 모노 결과 버전 폴더.

    반환:
        {folder, folder_found, items: [{name, status, error_px, available}]}.
    """
    rep = _report(Path(result_dir))
    folder = _source_dir(rep.get("meta") or {}, ("session_dir", "source_images"))
    errors = rep.get("per_view_errors") or {}
    items = [{"name": n, "status": STATUS_USED, "error_px": errors.get(n)} for n in rep.get("images") or []]
    items += [{"name": r.get("name"), "status": STATUS_REMOVED, "error_px": r.get("error_px")}
              for r in rep.get("removed") or [] if r.get("name")]
    for it in items:
        it["available"] = _find(folder, it["name"]) is not None
    return {"folder": str(folder) if folder else None, "folder_found": bool(folder and folder.is_dir()),
            "items": items}


def stereo_images(result_dir: str | Path) -> dict[str, Any]:
    """스테레오 결과에 쓰인 사진 쌍 목록 (사용, 검증용, 이상치로 빠진 쌍).

    인자:
        result_dir: 스테레오 결과 버전 폴더.

    반환:
        {folder, folder_found, items: [{name, status, error_px: [왼쪽, 오른쪽] 또는 None, available}]}.
    """
    rep = _report(Path(result_dir))
    folder = _source_dir(rep.get("meta") or {}, ("session_dir", "source_pairs"))
    outlier = rep.get("outlier") or {}
    errors = outlier.get("per_pair_errors") or {}
    items = [{"name": n, "status": STATUS_USED} for n in rep.get("pairs") or []]
    items += [{"name": n, "status": STATUS_HOLDOUT} for n in rep.get("holdout") or []]
    items += [{"name": r.get("name"), "status": STATUS_REMOVED, "removed_error_px": r.get("error_px")}
              for r in outlier.get("removed") or [] if r.get("name")]
    for it in items:
        it["error_px"] = errors.get(it["name"])
        it["available"] = all(_find(folder, f"{it['name']}_{s}.png") for s in ("L", "R"))
    return {"folder": str(folder) if folder else None, "folder_found": bool(folder and folder.is_dir()),
            "items": items}


def _read_scaled(path: Path, width: int) -> np.ndarray | None:
    """사진을 컬러로 읽어 가로 width 이하로 줄인다 (작게 볼 때는 줄여 읽어 빠르게).

    인자:
        path: 사진 경로.
        width: 원하는 최대 가로 크기 (px).

    반환:
        BGR 이미지 또는 None (읽기 실패).
    """
    flag = cv2.IMREAD_COLOR
    if width <= 700:
        flag = cv2.IMREAD_REDUCED_COLOR_4
    elif width <= 1300:
        flag = cv2.IMREAD_REDUCED_COLOR_2
    try:
        img = cv2.imdecode(np.fromfile(path, np.uint8), flag)  # cv2.imread 는 Windows 에서 한글 경로를 읽지 못한다
    except (OSError, cv2.error):  # 읽을 수 없거나 빈 파일
        return None
    if img is None:
        return None
    if img.shape[1] > width:
        s = width / img.shape[1]
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def _jpeg(img: np.ndarray) -> bytes:
    """JPEG 바이트로 만든다.

    인자:
        img: BGR 이미지.

    반환:
        JPEG 바이트.

    예외:
        ValueError: 인코딩 실패.
    """
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("JPEG 로 만들 수 없습니다.")
    return buf.tobytes()


def image_jpeg(path: Path, width: int) -> bytes:
    """사진 파일 하나의 축소 JPEG.

    인자:
        path: 사진 경로.
        width: 최대 가로 크기 (px, 64~2400).

    반환:
        JPEG 바이트.

    예외:
        FileNotFoundError: 읽을 수 없는 파일일 때.
    """
    img = _read_scaled(path, _clamp_width(width))
    if img is None:
        raise FileNotFoundError(path.name)
    return _jpeg(img)


def _clamp_width(width: int) -> int:
    """요청 가로 크기를 64~2400 px 로 제한한다.

    인자:
        width: 요청 값.

    반환:
        제한한 값.
    """
    return max(64, min(int(width), 2400))


def mono_image_jpeg(result_dir: str | Path, name: str, width: int = 360) -> bytes:
    """모노 결과에 쓰인 사진 한 장의 축소 JPEG.

    인자:
        result_dir: 모노 결과 버전 폴더.
        name: 사진 파일 이름 (report.json 에 적힌 이름만 허용).
        width: 가로 크기 (px).

    반환:
        JPEG 바이트.

    예외:
        FileNotFoundError: 목록에 없는 이름이거나 파일이 없을 때.
    """
    listing = mono_images(result_dir)
    if name not in {it["name"] for it in listing["items"]}:
        raise FileNotFoundError(name)
    path = _find(Path(listing["folder"]) if listing["folder"] else None, name)
    img = _read_scaled(path, _clamp_width(width)) if path else None
    if img is None:
        raise FileNotFoundError(name)
    return _jpeg(img)


def stereo_image_jpeg(result_dir: str | Path, name: str, width: int = 480) -> bytes:
    """스테레오 결과에 쓰인 쌍 하나를 왼쪽|오른쪽 나란히 붙인 축소 JPEG.

    인자:
        result_dir: 스테레오 결과 버전 폴더.
        name: 쌍 이름 (report.json 에 적힌 이름만 허용, 예: pair_001_t00_front).
        width: 두 장을 합친 가로 크기 (px).

    반환:
        JPEG 바이트.

    예외:
        FileNotFoundError: 목록에 없는 이름이거나 파일이 없을 때.
    """
    listing = stereo_images(result_dir)
    if name not in {it["name"] for it in listing["items"]}:
        raise FileNotFoundError(name)
    folder = Path(listing["folder"]) if listing["folder"] else None
    width = _clamp_width(width)
    half = max(32, (width - 4) // 2)
    imgs = []
    for side in ("L", "R"):
        path = _find(folder, f"{name}_{side}.png")
        img = _read_scaled(path, half) if path else None
        if img is None:
            raise FileNotFoundError(name)
        imgs.append(img)
    h = max(i.shape[0] for i in imgs)
    imgs = [cv2.copyMakeBorder(i, 0, h - i.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=0) for i in imgs]
    gap = np.full((h, 4, 3), 255, np.uint8)
    return _jpeg(np.hstack([imgs[0], gap, imgs[1]]))
