"""결과 저장소: 모노·스테레오 결과 폴더(<루트>/<장치 키>/<버전>/)를 같은 규칙으로 찾고 읽는다.

결과 폴더 규칙(새 버전만 추가, manifest.json 해시로 변경 검사, 수정·삭제 API 없음)은 모노와 스테레오가 같다.
경로 검사(경로 조작 방지)와 목록·무결성 검사를 이 부모 클래스 한 곳에 두고,
결과 파일 읽기와 목록 요약만 자식 클래스가 정한다. 나중에 라벨 데이터셋 내보내기 결과도 같은 방식으로 붙일 수 있다.

    repo = MonoResultRepository(data_root / "results")
    for row in repo.rows(): ...
    path = repo.path("22660663", "20261214_101010")     # 없는 버전·이상한 이름은 FileNotFoundError
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .io import (MANIFEST_FILE, ResultIntegrityError, get_active_result, list_results, load_result,
                 set_active_result)

# 결과를 읽다가 날 수 있는 오류 (파일 손상·형식 오류 포함). 목록에서는 '무결성 실패'로 표시한다.
READ_ERRORS = (ResultIntegrityError, OSError, ValueError, KeyError, TypeError, cv2.error)


class ResultRepository:
    """결과 루트 폴더 하나 (<루트>/<키>/<버전>/). 자식 클래스가 load() 와 summarize() 를 구현한다."""

    key_name = "key"  # 목록·상세 dict 에서 장치 키를 부르는 이름 (모노 'serial', 스테레오 'rig')

    def __init__(self, root: str | Path):
        """결과 루트를 정한다.

        인자:
            root: 결과 최상위 폴더 (예: data/results).
        """
        self.root = Path(root)  # 결과 최상위 폴더

    # ------------------------------------------------------------------ 경로
    def versions(self) -> list[Path]:
        """버전 폴더 목록 (manifest.json 이 있는 것만, 최신 버전부터).

        반환:
            버전 폴더 경로 목록.
        """
        return sorted(list_results(self.root), key=lambda p: p.name, reverse=True)

    def path(self, key: str, version: str) -> Path:
        """키·버전으로 결과 폴더를 찾는다. 루트 바로 아래의 실제 결과 폴더만 허용한다 (경로 조작 방지).

        인자:
            key: 장치 키 (모노: 카메라 시리얼, 스테레오: 리그 이름).
            version: 버전 폴더 이름.

        반환:
            버전 폴더 경로.

        예외:
            FileNotFoundError: 이름이 이상하거나 결과가 없을 때.
        """
        for part in (key, version):
            if not part or part in (".", "..") or any(c in part for c in "/\\:"):
                raise FileNotFoundError(f"{key}/{version}")
        root = self.root.resolve()
        path = root / key / version
        manifest = path / MANIFEST_FILE
        if path.resolve() != path or not manifest.is_file() or manifest.is_symlink():
            raise FileNotFoundError(f"{key}/{version}")
        return path

    def files(self, key: str, version: str) -> list[str]:
        """버전 폴더에 바로 들어 있는 일반 파일 이름 목록.

        인자:
            key: 장치 키.
            version: 버전 이름.

        반환:
            파일 이름 목록 (정렬).
        """
        path = self.path(key, version)
        return sorted(p.name for p in path.iterdir() if p.is_file() and not p.is_symlink())

    # ------------------------------------------------------------------ 사용할 버전 (모노만 씀, 공통으로 둠)
    def active(self, key: str) -> str | None:
        """'사용할 버전'으로 지정된 버전 이름.

        인자:
            key: 장치 키.

        반환:
            버전 이름 또는 None.
        """
        return get_active_result(self.root, key)

    def set_active(self, key: str, version: str) -> dict:
        """'사용할 버전'을 지정한다 (변경된 결과는 ResultIntegrityError).

        인자:
            key: 장치 키.
            version: 버전 이름.

        반환:
            {version, set_at}.
        """
        self.path(key, version)
        return set_active_result(self.root, key, version)

    # ------------------------------------------------------------------ 자식 클래스가 정하는 것
    def load(self, key: str, version: str, verify: bool = True) -> dict[str, Any]:
        """결과를 읽는다.

        인자:
            key: 장치 키.
            version: 버전 이름.
            verify: True 면 무결성 검사.

        반환:
            결과 dict.
        """
        raise NotImplementedError

    def summarize(self, key: str, version: str, result: dict[str, Any]) -> dict[str, Any]:
        """목록 한 줄에 넣을 요약 값.

        인자:
            key: 장치 키.
            version: 버전 이름.
            result: load() 결과.

        반환:
            요약 dict.
        """
        return {}

    # ------------------------------------------------------------------ 공통 목록
    def rows(self) -> list[dict[str, Any]]:
        """결과 목록 (최신부터): {키 이름, version, integrity, integrity_error?, ...요약}.

        반환:
            dict 목록.
        """
        out = []
        for path in self.versions():
            key, version = path.parent.name, path.name
            row: dict[str, Any] = {self.key_name: key, "version": version, "integrity": False}
            try:
                result = self.load(key, version, verify=True)
            except READ_ERRORS as e:
                row["integrity_error"] = str(e)
                try:
                    row.update(self.summarize(key, version, self.load(key, version, verify=False)))
                except READ_ERRORS:
                    pass
            else:
                row["integrity"] = True
                row.update(self.summarize(key, version, result))
            out.append(row)
        return out


class MonoResultRepository(ResultRepository):
    """모노 결과 (data/results/<시리얼>/<버전>/: calibration.yaml + report.json)."""

    key_name = "serial"

    def load(self, key: str, version: str, verify: bool = True) -> dict[str, Any]:
        """모노 결과를 읽는다 (calib.io.load_result).

        인자:
            key: 카메라 시리얼.
            version: 버전 이름.
            verify: True 면 무결성 검사.

        반환:
            {camera_matrix, dist_coeffs, rms, image_size, camera_serial, report, path}.
        """
        return load_result(self.path(key, version), verify=verify)

    def summarize(self, key: str, version: str, result: dict[str, Any]) -> dict[str, Any]:
        """RMS, 장수, 커버리지, 합격 여부, fx/fy, 사용 중 여부.

        인자:
            key: 카메라 시리얼.
            version: 버전 이름.
            result: load() 결과.

        반환:
            요약 dict.
        """
        rep = result.get("report") or {}
        s = rep.get("summary", {})
        return {"active": self.active(key) == version, "rms": s.get("rms_px"), "n_images": s.get("n_images"),
                "coverage": rep.get("coverage"), "passed": rep.get("meta", {}).get("passed"),
                "fx": s.get("fx"), "fy": s.get("fy")}


class StereoResultRepository(ResultRepository):
    """스테레오 결과 (data/results_stereo/<리그>/<버전>/: stereo.yaml + report.json + left/right.yaml)."""

    key_name = "rig"

    def load(self, key: str, version: str, verify: bool = True) -> dict[str, Any]:
        """스테레오 결과를 읽는다. 목록(manifest)의 파일 이름이 안전하고 필수 파일이 있는지도 확인한다.

        인자:
            key: 리그 이름.
            version: 버전 이름.
            verify: True 면 무결성 검사.

        반환:
            load_stereo_result 결과 dict.

        예외:
            ResultIntegrityError: 목록이 이상하거나 파일이 바뀌었을 때.
        """
        from .stereo_io import REPORT_FILE, STEREO_FILE, load_stereo_result
        path = self.path(key, version)
        manifest = json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8"))["sha256"]
        if not isinstance(manifest, dict) or not {STEREO_FILE, REPORT_FILE} <= manifest.keys() or any(
                "/" in name or "\\" in name or ":" in name or name in ("", ".", "..")
                or (path / name).is_symlink() for name in manifest):
            raise ResultIntegrityError("결과 목록의 파일 경로 또는 필수 파일이 올바르지 않습니다.")
        return load_stereo_result(path, verify=verify)

    def summarize(self, key: str, version: str, result: dict[str, Any]) -> dict[str, Any]:
        """합격 여부와 기준선 길이.

        인자:
            key: 리그 이름.
            version: 버전 이름.
            result: load() 결과.

        반환:
            {passed, baseline_mm}.
        """
        return {"passed": result["report"].get("passed"), "baseline_mm": result["baseline_mm"]}


def jsonable(result: dict[str, Any]) -> dict[str, Any]:
    """numpy 배열을 리스트로 바꾼 결과 dict (웹 JSON 응답용).

    인자:
        result: 결과 dict.

    반환:
        새 dict.
    """
    return {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in result.items()}
