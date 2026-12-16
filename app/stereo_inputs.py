"""CLI와 웹에서 공통으로 읽는 모노 캘리브레이션 결과."""
import json
from pathlib import Path


def mono_intrinsics(left_path=None, right_path=None) -> tuple[dict, dict]:
    """지정한 모노 결과 폴더에서 내부 파라미터와 출처를 읽고 무결성을 검사한다.

    인자:
        left_path: 왼쪽 모노 결과 폴더 또는 None.
        right_path: 오른쪽 모노 결과 폴더 또는 None.

    반환:
        ({역할: (K, D)}, {역할: {path, version, sha256}}) — 준 것만.
    """
    from calib.io import MANIFEST_FILE, load_result
    intr, src = {}, {}
    for role, p in (("left", left_path), ("right", right_path)):
        if not p:
            continue
        r = load_result(p, verify=True)
        intr[role] = (r["camera_matrix"], r["dist_coeffs"])
        manifest = json.loads((Path(p) / MANIFEST_FILE).read_text(encoding="utf-8"))
        src[role] = {"path": str(p), "version": Path(p).name, "camera_serial": r["camera_serial"],
                     "image_size": r["image_size"], "sha256": manifest["sha256"]}
    return intr, src
