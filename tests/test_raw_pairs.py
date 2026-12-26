"""동기 원본 쌍 저장 (calib/raw_pairs.py) 과 명령줄 stereo-pairs 를 검증한다."""
import hashlib
import os
import stat
from argparse import Namespace

import cv2
import numpy as np
import pytest
import yaml

from calib.io import save_version, verify_result
from calib.raw_pairs import (calibration_reference, list_raw_pairs, pair_file_path, save_raw_pair,
                             validate_name)
from core.rig import FramePair
from test_stereo import cfgdir  # noqa: F401  (시험용 작은 리그 설정 폴더)

INFO = {"sync_mode": "software",
        "left": {"serial": "L-1", "pixel_format": "BayerRG8", "exposure_us": 5000, "gain_db": 1.5,
                 "offset_x": 0, "offset_y": 0, "width": 64, "height": 48},
        "right": {"serial": "R-1", "pixel_format": "BayerRG8", "exposure_us": 5000, "gain_db": 1.5,
                  "offset_x": 0, "offset_y": 0, "width": 64, "height": 48}}


def make_pair(pair_id=1, seed=0, size=(64, 48)):
    """무작위 무늬의 작은 컬러 프레임 쌍 (저장 후 비트 단위로 같은지 확인하기 위해 잡음을 넣는다).

    인자:
        pair_id: 짝 번호.
        seed: 무늬를 정하는 난수 시드 (같으면 같은 영상).
        size: 영상 크기 (가로, 세로) px.

    반환:
        두 프레임의 수신 시각이 2 ms 다른 FramePair.
    """
    rng = np.random.default_rng(seed)
    w, h = size
    return FramePair(pair_id=pair_id, left=rng.integers(0, 256, (h, w, 3), dtype=np.uint8),
                     right=rng.integers(0, 256, (h, w, 3), dtype=np.uint8), t_left_ns=1_000_000_000,
                     t_right_ns=1_002_000_000, left_frame_id=7, right_frame_id=8,
                     left_cam_ts=111, right_cam_ts=222)


def test_save_is_lossless_and_documented(tmp_path):
    """원본이 비트 단위로 같고, capture.yaml 에 필요한 항목이 모두 있으며, 파일이 읽기 전용이다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    pair = make_pair()
    out = save_raw_pair(tmp_path, "scene_001", pair, INFO, rig_name="rig", working_distance_mm=1000,
                        target_ids=["wrench_01"], notes="광택 금속", projector_id="proj_A", max_pair_dt_ms=30)
    folder = tmp_path / "sessions" / "scene_001"
    left = cv2.imread(str(folder / "left_on.png"), cv2.IMREAD_UNCHANGED)
    right = cv2.imread(str(folder / "right_on.png"), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(left, pair.left) and np.array_equal(right, pair.right)
    assert not os.access(folder / "left_on.png", os.W_OK) or os.name == "nt" or os.geteuid() == 0
    assert not (folder / "left_on.png").stat().st_mode & stat.S_IWUSR
    doc = yaml.safe_load((folder / "capture.yaml").read_text(encoding="utf-8"))
    assert doc["scene_id"] == "scene_001" and doc["image_size_px"] == [64, 48]
    assert doc["left_serial"] == "L-1" and doc["right_serial"] == "R-1" and doc["projector_id"] == "proj_A"
    assert doc["pixel_format"]["camera"]["left"] == "BayerRG8" and "BGR8" in doc["pixel_format"]["file"]
    assert doc["sensor_roi"]["left"] == {"offset_x": 0, "offset_y": 0, "width": 64, "height": 48}
    p = doc["pairs"][0]
    assert p["pair_id"] == 1 and p["pattern_state"] == "on" and p["files"] == {"left": "left_on.png", "right": "right_on.png"}
    assert p["frame_ids"] == {"left": 7, "right": 8}
    assert p["timestamps"]["dt_ms"] == 2.0 and p["timestamps"]["left_camera_ticks"] == 111
    assert "pc_monotonic_ns" in p["timestamps"]["clock_domain"]
    assert p["exposure_us"]["left"] == 5000 and p["gain_db"]["right"] == 1.5
    assert p["working_distance_mm"] == 1000 and p["target_ids"] == ["wrench_01"] and p["notes"] == "광택 금속"
    assert p["sha256"]["left"] == hashlib.sha256((folder / "left_on.png").read_bytes()).hexdigest()
    assert out["warnings"] and p["calibration_id"] is None  # 보정 결과가 없으면 비우고 알린다


def test_on_off_pair_and_repeats_never_overwrite(tmp_path):
    """같은 장면에 패턴 ON/OFF 를 따로 저장하고, 같은 상태를 다시 찍으면 번호가 붙으며 덮어쓰지 않는다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    save_raw_pair(tmp_path, "s", make_pair(1, 1), INFO, rig_name="r", pattern_state="on")
    save_raw_pair(tmp_path, "s", make_pair(2, 2), INFO, rig_name="r", pattern_state="off")
    save_raw_pair(tmp_path, "s", make_pair(3, 3), INFO, rig_name="r", pattern_state="on")
    names = sorted(p.name for p in (tmp_path / "sessions" / "s").glob("*.png"))
    assert names == ["left_off.png", "left_on.png", "left_on_02.png", "right_off.png", "right_on.png", "right_on_02.png"]
    doc = yaml.safe_load((tmp_path / "sessions" / "s" / "capture.yaml").read_text(encoding="utf-8"))
    assert [p["pattern_state"] for p in doc["pairs"]] == ["on", "off", "on"]
    first = cv2.imread(str(tmp_path / "sessions" / "s" / "left_on.png"))
    assert np.array_equal(first, make_pair(1, 1).left)  # 첫 파일은 그대로
    items = list_raw_pairs(tmp_path)
    assert len(items) == 3 and {i["pattern_state"] for i in items} == {"on", "off"}


def test_empty_table_uses_separate_folder(tmp_path):
    """빈 작업대 기준은 empty_table/<이름>/ 에 left_00, left_01 ... 로 저장한다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    for i in range(2):
        save_raw_pair(tmp_path, "table_001", make_pair(i + 1, i), INFO, rig_name="r", kind="empty_table",
                      pattern_state="off")
    folder = tmp_path / "empty_table" / "table_001"
    assert sorted(p.name for p in folder.glob("*.png")) == ["left_00.png", "left_01.png", "right_00.png", "right_01.png"]
    assert list_raw_pairs(tmp_path)[0]["kind"] == "empty_table"


@pytest.mark.parametrize("name", ["", "  ", "../x", "a/b", "a\\b", "..", "x" * 65, "scene."])
def test_unsafe_scene_names_are_rejected(tmp_path, name):
    """폴더 밖으로 나가거나 폴더 이름으로 쓸 수 없는 장면 이름은 저장 전에 거절한다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
        name: 거절해야 하는 장면 이름.
    """
    with pytest.raises(ValueError):
        save_raw_pair(tmp_path, name, make_pair(), INFO, rig_name="r")
    assert not list(tmp_path.rglob("*.png"))


def test_bad_arguments_and_size_change(tmp_path):
    """패턴 상태·종류·거리가 이상하거나 같은 장면에서 영상 크기가 달라지면 거절한다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    for kwargs in ({"pattern_state": "maybe"}, {"kind": "x"}, {"working_distance_mm": 5}):
        with pytest.raises(ValueError):
            save_raw_pair(tmp_path, "s", make_pair(), INFO, rig_name="r", **kwargs)
    save_raw_pair(tmp_path, "s", make_pair(), INFO, rig_name="r")
    with pytest.raises(ValueError, match="크기"):
        save_raw_pair(tmp_path, "s", make_pair(size=(80, 60)), INFO, rig_name="r")
    assert validate_name(" scene 01 ") == "scene 01"


def test_calibration_is_recorded_copied_and_checked(tmp_path):
    """저장된 보정 버전의 id·해시를 기록하고 사본을 두며, 변조된 결과는 거절한다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    results = tmp_path / "res"
    version = save_version(results, "rig", lambda d, ts: (d / "stereo.yaml").write_text("T: [1, 2, 3]\n", encoding="utf-8"))
    cal = calibration_reference(results, "rig")
    assert cal["calibration_id"] == f"rig_{version.name}"
    assert cal["sha256"] == hashlib.sha256((version / "stereo.yaml").read_bytes()).hexdigest()
    out = save_raw_pair(tmp_path / "data", "s", make_pair(), INFO, rig_name="rig", results_root=results)
    assert out["pair"]["calibration_id"] == cal["calibration_id"] and not out["warnings"]
    copy = tmp_path / "data" / "calibration" / cal["calibration_id"]
    assert (copy / "stereo.yaml").read_text(encoding="utf-8") == "T: [1, 2, 3]\n" and (copy / "manifest.json").is_file()
    doc = yaml.safe_load((tmp_path / "data" / "sessions" / "s" / "capture.yaml").read_text(encoding="utf-8"))
    assert doc["calibration_sha256"] == cal["sha256"] and doc["calibration_dir"] == f"calibration/{cal['calibration_id']}"
    os.chmod(version / "stereo.yaml", stat.S_IREAD | stat.S_IWRITE)
    (version / "stereo.yaml").write_text("T: [9, 9, 9]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="손상"):
        save_raw_pair(tmp_path / "data", "s2", make_pair(), INFO, rig_name="rig", results_root=results)


def _save_stereo_version(results, passed):
    """시험용 스테레오 결과 버전 (report.json 의 passed 만 다르게).

    인자:
        results: 결과 최상위 폴더.
        passed: report.json 에 적을 합격 여부.

    반환:
        새로 만든 결과 버전 폴더 경로.
    """
    import json

    def write(d, ts):
        """결과 폴더에 시험용 stereo.yaml·report.json 을 쓴다 (d: 버전 폴더, ts: 시각 문자열).

        인자:
            d: 새 결과 버전 폴더.
            ts: 버전 시각 문자열 (쓰지 않는다).
        """
        (d / "stereo.yaml").write_text(f"T: [1, 2, {int(passed)}]\n", encoding="utf-8")
        (d / "report.json").write_text(json.dumps({"passed": passed}), encoding="utf-8")
    return save_version(results, "rig", write)


def test_failed_calibration_is_not_picked_silently(tmp_path):
    """자동 선택은 합격 결과만 고르고, 모두 불합격이면 막고, 직접 지정한 불합격 결과는 경고와 함께 기록한다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    import time
    results = tmp_path / "res"
    bad = _save_stereo_version(results, False)
    with pytest.raises(ValueError, match="불합격"):
        calibration_reference(results, "rig")
    time.sleep(1.1)  # 버전 폴더 이름이 초 단위 시각
    good = _save_stereo_version(results, True)
    time.sleep(1.1)
    _save_stereo_version(results, False)  # 가장 새 것이 불합격이어도 합격 버전을 고른다
    cal = calibration_reference(results, "rig")
    assert cal["version"] == good.name and cal["passed"] is True and cal["warning"] is None
    out = save_raw_pair(tmp_path / "data", "s", make_pair(), INFO, rig_name="rig", results_root=results,
                        calibration_version=bad.name)
    assert out["pair"]["calibration_passed"] is False and any("불합격" in w for w in out["warnings"])


def test_file_lookup_blocks_path_tricks(tmp_path):
    """미리보기용 파일 경로는 폴더 밖과 이상한 이름을 거부한다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    save_raw_pair(tmp_path, "s", make_pair(), INFO, rig_name="r")
    assert pair_file_path(tmp_path, "scene", "s", "left_on.png").is_file()
    for args in (("scene", "s", "../capture.yaml"), ("scene", "..", "left_on.png"), ("other", "s", "left_on.png"),
                 ("scene", "s", "left_on.png/../../x.png")):
        with pytest.raises(ValueError):
            pair_file_path(tmp_path, *args)
    with pytest.raises(FileNotFoundError):
        pair_file_path(tmp_path, "scene", "s", "left_off.png")


def test_cli_saves_on_and_off_pairs(tmp_path, cfgdir, monkeypatch):
    """stereo-pairs --fake 가 작은 시험 리그로 ON/OFF 쌍을 저장한다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
        cfgdir: 시험용 카메라와 리그를 추가한 설정 폴더.
        monkeypatch: 테스트 동안만 함수·설정을 바꾸는 도구 (pytest).
    """
    import app.stereo_cli as cli
    from core.fake_stereo import FakeStereoRig
    from core.rig import load_rig
    monkeypatch.setattr(cli, "load_rig", lambda name=None: load_rig("test_rig", cfgdir))
    monkeypatch.setattr(cli, "load_board", lambda name=None: __import__("core").load_board(None, cfgdir))
    orig = FakeStereoRig.__init__
    monkeypatch.setattr(FakeStereoRig, "__init__", lambda self, rig, board, config_dir=cfgdir, **kw: orig(self, rig, board, config_dir, **kw))
    args = Namespace(rig=None, board=None, scene="scene_cli", pattern="both", kind="scene", count=1, interval=0,
                     distance_mm=900.0, targets="a, b", notes="cli", projector=None, calibration_version=None,
                     out=str(tmp_path), fake=True, yes=True)
    cli.cmd_stereo_pairs(args)
    folder = tmp_path / "sessions" / "scene_cli"
    assert (folder / "left_on.png").is_file() and (folder / "right_off.png").is_file()
    doc = yaml.safe_load((folder / "capture.yaml").read_text(encoding="utf-8"))
    assert [p["pattern_state"] for p in doc["pairs"]] == ["on", "off"] and doc["pairs"][0]["target_ids"] == ["a", "b"]
    assert doc["pairs"][0]["pair_id"] != doc["pairs"][1]["pair_id"]


@pytest.mark.parametrize("existing", ["new", "partial", "conflict"])
def test_stereo_copy_preserves_manifest(tmp_path, existing):
    """신규 사본과 예전 불완전 사본을 검증하고, 서로 다른 보정의 혼합을 막는다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
        existing: 이미 있는 보정 사본의 상태 (new / partial / conflict).
    """
    results = tmp_path / "results"

    def write_files(folder, timestamp):
        """결과 폴더에 이름만 적힌 시험용 파일 4개를 쓴다 (folder: 버전 폴더, timestamp: 시각 문자열).

        인자:
            folder: 새 결과 버전 폴더.
            timestamp: 버전 시각 문자열 (쓰지 않는다).
        """
        for name in ("stereo.yaml", "report.json", "left.yaml", "right.yaml"):
            (folder / name).write_text(name, encoding="utf-8")

    version = save_version(results, "rig", write_files)
    dest = tmp_path / "calibration" / f"rig_{version.name}"
    if existing != "new":
        dest.mkdir(parents=True)
        for name in ("stereo.yaml", "report.json", "manifest.json"):
            (dest / name).write_bytes((version / name).read_bytes())
    if existing == "conflict":
        (dest / "stereo.yaml").write_bytes(b"other")
        with pytest.raises(ValueError, match="기존 보정 사본"):
            save_raw_pair(tmp_path, "scene", make_pair(), INFO, rig_name="rig", results_root=results)
        assert (dest / "stereo.yaml").read_bytes() == b"other"
        assert not (dest / "left.yaml").exists()
        assert not (tmp_path / "sessions/scene/left_on.png").exists()
        return
    save_raw_pair(tmp_path, "scene", make_pair(), INFO, rig_name="rig", results_root=results)
    verify_result(dest)
    for name in ("left.yaml", "right.yaml"):
        assert (dest / name).read_bytes() == (version / name).read_bytes()
        assert not (dest / name).stat().st_mode & stat.S_IWUSR
