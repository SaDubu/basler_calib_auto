"""스테레오 명령줄 도구 (app/cli.py 에 하위 명령으로 붙는다).

    python -m app.cli stereo-guided [--fake]             # 두 화면 가이드 + 자동 촬영 → 계산 → 결과 저장
    python -m app.cli stereo-synth --n 20                # 테스트용 합성 쌍 생성 (정답 포함)
    python -m app.cli stereo-pairs --scene scene_001     # 체커보드 없이 동기 원본 쌍 저장 + capture.yaml (3D 복원 입력)
        [--pattern on|off|both] [--kind scene|empty_table] [--count N --interval 초] [--out <폴더>]
    python -m app.cli stereo-calib --pairs <폴더>         # 저장된 쌍으로 계산 + 결과 저장
        [--left-result <모노 결과 폴더> --right-result <모노 결과 폴더>]   # 카메라별 내부 파라미터를 모노 결과로

리그는 --rig 로 고르고, 없으면 app.yaml 의 active_rig.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from core import load_board, load_calibration_config
from core.rig import ROLES, load_rig
from .stereo_inputs import mono_intrinsics

log = logging.getLogger(__name__)

IMG_EXTS = {".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg"}


def stereo_results_root() -> Path:
    """스테레오 결과 최상위 폴더 (data/results_stereo).

    반환:
        절대 경로.
    """
    from app.cli import data_dir
    return data_dir() / "results_stereo"


def _print_report(rep) -> None:
    """계산 결과를 사람이 읽기 좋게 출력한다.

    인자:
        rep: StereoReport.
    """
    s = rep.result.summary()
    v = rep.validation
    print(json.dumps(s, ensure_ascii=False, indent=2))
    print(f"내부 파라미터: 왼쪽 {rep.intrinsics_source.get('left')}, 오른쪽 {rep.intrinsics_source.get('right')}")
    for r in rep.outlier.removed:
        print(f"  제거: {r['name']} ({r['error_px']:.3f} px)")
    print(f"검증 ({v.get('n_pairs', 0)}쌍, 계산에 안 쓴 쌍):")
    for k, c in (v.get("checks") or {}).items():
        print(f"  {k:14s} {c['value']:>9} (기준 {c['limit']}) {'통과' if c['ok'] else '불합격'}")
    for w in rep.warnings:
        print(f"  주의: {w}")
    print(f"판정: {'합격' if rep.passed else '불합격'}")


def _save(rep, rig, board, serials: dict, extra_meta: dict) -> Path:
    """결과를 data/results_stereo/<리그>/ 에 새 버전으로 저장한다 (정렬 확인 이미지 없이).

    인자:
        rep: StereoReport.
        rig: 리그 설정.
        board: 보드 사양.
        serials: {역할: 시리얼}.
        extra_meta: 추가 기록.

    반환:
        버전 폴더.
    """
    from calib.stereo_io import save_stereo_result
    meta = {"rig": rig.to_dict(), "board": board.to_dict(), **extra_meta}
    return save_stereo_result(rep, stereo_results_root(), rig.name, serials, meta=meta)


def cmd_stereo_synth(args):
    """[stereo-synth] 가짜 리그로 두 화면에 모두 보이는 무작위 자세의 쌍을 만든다 (정답 파라미터도 저장).

    인자:
        args: 명령줄 인자 (--rig, --n, --seed, --out).
    """
    from app.cli import new_session_dir
    from core.fake_stereo import FakeStereoRig
    rig = load_rig(args.rig)
    board = load_board(args.board)
    fake = FakeStereoRig(rig, board, seed=args.seed)
    out = Path(args.out) if args.out else new_session_dir("stereo_synth")
    out.mkdir(parents=True, exist_ok=True)
    with fake:
        for i in range(args.n):
            p = fake.grab_pair()
            cv2.imwrite(str(out / f"pair_{i + 1:03d}_L.png"), p.left)
            cv2.imwrite(str(out / f"pair_{i + 1:03d}_R.png"), p.right)
    (out / "ground_truth.json").write_text(json.dumps({
        "K_left": fake.true_K["left"].tolist(), "K_right": fake.true_K["right"].tolist(),
        "dist_left": np.asarray(fake.true_dist["left"]).tolist(),
        "dist_right": np.asarray(fake.true_dist["right"]).tolist(),
        "R": fake.true_R.tolist(), "T": fake.true_T.tolist(),
        "baseline_mm": float(np.linalg.norm(fake.true_T))}, indent=2))
    print(f"{args.n}쌍 생성: {out}")


def load_pairs(folder: Path, board, rig) -> tuple[list, list, list, tuple, list]:
    """폴더의 *_L / *_R 이미지 쌍을 읽어 코너를 검출하고, 오른쪽 코너 순서를 왼쪽에 맞춘다.

    인자:
        folder: 쌍 폴더 (이름_L.png, 이름_R.png).
        board: 보드 사양.
        rig: 리그 설정 (설계값으로 코너 순서 확인).

    반환:
        (왼쪽 코너 목록, 오른쪽 코너 목록, 쌍 이름 목록, 이미지 크기, 건너뛴 쌍 목록).
    """
    from calib.patterns import detect_checkerboard
    from calib.stereo import align_right_corners
    lefts = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS and p.stem.endswith("_L"))
    prof = rig.camera_profile("left")
    K_l, K_r = prof.approx_camera_matrix(), rig.camera_profile("right").approx_camera_matrix()
    R0, T0 = rig.nominal_extrinsics()
    cl, cr, names, skipped = [], [], [], []
    size = None
    for pl in lefts:
        base = pl.stem[:-2]
        pr = next((pl.with_name(base + "_R" + ext) for ext in (pl.suffix, ".png", ".bmp")
                   if pl.with_name(base + "_R" + ext).is_file()), None)
        if pr is None:
            skipped.append(f"{base} (오른쪽 없음)")
            continue
        a, b = cv2.imread(str(pl), cv2.IMREAD_UNCHANGED), cv2.imread(str(pr), cv2.IMREAD_UNCHANGED)
        if a is None or b is None:
            skipped.append(f"{base} (읽기 실패)")
            continue
        sz = (a.shape[1], a.shape[0])
        if size is None:
            size = sz
        if sz != size or (b.shape[1], b.shape[0]) != size:
            sys.exit(f"이미지 크기가 다릅니다: {base}")
        dl = detect_checkerboard(a, board, scale=0.5)
        dr = detect_checkerboard(b, board, scale=0.5)
        if dl is None or dr is None:
            skipped.append(f"{base} (미검출)")
            print(f"  미검출: {base}")
            continue
        c_r, flipped, _ = align_right_corners(dr.corners, dl.corners, board, K_l, K_r, R0, T0)
        cl.append(dl.corners)
        cr.append(c_r)
        names.append(base)
    return cl, cr, names, size, skipped


def offline_serials(rig, left: str | None = None, right: str | None = None) -> dict[str, str]:
    """저장된 사진으로 계산할 때 결과에 적을 좌우 시리얼 (명령줄 값 > 리그 파일 값, 없으면 빈 문자열).

    인자:
        rig: 리그 설정.
        left: --left-serial 값.
        right: --right-serial 값.

    반환:
        {'left': 시리얼, 'right': 시리얼}.

    예외:
        SystemExit: 좌우 시리얼이 같을 때.
    """
    given = {"left": left, "right": right}
    serials = {r: str(given[r] or rig.cameras[r].serial or "").strip() for r in ROLES}
    if serials["left"] and serials["left"] == serials["right"]:
        sys.exit("왼쪽과 오른쪽 시리얼이 같습니다.")
    return serials


def cmd_stereo_calib(args):
    """[stereo-calib] 폴더의 쌍으로 스테레오 캘리브레이션을 하고 합격 판정 후 결과를 새 버전으로 저장한다.

    인자:
        args: 명령줄 인자 (--pairs, --rig, --left-result, --right-result, --left-serial, --right-serial, --no-save).
    """
    from calib.stereo import run_stereo_calibration
    rig = load_rig(args.rig)
    board = load_board(args.board)
    cfg = load_calibration_config()
    folder = Path(args.pairs)
    cl, cr, names, size, skipped = load_pairs(folder, board, rig)
    print(f"검출 {len(names)}쌍 (건너뜀 {len(skipped)})")
    if len(names) < 6:
        sys.exit("보드가 두 화면 모두에서 검출된 쌍이 6쌍 미만이라 계산할 수 없습니다.")
    intr, src = mono_intrinsics(args.left_result, args.right_result)
    rep = run_stereo_calibration(board, cl, cr, names, size, cfg, intrinsics=intr or None)
    _print_report(rep)
    if args.no_save:
        return
    serials = offline_serials(rig, args.left_serial, args.right_serial)
    if not all(serials.values()):
        print("주의: 좌우 카메라 시리얼이 비어 있습니다. 결과는 저장하지만 3D 복원(MAVS)에서 좌우 순서를 확인할 수 없습니다.\n"
              "      --left-serial / --right-serial 을 주거나 리그 파일에 시리얼을 적은 뒤 다시 계산하는 것을 권장합니다.")
    out = _save(rep, rig, board, serials, {"source_pairs": str(folder), "skipped": skipped,
                                           "mono_results": src})
    print(f"결과 저장: {out}")


def run_stereo_guided(rig_cam, session, display_width: int = 1400) -> object | None:
    """창을 띄워 스테레오 가이드 촬영을 진행한다 (왼쪽·오른쪽 나란히). 계산 결과(StereoReport) 또는 None.

    화면 한 개 그리기는 모노와 같은 app.guided.render 를 쓴다.

    인자:
        rig_cam: 열린 리그 (StereoRig 또는 FakeStereoRig).
        session: StereoSession.
        display_width: 창 가로 크기 (두 화면 합계, px).

    반환:
        마지막 계산 결과 StereoReport, 계산하지 않았으면 None.
    """
    from .stereo_draw import stereo_render
    win = "basler_calib_auto - stereo guided capture"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    banner, banner_until, report = None, 0.0, None
    rig_cam.start_stream()
    try:
        while True:
            pair = rig_cam.latest_pair()
            if pair is None:
                if (cv2.waitKey(5) & 0xFF) in (ord("q"), 27):
                    break
                continue
            st = session.feed(pair)
            now = time.monotonic()
            if st.captured:
                banner, banner_until = (f"촬영 완료: {st.captured}", f"Captured: {st.captured}"), now + 1.5
            b = banner if now < banner_until else None
            vis = stereo_render(pair, st, session, display_width, b, show_keys=True)
            cv2.imshow(win, vis)
            key = cv2.waitKey(1) & 0xFF
            do_cal = session.should_auto_calibrate()
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                session.skip()
            elif key == ord(" "):
                name = session.capture(pair)
                banner = (f"강제 촬영: {name}", f"Forced: {name}") if name else \
                    ("두 화면 모두에서 보드가 검출되지 않아 저장하지 않았습니다", "Board not detected in both")
                banner_until = now + 1.5
            elif key == ord("c"):
                do_cal = True
            if do_cal:
                if not session.can_calibrate:
                    banner, banner_until = (f"최소 {session.min_pairs}쌍이 필요합니다",
                                            f"Need {session.min_pairs} pairs"), now + 2
                else:
                    session.mark_auto_calibrated()
                    report = session.calibrate()
                    _print_report(report)
                    if session.finished_capturing:
                        break
    finally:
        rig_cam.stop_stream()
        cv2.destroyWindow(win)
    return report


def cmd_stereo_guided(args):
    """[stereo-guided] 두 화면 가이드 창으로 쌍을 자동 촬영하고 계산·저장한다. --fake 면 가상의 손으로 시뮬레이션.

    인자:
        args: 명령줄 인자 (--rig, --fake, --out, --left-result, --right-result).
    """
    from app.cli import new_session_dir
    from calib.stereo_session import StereoSession
    rig = load_rig(args.rig)
    board = load_board(args.board)
    cfg = load_calibration_config()
    profiles = {r: rig.camera_profile(r) for r in ROLES}
    out = Path(args.out) if args.out else new_session_dir("stereo_captures")
    intr, src = mono_intrinsics(args.left_result, args.right_result)
    try:
        session = StereoSession(rig, profiles, board, cfg, out, intrinsics=intr or None)
    except ValueError as e:
        sys.exit(f"가이드를 만들 수 없습니다: {e}")
    if args.fake:
        from calib.simulate import SimulatedHand
        from core.fake_stereo import FakeStereoRig
        rig_cam = FakeStereoRig(rig, board, pose_provider=SimulatedHand(session))
    else:
        from core.rig import StereoRig
        rig_cam = StereoRig(rig)
    with rig_cam:
        info = rig_cam.info()
        rep = run_stereo_guided(rig_cam, session)
    print(f"촬영 {session.n_captured}쌍: {out}")
    if rep is not None:
        serials = {r: str(info.get(r, {}).get("serial") or rig.cameras[r].serial or "") for r in ROLES}
        path = _save(rep, rig, board, serials, {"session_dir": str(out), "mono_results": src,
                                                "fake": bool(args.fake)})
        print(f"결과 저장: {path}")


def _next_fresh_pair(rig_cam, last_id: int, timeout_s: float = 30.0):
    """직전에 쓴 것과 다른 새 동기 쌍이 나올 때까지 기다린다.

    인자:
        rig_cam: 영상이 흐르는 리그.
        last_id: 이미 저장한 쌍 번호 (같은 쌍을 두 번 저장하지 않으려고).
        timeout_s: 최대 대기 시간 (초).

    반환:
        FramePair.

    예외:
        SystemExit: 시간 안에 새 쌍이 없을 때.
    """
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        pair = rig_cam.latest_pair()
        if pair is not None and pair.pair_id != last_id:
            return pair
        time.sleep(0.01)
    sys.exit("새 영상 쌍이 들어오지 않습니다. 카메라 연결·동기 방식(트리거 배선)을 확인하세요.")


def cmd_stereo_pairs(args):
    """[stereo-pairs] 체커보드 없이 동기 원본 쌍을 저장하고 capture.yaml 에 기록한다. --pattern both 는 ON 저장 뒤 패턴을 끄라고 안내하고 OFF 도 저장.

    인자:
        args: 명령줄 인자 (--rig, --scene, --pattern, --kind, --count, --interval, --distance-mm,
              --targets, --notes, --projector, --out, --fake, --calibration-version).
    """
    from app.cli import data_dir
    from calib.raw_pairs import default_pairs_root, save_raw_pair
    from core import PROJECT_ROOT, load_app_config
    rig = load_rig(args.rig)
    root = Path(args.out) if args.out else default_pairs_root(load_app_config(), data_dir(), PROJECT_ROOT)
    states = ["on", "off"] if args.pattern == "both" else [args.pattern]
    targets = [t.strip() for t in (args.targets or "").split(",") if t.strip()]
    if args.fake:
        from core.fake_stereo import FakeStereoRig
        rig_cam = FakeStereoRig(rig, load_board(args.board))
    else:
        from core.rig import StereoRig
        rig_cam = StereoRig(rig)
    last_id, n = -1, 0
    with rig_cam:
        rig_cam.start_stream()
        info = rig_cam.info()
        for state in states:
            if state == "off" and args.pattern == "both":
                if not args.yes:
                    input("점 패턴을 끄고 물체·카메라가 움직이지 않는지 확인한 뒤 Enter 를 누르세요... ")
            for i in range(args.count):
                pair = _next_fresh_pair(rig_cam, last_id)
                last_id = pair.pair_id
                try:
                    saved = save_raw_pair(root, args.scene, pair, info, rig_name=rig.name,
                                          results_root=stereo_results_root(), kind=args.kind,
                                          pattern_state=state, working_distance_mm=args.distance_mm,
                                          target_ids=targets, notes=args.notes or "", projector_id=args.projector,
                                          calibration_version=args.calibration_version,
                                          max_pair_dt_ms=rig.sync.max_pair_dt_ms)
                except ValueError as e:
                    sys.exit(f"저장하지 못했습니다: {e}")
                n += 1
                print(f"[{n}] {state.upper()} 쌍 {pair.pair_id} (시각 차 {pair.dt_ms:.1f} ms): "
                      + ", ".join(Path(f).name for f in saved["files"]))
                for w in saved["warnings"]:
                    print(f"  주의: {w}")
                if i + 1 < args.count:
                    time.sleep(max(args.interval, 0))
    print(f"저장 폴더: {saved['folder']}\ncapture.yaml: {Path(saved['folder']) / 'capture.yaml'}")


def add_stereo_commands(sub) -> None:
    """app/cli.py 의 하위 명령 목록에 스테레오 명령을 붙인다.

    인자:
        sub: argparse 하위 명령 객체 (add_subparsers 결과).
    """
    def common(s):
        """스테레오 명령 공통 인자 (--rig).

        인자:
            s: 하위 명령 파서.
        """
        s.add_argument("--rig", help="리그 이름 (기본: app.yaml 의 active_rig)")

    def mono(s):
        """모노 결과로 내부 파라미터를 줄 때 쓰는 인자.

        인자:
            s: 하위 명령 파서.
        """
        s.add_argument("--left-result", help="왼쪽 카메라 모노 결과 폴더 (내부 파라미터로 사용)")
        s.add_argument("--right-result", help="오른쪽 카메라 모노 결과 폴더")

    s = sub.add_parser("stereo-guided", help="스테레오 가이드 촬영")
    common(s); mono(s)
    s.add_argument("--fake", action="store_true", help="카메라 없이 가상의 손으로 시뮬레이션")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_stereo_guided)
    s = sub.add_parser("stereo-synth", help="테스트용 합성 쌍 생성")
    common(s)
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out")
    s.set_defaults(fn=cmd_stereo_synth)
    s = sub.add_parser("stereo-pairs", help="체커보드 없이 동기 원본 쌍 저장 (3D 복원 입력)")
    common(s)
    s.add_argument("--scene", required=True, help="장면 이름 (저장 폴더 이름)")
    s.add_argument("--pattern", choices=["on", "off", "both"], default="on", help="점 패턴 상태 (both: ON 저장 뒤 OFF 도 저장)")
    s.add_argument("--kind", choices=["scene", "empty_table"], default="scene", help="물체 장면 / 빈 작업대 기준")
    s.add_argument("--count", type=int, default=1, help="상태마다 저장할 쌍 수")
    s.add_argument("--interval", type=float, default=1.0, help="여러 쌍을 저장할 때 간격 (초)")
    s.add_argument("--distance-mm", type=float, help="대략적인 촬영 거리 (mm)")
    s.add_argument("--targets", help="대상 ID (쉼표로 구분)")
    s.add_argument("--notes", help="메모")
    s.add_argument("--projector", help="점 패턴 광원 모듈 이름")
    s.add_argument("--calibration-version", help="기록할 스테레오 보정 버전 (기본: 사용할 버전, 없으면 합격한 가장 새 버전)")
    s.add_argument("--out", help="원본 쌍 최상위 폴더 (기본: data/mavs_data 또는 app.yaml 의 pairs_dir)")
    s.add_argument("--fake", action="store_true", help="카메라 없이 가상 리그 사용")
    s.add_argument("--yes", action="store_true", help="--pattern both 에서 OFF 전에 묻지 않음")
    s.set_defaults(fn=cmd_stereo_pairs)
    s = sub.add_parser("stereo-calib", help="저장된 쌍으로 스테레오 캘리브레이션")
    common(s); mono(s)
    s.add_argument("--pairs", required=True, help="쌍 폴더 (이름_L.png / 이름_R.png)")
    s.add_argument("--left-serial", help="왼쪽 카메라 시리얼 (기본: 리그 파일 값). 3D 복원에서 좌우 순서 확인에 쓴다")
    s.add_argument("--right-serial", help="오른쪽 카메라 시리얼 (기본: 리그 파일 값)")
    s.add_argument("--no-save", action="store_true")
    s.set_defaults(fn=cmd_stereo_calib)
