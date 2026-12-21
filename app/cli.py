"""명령줄 도구.

    python -m app.cli devices                    # 연결된 카메라 목록
    python -m app.cli profile                    # 활성 프로파일 / 보드 확인
    python -m app.cli board-pdf                  # A4 체커보드 PDF 생성
    python -m app.cli grab [--fake]              # 한 장 촬영
    python -m app.cli capture [--fake]           # 미리보기 + 수동 촬영 (SPACE 저장, Q 종료)
    python -m app.cli guided [--fake]            # 가이드 화면 + 기울기 감지 자동 촬영
    python -m app.cli synth --n 25               # 테스트용 합성 이미지 생성
    python -m app.cli calibrate --images <폴더>  # 캘리브레이션 + 이상치 제거 + 결과 저장
    python -m app.cli serve [--fake]             # 웹 서버 (브라우저: http://<PC IP>:8000)

스테레오 (app/stereo_cli.py):
    python -m app.cli stereo-guided [--fake]     # 두 화면 가이드 + 자동 촬영 + 계산
    python -m app.cli stereo-synth --n 20        # 테스트용 합성 쌍 생성
    python -m app.cli stereo-calib --pairs <폴더> # 저장된 쌍으로 스테레오 캘리브레이션
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

from core import (PROJECT_ROOT, CameraError, list_devices, load_app_config, load_board,
                  load_calibration_config, load_profile, open_camera)
from calib import (calibrate_with_outlier_removal, detect_checkerboard, draw_detection,
                   save_result, sharpness)

IMG_EXTS = {".png", ".bmp", ".tif", ".tiff", ".jpg", ".jpeg"}


def data_dir() -> Path:
    """app.yaml 의 data_dir (캡처·결과 저장 위치) 절대 경로를 돌려준다.

    반환:
        절대 경로 (Path).
    """
    return PROJECT_ROOT / load_app_config().get("data_dir", "data")


def new_session_dir(kind: str) -> Path:
    """data/<kind>/<날짜_시간>/ 폴더를 만들고 경로를 돌려준다 (촬영 세션마다 새 폴더).

    인자:
        kind: 하위 폴더 종류 ('captures', 'synth' 등).

    반환:
        만든 폴더 경로.
    """
    d = data_dir() / kind / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_devices(args):
    """[devices] pylon 으로 네트워크/USB 카메라를 검색해 목록을 출력한다.

    인자:
        args: argparse 로 해석한 명령줄 인자 (--profile, --board, --fake, --out 등).
    """
    devs = list_devices()
    if not devs:
        print("카메라를 찾지 못했습니다. (전원, 케이블, NIC IP 대역, 방화벽을 확인하세요)")
    for d in devs:
        print(json.dumps(d, ensure_ascii=False))


def cmd_profile(args):
    """[profile] 활성 카메라 프로파일, 보드 사양, 근사 카메라 행렬을 출력한다.

    인자:
        args: argparse 로 해석한 명령줄 인자 (--profile, --board, --fake, --out 등).
    """
    p = load_profile(args.profile)
    b = load_board(args.board)
    print(f"[카메라 프로파일] {p.name}")
    print(json.dumps(p.to_dict(), ensure_ascii=False, indent=2))
    print(f"[보드] {b.name}: 내부 코너 {b.inner_cols}x{b.inner_rows}, 칸 {b.square_mm} mm")
    try:
        print("[근사 카메라 행렬]\n", np.round(p.approx_camera_matrix(), 1))
    except Exception as e:
        print("근사 카메라 행렬 계산 불가:", e)


def cmd_board_pdf(args):
    """[board-pdf] 보드 설정대로 A4 체커보드 PDF 를 만든다 (100% 로 인쇄해서 사용).

    인자:
        args: argparse 로 해석한 명령줄 인자 (--profile, --board, --fake, --out 등).
    """
    from calib.board_pdf import make_board_pdf
    b = load_board(args.board)
    out = Path(args.out or PROJECT_ROOT / f"board_{b.inner_cols}x{b.inner_rows}_{b.square_mm:g}mm_A4.pdf")
    make_board_pdf(b, out)
    print(f"저장: {out}\n※ 실제 크기(100%)로 인쇄한 뒤 칸 크기를 자로 측정해서 square_mm 에 입력하세요.")


def _open(args):
    """명령줄 옵션(--profile, --fake)에 맞는 카메라 객체를 만든다 (open 은 with 문에서).

    인자:
        args: argparse 로 해석한 명령줄 인자 (--profile, --board, --fake, --out 등).

    반환:
        Camera 또는 FakeCamera (아직 열리지 않음).
    """
    return open_camera(load_profile(args.profile), fake=args.fake)


def cmd_grab(args):
    """[grab] 한 장 촬영해서 PNG 로 저장하고 체커보드 검출 여부를 알려준다.

    인자:
        args: argparse 로 해석한 명령줄 인자 (--profile, --board, --fake, --out 등).
    """
    out = Path(args.out or new_session_dir("captures") / "grab.png")
    with _open(args) as cam:
        img = cam.grab()
        print("카메라:", cam.info())
    cv2.imwrite(str(out), img)
    det = detect_checkerboard(img, load_board(args.board))
    print(f"저장: {out} ({img.shape[1]}x{img.shape[0]}), 체커보드 {'검출' if det else '미검출'}")


def cmd_capture(args):
    """[capture] 미리보기 창을 띄우고 SPACE 를 누를 때마다 보드가 검출된 사진만 저장한다 (수동 촬영).

    인자:
        args: argparse 로 해석한 명령줄 인자 (--profile, --board, --fake, --out 등).
    """
    board = load_board(args.board)
    cfg = load_calibration_config()
    scale = cfg["detection"]["preview_scale"]
    out = Path(args.out) if args.out else new_session_dir("captures")
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    win = "capture (SPACE: save, Q: quit)"
    with _open(args) as cam:
        cam.start_stream()
        last_id = -1
        while True:
            fid, img = cam.latest_frame()
            if img is None or fid == last_id:
                if (cv2.waitKey(5) & 0xFF) in (ord("q"), 27):
                    break
                continue
            last_id = fid
            det = detect_checkerboard(img, board, scale=scale, accurate=False)
            vis = draw_detection(img, det)
            msg = f"saved {n}/{cfg['capture']['target_images']}  board: {'OK' if det else '-'}"
            cv2.putText(vis, msg, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5,
                        (0, 255, 0) if det else (0, 0, 255), 5)
            cv2.imshow(win, cv2.resize(vis, None, fx=0.4, fy=0.4))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                full = detect_checkerboard(img, board)
                if full is None:
                    print("체커보드가 완전히 검출되지 않아 저장하지 않았습니다.")
                    continue
                n += 1
                p = out / f"img_{n:03d}.png"
                cv2.imwrite(str(p), img)
                print(f"저장 {p.name}  선명도 {sharpness(img, full):.0f}")
        cam.stop_stream()
    cv2.destroyAllWindows()
    print(f"{n}장 저장: {out}")


def cmd_guided(args):
    """[guided] 가이드 화면(OpenCV 창)으로 자동 촬영 → 캘리브레이션 → 결과 저장까지 진행한다. --fake 면 가상의 손으로 시뮬레이션.

    인자:
        args: argparse 로 해석한 명령줄 인자 (--profile, --board, --fake, --distance, --out 등).
    """
    from app.guided import run_guided
    from calib.capture_policy import GuidedSession
    prof = load_profile(args.profile)
    board = load_board(args.board)
    cfg = load_calibration_config()
    out = Path(args.out) if args.out else new_session_dir("captures")
    if args.distance is not None:
        cfg.setdefault("guide", {})["working_distance_mm"] = float(args.distance)
    try:
        session = GuidedSession(prof, board, cfg, out)
    except ValueError as e:   # 작업 거리가 너무 가까워 가이드가 화면에 안 들어갈 때 등
        sys.exit(f"가이드를 만들 수 없습니다: {e}")
    if args.fake:
        from calib.simulate import SimulatedHand
        from core import FakeCamera
        prof.acquisition.frame_rate = 30.0   # 합성 렌더링 속도에 맞춤
        cam = FakeCamera(prof, board=board, pose_provider=SimulatedHand(session))
    else:
        cam = open_camera(prof)
    with cam:
        serial = cam.info().get("serial")
        res = run_guided(cam, session, data_dir() / "results", serial=serial,
                         meta={"profile": prof.to_dict(), "board": board.to_dict()})
    print(f"촬영 {session.n_captured}장: {out}")
    if res:
        print(f"결과 저장: {res}")


def cmd_synth(args):
    """알고 있는 K / 왜곡으로 합성 이미지를 만든다 (알고리즘 검증용).

    인자:
        args: argparse 로 해석한 명령줄 인자 (--profile, --board, --fake, --out 등).
    """
    from core.fake import random_pose, render_board_view
    prof = load_profile(args.profile)
    board = load_board(args.board)
    K = prof.approx_camera_matrix()
    K[0, 2] += 15
    K[1, 2] -= 10
    dist = np.array([-0.12, 0.08, 0.0005, -0.0003, 0.0])
    rng = np.random.default_rng(args.seed)
    out = Path(args.out) if args.out else new_session_dir("synth")
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.n):
        rvec, tvec = random_pose(board, K, prof.image_size, rng)
        img = render_board_view(board, K, rvec, tvec, prof.image_size, dist=dist, rng=rng)
        if i < args.outliers:  # 움직이면서 찍힌 rolling shutter 사진 흉내 (행마다 가로로 밀림)
            h, w = img.shape
            ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
            xs += 15.0 * np.sin(ys / h * np.pi)
            img = cv2.remap(img, xs, ys, cv2.INTER_LINEAR)
        cv2.imwrite(str(out / f"img_{i + 1:03d}.png"), img)
    (out / "ground_truth.json").write_text(json.dumps(
        {"camera_matrix": K.tolist(), "dist": dist.tolist(), "outliers": args.outliers}, indent=2))
    print(f"{args.n}장 생성: {out}")


def cmd_calibrate(args):
    """[calibrate] 폴더의 사진으로 캘리브레이션 + 이상치 제거를 하고 합격 판정 후 결과를 새 버전으로 저장한다.

    인자:
        args: argparse 로 해석한 명령줄 인자 (--profile, --board, --fake, --out 등).
    """
    prof = load_profile(args.profile)
    board = load_board(args.board)
    cfg = load_calibration_config()
    folder = Path(args.images)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
    if not files:
        sys.exit(f"이미지가 없습니다: {folder}")
    obj = board.object_points()
    obj_pts, img_pts, names, skipped = [], [], [], []
    size = None
    for p in files:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            skipped.append(p.name)
            continue
        if size is None:
            size = (img.shape[1], img.shape[0])
        elif size != (img.shape[1], img.shape[0]):
            sys.exit(f"이미지 크기가 다릅니다: {p.name}")
        det = detect_checkerboard(img, board, scale=0.5)
        if det is None:
            skipped.append(p.name)
            print(f"  미검출: {p.name}")
            continue
        obj_pts.append(obj)
        img_pts.append(det.corners)
        names.append(p.name)
    print(f"검출 {len(names)}/{len(files)}장")
    if len(names) < 3:
        sys.exit("보드가 검출된 사진이 3장 미만이라 캘리브레이션할 수 없습니다 (권장 15장 이상).")
    if len(names) < cfg["capture"]["min_images"]:
        print(f"  주의: 최소 장수({cfg['capture']['min_images']}장)보다 적어 결과가 불안정할 수 있습니다.")
    o, c = cfg["outlier"], cfg["coverage"]
    rep = calibrate_with_outlier_removal(
        obj_pts, img_pts, size, names, factor=o["factor"], min_error_px=o["min_error_px"],
        max_drop_fraction=o["max_drop_fraction"], max_iterations=o["max_iterations"],
        converge_px=o["converge_px"], min_images=min(cfg["capture"]["min_images"], len(names)),
        grid=(c["grid_cols"], c["grid_rows"]))
    res = rep.result
    acc = cfg["acceptance"]
    passed = res.rms <= acc["max_rms_px"] and rep.coverage >= c["min_coverage"]
    print(json.dumps(res.summary(), ensure_ascii=False, indent=2))
    for h in rep.history:
        print(f"  반복 {h['iteration']}: RMS {h['rms']:.4f} px ({h['n']}장)")
    for r in rep.removed:
        print(f"  제거: {r['name']} ({r['error_px']:.3f} px)")
    for r in rep.recapture:
        print(f"  재촬영 필요: {r['name']} ({r['error_px']:.3f} px, 빼면 커버리지가 비는 영역)")
    print(f"커버리지 {rep.coverage:.0%}, 판정: {'합격' if passed else '불합격'}")
    if args.no_save:
        return
    serial = args.serial or prof.camera.serial or "unknown"
    meta = {"profile": prof.to_dict(), "board": board.to_dict(), "source_images": str(folder),
            "skipped": skipped, "acceptance": acc, "passed": passed}
    out = save_result(res, data_dir() / "results", serial, meta=meta, extra_report=rep.to_dict())
    rejected = folder / "rejected"
    for r in rep.removed:
        rejected.mkdir(exist_ok=True)
        (folder / r["name"]).replace(rejected / r["name"])
    print(f"결과 저장: {out}")


def cmd_serve(args):
    """[serve] app.yaml 의 server 설정으로 웹 서버(FastAPI)를 실행한다.

    인자:
        args: argparse 로 해석한 명령줄 인자 (--profile, --board, --fake, --out 등).
    """
    from app.server import run
    srv = load_app_config().get("server") or {}
    run(host=args.host or srv.get("host", "0.0.0.0"), port=args.port or int(srv.get("port", 8000)),
        fake=args.fake, stream_width=int(srv.get("stream_width", 1100)),
        jpeg_quality=int(srv.get("jpeg_quality", 80)),
        auto_connect=bool(srv.get("auto_connect", True)) and not args.no_connect)


def cmd_user(args):
    """[user] 웹 로그인 사용자를 추가·삭제·조회한다 (data/users.json, 비밀번호는 해시만 저장).

    인자:
        args: argparse 로 해석한 명령줄 인자 (action, name, --role).

    사용 예:
        python -m app.cli user add kim --role worker
        python -m app.cli user list
        python -m app.cli user remove kim
    """
    import getpass
    from app.auth import AuthError, UserStore
    store = UserStore(data_dir() / "users.json")
    if args.action == "list":
        users = store.list()
        if not users:
            print("사용자가 없습니다.")
        for u in users:
            print(f"{u['name']}\t{u['role']}")
        return
    if not args.name:
        sys.exit("사용자 이름을 적어 주세요.")
    if args.action == "remove":
        print("삭제했습니다." if store.remove(args.name) else "그런 사용자가 없습니다.")
        return
    pw = getpass.getpass("비밀번호 (8자 이상): ")
    if pw != getpass.getpass("비밀번호 확인: "):
        sys.exit("두 비밀번호가 다릅니다.")
    try:
        store.add(args.name, pw, args.role)
    except AuthError as e:
        sys.exit(str(e))
    print(f"저장했습니다: {args.name} ({args.role}). 이미 있던 이름이면 비밀번호·역할을 바꿨습니다.")


def main(argv=None):
    """명령줄 인자를 해석해서 해당 cmd_* 함수를 실행한다 (프로그램 진입점).

    인자:
        argv: 명령줄 인자 목록. None 이면 sys.argv.

    사용 예:
        python -m app.cli serve --fake
        python -m app.cli calibrate --images data\\captures\\20261209_114525
    """
    ap = argparse.ArgumentParser(prog="basler_calib_auto")
    ap.add_argument("--profile", help="카메라 프로파일 이름 (기본: app.yaml 의 active_camera)")
    ap.add_argument("--board", help="보드 이름 (기본: app.yaml 의 active_board)")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("devices").set_defaults(fn=cmd_devices)
    sub.add_parser("profile").set_defaults(fn=cmd_profile)
    s = sub.add_parser("board-pdf"); s.add_argument("--out"); s.set_defaults(fn=cmd_board_pdf)
    for name, fn in (("grab", cmd_grab), ("capture", cmd_capture)):
        s = sub.add_parser(name)
        s.add_argument("--fake", action="store_true", help="카메라 없이 합성 이미지 사용")
        s.add_argument("--out")
        s.set_defaults(fn=fn)
    s = sub.add_parser("guided")
    s.add_argument("--fake", action="store_true", help="카메라 없이 가상의 손으로 시뮬레이션")
    s.add_argument("--distance", type=float, metavar="MM",
                   help="카메라~보드 작업 거리 (mm). 이 거리에 맞게 가이드 크기를 정한다 (기본: calibration.yaml)")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_guided)
    s = sub.add_parser("synth")
    s.add_argument("--n", type=int, default=25)
    s.add_argument("--outliers", type=int, default=2)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out")
    s.set_defaults(fn=cmd_synth)
    s = sub.add_parser("calibrate")
    s.add_argument("--images", required=True)
    s.add_argument("--serial", help="결과 폴더용 카메라 시리얼 (기본: 프로파일 값)")
    s.add_argument("--no-save", action="store_true")
    s.set_defaults(fn=cmd_calibrate)
    s = sub.add_parser("serve", help="웹 서버")
    s.add_argument("--fake", action="store_true", help="실제 카메라 검색 없이 임시 카메라 목록만 사용")
    s.add_argument("--host", help="기본: app.yaml server.host")
    s.add_argument("--port", type=int, help="기본: app.yaml server.port")
    s.add_argument("--no-connect", action="store_true", help="시작할 때 카메라에 자동 연결하지 않음")
    s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("user", help="웹 로그인 사용자 관리")
    s.add_argument("action", choices=["add", "list", "remove"])
    s.add_argument("name", nargs="?")
    s.add_argument("--role", default="worker", choices=["worker", "reviewer", "admin"],
                   help="worker=작업자, reviewer=검수자, admin=관리자")
    s.set_defaults(fn=cmd_user)
    from app.stereo_cli import add_stereo_commands
    add_stereo_commands(sub)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        args.fn(args)
    except CameraError as e:
        sys.exit(f"카메라 오류: {e}")


if __name__ == "__main__":
    main()
