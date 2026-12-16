"""가이드 기반 자동 촬영 화면 (OpenCV 창).

    python -m app.cli guided            # 실제 카메라
    python -m app.cli guided --fake     # 카메라 없이 시뮬레이션

화면:
  주황 점선  : 다음에 보드를 놓을 위치/기울기 (기울임 목표는 사다리꼴)
  청록 실선  : 지금 검출된 보드
  주황 화살표: 보드를 옮길 방향 (보드 중심 -> 목표 중심)
  빨간 모서리: 카메라에서 멀어지게 뒤로 밀 모서리 (초록은 앞으로)
  왼쪽 위    : 상태(위치/기울기/수평/정지/선명) + 짧은 안내 한 줄
  왼쪽 위 원 : 기울기 게이지 (청록 점을 주황 원 안으로)
  오른쪽 아래: 진행 상황 (3x3 위치마다 가운데=정면, 상하좌우=기울임)
키:
  S: 현재 목표 건너뛰기   SPACE: 지금 강제로 촬영   C: 지금 캘리브레이션   Q/ESC: 종료
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from calib import save_result
from calib.capture_policy import FrameState, GuidedSession
from calib.guide import POSE_LABEL_EN
from .ui_text import draw_texts

log = logging.getLogger(__name__)

ORANGE = (0, 165, 255)
TEAL = (200, 200, 0)
GREEN = (80, 220, 80)
RED = (60, 60, 230)
GRAY = (120, 120, 120)
WHITE = (240, 240, 240)

# 진행 지도에서 포즈별 칸 위치 (3x3 소격자 안)
POSE_CELL = {"front": (1, 1), "left_far": (0, 1), "right_far": (2, 1),
             "top_far": (1, 0), "bottom_far": (1, 2)}


def _dashed_poly(img, pts, color, thick=2, dash=14):
    """다각형(가이드 목표 윤곽)을 점선으로 그린다.

    인자:
        img: 그릴 BGR 이미지 (직접 수정).
        pts: 꼭짓점 좌표 (N, 2) px.
        color: 선 색 (B, G, R).
        thick: 선 두께 (px).
        dash: 점선 한 칸 길이 (px).
    """
    pts = pts.reshape(-1, 2)
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        L = float(np.linalg.norm(b - a))
        n = max(int(L / dash), 1)
        for k in range(0, n, 2):
            p = a + (b - a) * (k / n)
            q = a + (b - a) * (min(k + 1, n) / n)
            cv2.line(img, tuple(int(v) for v in p), tuple(int(v) for v in q), color, thick, cv2.LINE_AA)


def _arrow(img, a, b, color, thick=3, tip=0.25):
    """검은 테두리가 있는 화살표를 그린다 (배경과 상관없이 잘 보이게). 너무 짧으면 그리지 않는다.

    인자:
        img: 그릴 BGR 이미지 (직접 수정).
        a: 시작점 (x, y).
        b: 끝점 (x, y).
        color: 선 색 (B, G, R).
        thick: 선 두께 (px).
        tip: 화살촉 길이 비율 (화살표 길이 대비).
    """
    a = tuple(int(v) for v in a)
    b = tuple(int(v) for v in b)
    if np.hypot(b[0] - a[0], b[1] - a[1]) < 8:
        return
    cv2.arrowedLine(img, a, b, (0, 0, 0), thick + 3, cv2.LINE_AA, tipLength=tip)
    cv2.arrowedLine(img, a, b, color, thick, cv2.LINE_AA, tipLength=tip)


def flip_hint_arrows(text: str) -> str:
    """안내 문구의 좌우 화살표(←→)를 서로 바꾼다. 좌우 반전 화면에서 안내 방향이 보이는 대로 맞게 한다.

    인자:
        text: 안내 문구.

    반환:
        ← 와 → 를 맞바꾼 문구.
    """
    return text.translate(str.maketrans("←→", "→←"))


def _tilt_gauge(img, center, radius, now, goal, texts, mirror=False):
    """수평계 모양 기울기 게이지. 점이 있는 쪽 = 뒤로 가 있는(가야 할) 모서리.

    가로: 왼쪽 = 왼쪽 모서리가 뒤로, 세로: 아래 = 아래 모서리가 뒤로. 바깥 원 = 45°.

    인자:
        img: 그릴 BGR 이미지 (직접 수정).
        center: 게이지 중심 (x, y) px.
        radius: 게이지 반지름 (px) = 45°.
        now: 현재 (yaw, pitch)°, 없으면 None.
        goal: 목표 (yaw, pitch)°, 없으면 None.
        texts: 나중에 한꺼번에 그릴 글자 목록 (여기에 추가한다).
        mirror: True 면 좌우 반전 화면에 맞춰 가로 방향을 뒤집는다.
    """
    cx, cy = center
    cv2.circle(img, center, radius + 6, (30, 30, 30), -1, cv2.LINE_AA)
    for deg in (15, 30, 45):
        cv2.circle(img, center, int(radius * deg / 45), (90, 90, 90), 1, cv2.LINE_AA)
    cv2.line(img, (cx - radius, cy), (cx + radius, cy), (90, 90, 90), 1)
    cv2.line(img, (cx, cy - radius), (cx, cy + radius), (90, 90, 90), 1)

    def to_px(yp):
        """(yaw, pitch) 각도를 게이지 원 안의 화면 좌표로 바꾼다 (바깥 원 = 45°).

        인자:
            yp: (yaw, pitch)°.

        반환:
            (x, y) px.
        """
        yaw, pitch = yp
        x = np.clip(-yaw / 45.0, -1.1, 1.1) * radius * (-1 if mirror else 1)
        y = np.clip(pitch / 45.0, -1.1, 1.1) * radius
        return int(cx + x), int(cy + y)
    if goal is not None:
        g = to_px(goal)
        cv2.circle(img, g, int(radius * 10 / 45), ORANGE, 2, cv2.LINE_AA)   # 허용 범위(±10°)
    if now is not None:
        n = to_px(now)
        if goal is not None:
            _arrow(img, n, to_px(goal), WHITE, 2, 0.3)
        cv2.circle(img, n, 7, TEAL, -1, cv2.LINE_AA)
    texts.append(("기울기", "Tilt", (cx - 22, cy + radius + 4), WHITE, 14))


def render(frame: np.ndarray, st: FrameState, session: GuidedSession, scale: float,
           banner: tuple[str, str] | None = None, show_keys: bool = True,
           compact: bool = False, mirror: bool = False) -> np.ndarray:
    """한 프레임의 판정 결과(FrameState)를 영상 위에 그린다: 가이드 점선, 검출 보드, 이동/기울임 화살표,
    상태 칩, 안내 문구, 기울기 게이지, 진행 지도. OpenCV 창과 웹 화면이 같은 함수를 쓴다.
    show_keys=False 면 키보드 안내 줄을 빼고 그린다 (웹용).

    인자:
        frame: 카메라 원본 프레임 (흑백 (H,W) 또는 컬러 (H,W,3) BGR uint8, 크기 = 센서 해상도).
        st: 이 프레임의 판정 결과.
        session: 진행 지도·장수를 그리기 위한 세션.
        scale: 원본 대비 화면 배율 (예: 1100 / 2592).
        banner: 화면 아래에 띄울 (한국어, 영어) 문구. None 이면 없음.
        show_keys: False 면 키보드 안내 줄을 생략 (웹).
        compact: 스테레오 웹의 좁은 영상에 맞춰 상태 표시를 줄인다.
        mirror: True 면 영상과 가이드 그림·게이지를 좌우 반전해 거울처럼 보여준다 (글자와 저장 이미지는 그대로).

    반환:
        화면용 BGR 이미지 (가로 = 원본 x scale).

    사용 예:
        st = session.feed(frame)
        vis = render(frame, st, session, 1100 / frame.shape[1])
    """
    vis = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR) if vis.ndim == 2 else vis
    H, W = vis.shape[:2]
    t = st.target  # 이 프레임을 판정한 목표 (촬영 직후에도 화면이 튀지 않게)
    cue = st.cues
    texts = []

    # 목표(주황 점선)와 현재 보드
    if t is not None:
        _dashed_poly(vis, t.outline * scale, ORANGE, 3)
    if st.detection is not None:
        cv2.polylines(vis, [(st.detection.outline * scale).astype(np.int32)], True,
                      GREEN if st.all_ok else TEAL, 3, cv2.LINE_AA)
    # 이동: 각 코너에서 목표 코너로 화살표
    if cue.corner_pairs:
        ca = np.mean([a for a, _ in cue.corner_pairs], axis=0) * scale
        cb = np.mean([b for _, b in cue.corner_pairs], axis=0) * scale
        _arrow(vis, ca, cb, ORANGE, 7, 0.18)   # 보드 중심 -> 목표 중심 굵은 화살표
    # 기울이기: 뒤로 밀 모서리는 빨강, 반대쪽은 초록
    if cue.push_edge and cue.edges:
        opposite = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}
        pa, pb = (np.array(p) * scale for p in cue.edges[cue.push_edge])
        qa, qb = (np.array(p) * scale for p in cue.edges[opposite[cue.push_edge]])
        cv2.line(vis, tuple(pa.astype(int)), tuple(pb.astype(int)), RED, 9, cv2.LINE_AA)
        cv2.line(vis, tuple(qa.astype(int)), tuple(qb.astype(int)), GREEN, 5, cv2.LINE_AA)
        center = (pa + pb + qa + qb) / 4
        for k in (0.3, 0.7):  # 빨간 모서리에서 보드 안쪽으로 '밀기' 화살표
            p = pa + (pb - pa) * k
            _arrow(vis, p, p + (center - p) * 0.35, RED, 4, 0.35)
        mp, mq = (pa + pb) / 2, (qa + qb) / 2
        off_p = (mp - center) / (np.linalg.norm(mp - center) + 1e-6) * 30
        off_q = (mq - center) / (np.linalg.norm(mq - center) + 1e-6) * 30
        texts.append(("뒤로", "back", tuple((mp + off_p - [20, 12]).astype(int)), RED, 22))
        texts.append(("앞으로", "front", tuple((mq + off_q - [30, 12]).astype(int)), GREEN, 22))
    if st.all_ok:
        cv2.rectangle(vis, (0, 0), (W - 1, H - 1), GREEN, 8)
    if mirror:
        # 그림(영상+가이드)만 뒤집고, 글자는 아래에서 읽히는 모양으로 새로 그린다.
        vis = np.ascontiguousarray(vis[:, ::-1])
        # 뒤로/앞으로 글자는 모서리 옆에 붙어 있으므로 뒤집힌 위치로 옮긴다 (글자 중심 기준).
        for i, (ko_t, en_t, (tx, ty), col, size) in enumerate(texts):
            half = 20 if ko_t == "뒤로" else 30
            texts[i] = (ko_t, en_t, (W - tx - 2 * half, ty), col, size)

    if compact:
        # 좌우 판정과 자세 안내는 웹 옆 패널에서 볼 수 있다.
        if W >= 250:
            _tilt_gauge(vis, (W - 45, 48), 30, cue.tilt_now, cue.tilt_goal, texts, mirror)
    else:
        # 왼쪽 위: 목표, 장수, 상태 칩, 짧은 안내 한 줄
        ov = vis.copy()
        cv2.rectangle(ov, (0, 0), (600, 150), (0, 0, 0), -1)
        vis = cv2.addWeighted(ov, 0.55, vis, 0.45, 0)
        # 목표 설명 문구는 넣지 않는다 (주황 점선과 화살표로 충분)
        done_ko = "" if t else " · 모든 목표 완료"
        done_en = "" if t else " | all targets done"
        texts.append((f"촬영 {session.n_captured} / {session.target_images}장{done_ko}",
                      f"Captured {session.n_captured}/{session.target_images}{done_en}", (12, 22), WHITE, 18))
        x = 12
        for name_ko, name_en, c in (("위치", "Pos", st.iou), ("기울기", "Tilt", st.tilt),
                                    ("수평", "Level", st.roll), ("정지", "Still", st.still),
                                    ("선명", "Sharp", st.sharp)):
            texts.append((f"{'●' if c.ok else '○'}{name_ko}", f"{'*' if c.ok else '-'}{name_en}",
                           (x, 62), GREEN if c.ok else (150, 150, 150), 17))
            x += 88
        hints, hints_en = list(st.hints), list(st.hints_en)
        if mirror:   # 화면이 뒤집혀 있으면 ←→ 안내도 보이는 방향으로
            hints, hints_en = [flip_hint_arrows(h) for h in hints], [flip_hint_arrows(h) for h in hints_en]
        if hints:
            texts.append((hints[0], hints_en[0], (12, 88), WHITE, 28))
        if len(hints) > 1:
            texts.append(("· " + " · ".join(hints[1:]), "· " + " · ".join(hints_en[1:]),
                          (12, 128), WHITE, 16))

        # 오른쪽 위: 기울기 게이지
        _tilt_gauge(vis, (530, 66), 50, cue.tilt_now, cue.tilt_goal, texts, mirror)

    # 오른쪽 아래: 진행 지도
    g = session.gcfg
    cell, gap = (max(5, min(11, W // 48)), 5) if compact else (20, 12)
    gw = g["grid_cols"] * 3 * cell + (g["grid_cols"] - 1) * gap
    gh = g["grid_rows"] * 3 * cell + (g["grid_rows"] - 1) * gap
    x0, y0 = W - gw - 12, H - gh - 12
    cv2.rectangle(vis, (x0 - 6, y0 - 6), (x0 + gw + 6, y0 + gh + 6), (0, 0, 0), -1)
    for tg in session.targets:
        sx, sy = POSE_CELL[tg.pose]
        cx = x0 + (tg.pos[0] * 3 + sx) * cell + tg.pos[0] * gap
        cy = y0 + (tg.pos[1] * 3 + sy) * cell + tg.pos[1] * gap
        color = (GREEN if tg.done else RED if tg.recapture else GRAY if tg.skipped
                 else ORANGE if session.current is not None and tg.id == session.current.id
                 else (70, 70, 70))
        cv2.rectangle(vis, (cx + 2, cy + 2), (cx + cell - 2, cy + cell - 2), color, -1)

    if banner:
        texts.append((banner[0], banner[1], (12, H - 70), GREEN, 24))
    if show_keys:
        texts.append(("S 건너뛰기 · SPACE 강제 촬영 · C 캘리브레이션 · Q 종료",
                      "S skip | SPACE force | C calibrate | Q quit", (12, H - 32), WHITE, 16))
    return draw_texts(vis, texts)


def run_guided(cam, session: GuidedSession, results_root: Path, display_width: int = 1100,
               serial: str | None = None, meta: dict | None = None) -> Path | None:
    """창을 띄워 가이드 촬영을 진행한다. 결과 폴더 경로(또는 None)를 반환.

    인자:
        cam: 열린 카메라 (Camera 또는 FakeCamera).
        session: 가이드 촬영 세션 (GuidedSession).
        results_root: 결과 최상위 폴더 (보통 data/results).
        display_width: 창 가로 크기 (px).
        serial: 결과 폴더 이름으로 쓸 시리얼.
        meta: 결과에 함께 기록할 정보 (프로파일, 보드, 카메라 설정 등).

    반환:
        저장한 결과 폴더, 저장하지 않았으면 None.
    """
    win = "basler_calib_auto - guided capture"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    scale = display_width / session.image_size[0]
    banner: tuple[str, str] | None = None
    banner_until = 0.0
    result_path = None
    last_id = -1
    cam.start_stream()
    try:
        while True:
            fid, frame = cam.latest_frame()
            if frame is None or fid == last_id:
                key = cv2.waitKey(5) & 0xFF
                if key in (ord("q"), 27):
                    break
                continue
            last_id = fid
            st = session.feed(frame)
            now = time.monotonic()
            if st.captured:
                banner, banner_until = (f"촬영 완료: {st.captured}", f"Captured: {st.captured}"), now + 1.5
            do_cal = False
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                session.skip()
            elif key == ord(" "):
                name = session.capture(frame)
                banner = (f"강제 촬영: {name}", f"Forced: {name}") if name else \
                    ("보드가 완전히 검출되지 않아 저장하지 않았습니다", "Board not fully detected")
                banner_until = now + 1.5
            elif key == ord("c"):
                do_cal = True
            if session.should_auto_calibrate():
                do_cal = True
            if do_cal:
                if not session.can_calibrate:
                    banner = (f"최소 {session.min_images}장이 필요합니다", f"Need {session.min_images} images")
                else:
                    session.mark_auto_calibrated()
                    rep = session.calibrate()
                    r = rep.result
                    log.info("캘리브레이션 RMS %.4f px, 제거 %d, 재촬영 %d", r.rms, len(rep.removed),
                             len(rep.recapture))
                    if rep.recapture:
                        banner = (f"RMS {r.rms:.3f}px · 재촬영 {len(rep.recapture)}개 필요 (빨간 칸)",
                                  f"RMS {r.rms:.3f}px, recapture {len(rep.recapture)}")
                    else:
                        result_path = save_result(
                            r, results_root, serial or "unknown",
                            meta={**(meta or {}), "session_dir": str(session.out_dir)},
                            extra_report=rep.to_dict())
                        banner = (f"완료! RMS {r.rms:.3f}px · 제거 {len(rep.removed)}장 · 저장됨",
                                  f"Done. RMS {r.rms:.3f}px, removed {len(rep.removed)}, saved")
                    banner_until = now + 3600
            vis = render(frame, st, session, scale, banner if now < banner_until else None)
            cv2.imshow(win, vis)
    finally:
        cam.stop_stream()
        cv2.destroyAllWindows()
    return result_path
