"""모노 탭 화면 그리기 (CalibService 에서 떼어 낸 부분). 상태가 없는 함수만 있고, 필요한 값은 모두 인자로 받는다.

촬영 중 가이드 화면은 app.guided.render 가 그리고, 여기서는 그 밖의 세 화면을 그린다:
세션이 없을 때의 미리보기, 계산이 끝났을 때의 결과 상자, 카메라가 없을 때의 안내.

    vis = draw_preview(frame, board, width=1100, preview_scale=0.3)
    vis = draw_done_panel(vis, last_calibration)
"""
from __future__ import annotations

import cv2
import numpy as np

from calib.patterns import detect_checkerboard
from core import BoardSpec
from .guided import GREEN, TEAL
from .ui_text import draw_texts


def draw_preview(frame: np.ndarray, board: BoardSpec, width: int, preview_scale: float,
                 banner: tuple[str, str] | None = None, mirror: bool = False) -> np.ndarray:
    """세션이 없을 때: 검출된 보드만 표시.

    인자:
        frame: 카메라 원본 프레임 (흑백 (H,W) 또는 컬러 (H,W,3) BGR uint8, 크기 = 센서 해상도).
        board: 찾을 체커보드 사양.
        width: 화면용 이미지 가로 크기 (px).
        preview_scale: 보드 검출용 축소 비율 (calibration.yaml 의 detection.preview_scale).
        banner: 화면 아래에 띄울 (한국어, 영어) 문구. None 이면 없음.
        mirror: True 면 좌우 반전해서 보여 준다 (글자는 뒤집지 않는다).

    반환:
        화면용 BGR 이미지.
    """
    scale = width / frame.shape[1]
    vis = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR) if vis.ndim == 2 else vis
    det = detect_checkerboard(frame, board, scale=min(1.0, max(preview_scale, 800 / frame.shape[1])),
                              accurate=False)
    texts = []
    if det is not None:
        cv2.polylines(vis, [(det.outline * scale).astype(np.int32)], True, TEAL, 3, cv2.LINE_AA)
        texts.append(("보드 검출됨", "Board detected", (12, 12), GREEN, 20))
    else:
        texts.append(("보드 없음", "No board", (12, 12), (150, 150, 150), 20))
    if mirror:   # 윤곽선까지 그린 뒤 뒤집고, 글자는 그 위에 새로 그린다
        vis = np.ascontiguousarray(vis[:, ::-1])
    if banner:
        texts.append((banner[0], banner[1], (12, vis.shape[0] - 50), GREEN, 24))
    return draw_texts(vis, texts)


def draw_done_panel(vis: np.ndarray, cal: dict) -> np.ndarray:
    """캘리브레이션이 끝났을 때 영상 가운데에 결과 요약 상자를 그린다 (다음 세션을 시작할 때까지).

    인자:
        vis: 화면용 BGR 이미지 (축소된 크기).
        cal: last_calibration dict (rms, coverage, n_images, passed, saved).

    반환:
        상자를 그린 BGR 이미지.
    """
    H, W = vis.shape[:2]
    bw, bh = min(620, W - 40), 150
    x0, y0 = (W - bw) // 2, (H - bh) // 2
    ov = vis.copy()
    cv2.rectangle(ov, (x0, y0), (x0 + bw, y0 + bh), (20, 20, 20), -1)
    vis = cv2.addWeighted(ov, 0.8, vis, 0.2, 0)
    color = GREEN if cal.get("passed") else (80, 80, 230)
    cv2.rectangle(vis, (x0, y0), (x0 + bw, y0 + bh), color, 3)
    ok_ko = "합격" if cal.get("passed") else "불합격"
    saved = cal.get("saved") or {}
    return draw_texts(vis, [
        (f"캘리브레이션 완료 · {ok_ko}", f"Calibration done: {'PASS' if cal.get('passed') else 'FAIL'}",
         (x0 + 24, y0 + 18), color, 30),
        (f"RMS {cal.get('rms', 0):.3f} px · 사진 {cal.get('n_images')}장 · 커버리지 {cal.get('coverage', 0):.0%}",
         f"RMS {cal.get('rms', 0):.3f}px, {cal.get('n_images')} images", (x0 + 24, y0 + 66), (240, 240, 240), 22),
        (f"저장: {saved.get('serial', '')}/{saved.get('version', '')} · 결과 탭에서 자세히 보기",
         "Saved. See the Results tab.", (x0 + 24, y0 + 106), (200, 200, 200), 18),
    ])


def draw_no_camera(size: tuple[int, int], error: str | None) -> np.ndarray:
    """카메라가 없을 때 보여줄 안내 화면.

    인자:
        size: 화면용 이미지 (가로, 세로) px.
        error: 연결 실패·끊김 이유. None 이면 카메라를 고르라는 안내를 쓴다.

    반환:
        BGR 안내 이미지.
    """
    w, h = size
    vis = np.full((h, w, 3), 40, np.uint8)
    msg = error or "오른쪽 '카메라' 에서 카메라를 선택하고 연결하세요."
    title = "카메라에 연결하지 못했습니다" if error else "카메라가 연결되어 있지 않습니다"
    return draw_texts(vis, [(title, "Camera not connected", (20, 20),
                             (80, 80, 230), 26),
                            (msg[:90], msg[:90], (20, 64), (200, 200, 200), 16)])
