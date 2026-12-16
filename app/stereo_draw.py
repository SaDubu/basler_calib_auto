"""CLI와 웹에서 스테레오 영상을 왼쪽·오른쪽 순서로 그린다."""
import cv2
import numpy as np

from .guided import render
from .ui_text import draw_texts


def side_by_side(left: np.ndarray, right: np.ndarray, width: int) -> np.ndarray:
    """흑백 또는 컬러인 두 영상을 같은 높이로 축소해 나란히 붙인다."""
    height = max(1, round(left.shape[0] * (width // 2) / left.shape[1]))
    frames = []
    for frame, w in ((left, width // 2), (right, width - width // 2)):
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        frames.append(cv2.resize(frame, (w, height), interpolation=cv2.INTER_AREA))
    return np.hstack(frames)


def stereo_render(pair, state, session, width: int, banner=None, show_keys: bool = False) -> np.ndarray:
    """두 화면에 각각 가이드를 그리고, 공통 안내와 선택적 키 안내를 겹친다."""
    if state is None:
        vis = side_by_side(pair.left, pair.right, width)
    else:
        scale = width / 2 / session.image_size[0]
        left = render(pair.left, state.left, session.view_session("left"), scale, banner,
                      show_keys=False, compact=not show_keys)
        right = render(pair.right, state.right, session.view_session("right"), scale, None,
                       show_keys=False, compact=not show_keys)
        vis = np.hstack((left, right))
        if vis.shape[1] != width:
            vis = cv2.resize(vis, (width, vis.shape[0]), interpolation=cv2.INTER_LINEAR)
    texts = []
    if show_keys:
        texts.append(("S 건너뛰기 · SPACE 강제 촬영 · C 계산 · Q 종료", "S skip | SPACE force | C calibrate | Q quit",
                      (12, vis.shape[0] - 32), (255, 255, 255), 16))
    if state is not None and state.hints:
        texts.append((state.hints[0], state.hints_en[0],
                      (12, vis.shape[0] - 64), (80, 80, 255), 22))
    if banner and state is None:
        texts.append((*banner, (12, 12), (255, 255, 255), 21))
    return draw_texts(vis, texts) if texts else vis


def alignment_preview(pair, maps: tuple, width: int) -> np.ndarray:
    """저장한 보정 맵을 적용한 뒤 양쪽을 가로지르는 수평선을 표시한다."""
    left = cv2.remap(pair.left, *maps[0], cv2.INTER_LINEAR)
    right = cv2.remap(pair.right, *maps[1], cv2.INTER_LINEAR)
    vis = side_by_side(left, right, width)
    for i in range(1, 8):
        y = vis.shape[0] * i // 8
        cv2.line(vis, (0, y), (vis.shape[1] - 1, y), (80, 210, 100), 1, cv2.LINE_AA)
    return vis
