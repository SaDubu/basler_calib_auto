"""멀티 뷰 화면: 카메라 여러 대의 영상을 1 / 2 / 4 / 6 / 8 칸 격자로 한 장에 합친다.

카메라 수보다 크거나 같은 가장 작은 칸 수를 쓴다 (예: 3대 → 4칸, 5대 → 6칸, 7대 → 8칸).
한 장으로 합쳐 하나의 MJPEG 스트림으로 보내므로, 브라우저 연결 수 제한(주소 하나당 약 6개)에 걸리지 않고
JPEG 인코딩도 한 번만 한다. 새 프레임이 온 칸만 다시 축소한다.

    comp = GridComposer(width=1600)
    vis = comp.compose(frames, labels)          # frames: [(프레임 번호, 이미지)], labels: [TileLabel]
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .ui_text import draw_texts

# 칸 수 → (가로 칸, 세로 칸)
GRID_LAYOUTS: dict[int, tuple[int, int]] = {1: (1, 1), 2: (2, 1), 4: (2, 2), 6: (3, 2), 8: (4, 2)}
GRID_SIZES = tuple(sorted(GRID_LAYOUTS))  # (1, 2, 4, 6, 8)
TILE_ASPECT = 4 / 3  # 칸 하나의 가로:세로 (영상 비율이 달라도 칸 안에 비율을 지켜 넣는다)
GAP = 4  # 칸 사이 간격 (px)

GREEN = (90, 200, 90)  # 정상 표시 색 (BGR)
RED = (80, 80, 230)  # 오류 표시 색 (BGR)
GRAY = (170, 170, 170)  # 보조 글자 색 (BGR)


def grid_cells(n: int) -> int:
    """카메라 n 대를 담을 칸 수 (1 / 2 / 4 / 6 / 8 중 n 이상인 가장 작은 값).

    인자:
        n: 카메라 수 (1 ~ 8).

    반환:
        칸 수.

    예외:
        ValueError: n 이 1 보다 작거나 8 보다 클 때.

    사용 예:
        grid_cells(3)   # 4
    """
    for size in GRID_SIZES:
        if n <= size:
            if n < 1:
                raise ValueError("카메라 수는 1 이상이어야 합니다.")
            return size
    raise ValueError(f"카메라는 최대 {GRID_SIZES[-1]}대까지입니다 (요청: {n}).")


def grid_layout(cells: int) -> tuple[int, int]:
    """칸 수 → (가로 칸 수, 세로 칸 수).

    인자:
        cells: 칸 수 (1 / 2 / 4 / 6 / 8).

    반환:
        (cols, rows).

    예외:
        ValueError: 지원하지 않는 칸 수.
    """
    if cells not in GRID_LAYOUTS:
        raise ValueError(f"칸 수는 {GRID_SIZES} 중 하나여야 합니다 (요청: {cells}).")
    return GRID_LAYOUTS[cells]


@dataclass
class TileLabel:
    """칸 하나에 겹쳐 그릴 글자."""
    title: str  # 위 왼쪽 제목 (예: '1 · 연습용 카메라 · FAKE-0001')
    detail: str = ""  # 아래 왼쪽 보조 정보 (예: '9.8 fps · 2592x2048')
    error: str | None = None  # 오류 문구 (있으면 칸을 어둡게 하고 빨간 글자)
    selected: bool = False  # 화면에서 고른 칸이면 테두리 강조


class GridComposer:
    """칸별 축소 영상을 캐시해 두고 격자 한 장으로 합친다."""

    def __init__(self, width: int = 1600):
        """출력 가로 크기를 정한다.

        인자:
            width: 합친 화면의 가로 크기 (px).
        """
        self.width = int(width)  # 출력 가로 크기 (px)
        self._cache: dict[int, tuple[int, tuple[int, int], np.ndarray]] = {}  # 칸 → (프레임 번호, 칸 크기, 축소 영상)

    def cell_size(self, cells: int) -> tuple[int, int]:
        """칸 하나의 크기.

        인자:
            cells: 칸 수.

        반환:
            (가로, 세로) px.
        """
        cols, _ = grid_layout(cells)
        cw = (self.width - GAP * (cols - 1)) // cols
        return cw, int(round(cw / TILE_ASPECT))

    def canvas_size(self, cells: int) -> tuple[int, int]:
        """합친 화면 크기.

        인자:
            cells: 칸 수.

        반환:
            (가로, 세로) px.
        """
        cols, rows = grid_layout(cells)
        cw, ch = self.cell_size(cells)
        return cw * cols + GAP * (cols - 1), ch * rows + GAP * (rows - 1)

    def _fit(self, index: int, fid: int, img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """영상을 칸 크기에 비율을 지켜 축소한다. 같은 프레임 번호·크기면 캐시를 쓴다.

        인자:
            index: 칸(카메라) 번호 (캐시 키).
            fid: 프레임 번호.
            img: 원본 영상 (흑백 또는 BGR).
            size: 칸 크기 (가로, 세로).

        반환:
            칸 크기의 BGR 영상 (남는 곳은 검정).
        """
        hit = self._cache.get(index)
        if hit is not None and hit[0] == fid and hit[1] == size:
            return hit[2]
        cw, ch = size
        h, w = img.shape[:2]
        s = min(cw / w, ch / h)
        tw, th = max(1, int(w * s)), max(1, int(h * s))
        small = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        if small.ndim == 2:
            small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        tile = np.zeros((ch, cw, 3), np.uint8)
        x0, y0 = (cw - tw) // 2, (ch - th) // 2
        tile[y0:y0 + th, x0:x0 + tw] = small
        self._cache[index] = (fid, size, tile)
        return tile

    def forget(self) -> None:
        """칸 캐시를 비운다 (카메라 구성이 바뀔 때)."""
        self._cache.clear()

    def compose(self, frames: list[tuple[int, np.ndarray | None]], labels: list[TileLabel],
                cells: int | None = None, order: list[int] | None = None) -> np.ndarray:
        """칸별 영상을 격자 한 장으로 합치고 글자를 겹친다.

        인자:
            frames: 카메라 순서대로 (프레임 번호, 이미지 또는 None).
            labels: 카메라 순서대로 칸 글자.
            cells: 칸 수 (None 이면 카메라 수로 자동: grid_cells).
            order: 칸에 넣을 카메라 번호 순서 (None 이면 0, 1, 2 ...). 한 대만 크게 볼 때 [i] 를 준다.

        반환:
            합친 BGR 영상.
        """
        order = list(range(len(frames))) if order is None else list(order)
        cells = cells or grid_cells(max(1, len(order)))
        cols, _ = grid_layout(cells)
        cw, ch = self.cell_size(cells)
        W, H = self.canvas_size(cells)
        canvas = np.full((H, W, 3), 18, np.uint8)
        texts = []
        for pos in range(cells):
            x, y = (pos % cols) * (cw + GAP), (pos // cols) * (ch + GAP)
            if pos >= len(order):   # 빈 칸
                cv2.rectangle(canvas, (x, y), (x + cw - 1, y + ch - 1), (45, 45, 45), 1)
                texts.append(("빈 칸", "Empty", (x + 10, y + 8), (110, 110, 110), 16))
                continue
            idx = order[pos]
            fid, img = frames[idx]
            lab = labels[idx]
            if img is not None and lab.error is None:
                canvas[y:y + ch, x:x + cw] = self._fit(idx, fid, img, (cw, ch))
            else:
                canvas[y:y + ch, x:x + cw] = 32
            color = (240, 170, 50) if lab.selected else (RED if lab.error else (60, 60, 60))
            cv2.rectangle(canvas, (x, y), (x + cw - 1, y + ch - 1), color, 2 if lab.selected else 1)
            size = 18 if cw >= 500 else 14
            texts.append((lab.title, lab.title, (x + 8, y + 6), (255, 255, 255), size))
            if lab.error:
                msg = lab.error[:60]
                texts.append((msg, msg, (x + 8, y + ch // 2 - size), RED, size))
            elif img is None:
                texts.append(("영상 기다리는 중…", "Waiting for frames", (x + 8, y + ch // 2 - size), GRAY, size))
            if lab.detail:
                texts.append((lab.detail, lab.detail, (x + 8, y + ch - size - 10), GREEN, size - 2))
        return draw_texts(canvas, texts)
