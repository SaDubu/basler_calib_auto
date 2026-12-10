"""OpenCV 창에 한글을 그리기 위한 도우미.

cv2.putText 는 한글을 못 그리므로 Pillow + 한글 글꼴(맑은 고딕 등)을 쓴다.
Pillow 나 글꼴이 없으면 영어 문구로 대신 그린다.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

FONT_CANDIDATES = [
    "C:/Windows/Fonts/malgun.ttf",
    "C:/Windows/Fonts/malgunbd.ttf",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]

try:
    from PIL import Image, ImageDraw, ImageFont
    _FONT_PATH = next((p for p in FONT_CANDIDATES if Path(p).is_file()), None)
except ImportError:  # pragma: no cover
    Image = ImageDraw = ImageFont = None
    _FONT_PATH = None

KOREAN_OK = _FONT_PATH is not None
_font_cache: dict[int, object] = {}


def _font(size: int):
    """글자 크기별 한글 글꼴 객체를 만들어 캐시해 둔다.

    인자:
        size: 글자 크기 (px).

    반환:
        Pillow 글꼴 객체.
    """
    if size not in _font_cache:
        _font_cache[size] = ImageFont.truetype(_FONT_PATH, size)
    return _font_cache[size]


def draw_texts(img: np.ndarray, items: list[tuple[str, str, tuple[int, int], tuple[int, int, int], int]]) -> np.ndarray:
    """items: (한글, 영어, (x, y), BGR 색, 글자 크기 px). 한 번에 그려서 변환 비용을 줄인다.

    인자:
        img: 그릴 BGR 이미지.
        items: (한국어, 영어, (x, y) 왼쪽 위 px, (B, G, R) 색, 글자 크기 px) 튜플 목록.

    반환:
        글자를 그린 BGR 이미지 (새 배열일 수 있음).
    """
    if not items:
        return img
    if KOREAN_OK:
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for ko, _en, (x, y), (b, g, r), size in items:
            d.text((x, y), ko, font=_font(size), fill=(r, g, b), stroke_width=2,
                   stroke_fill=(0, 0, 0))
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    for _ko, en, (x, y), color, size in items:
        scale = size / 30.0
        cv2.putText(img, en, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, en, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return img
