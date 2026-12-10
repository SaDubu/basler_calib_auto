"""A4 인쇄용 체커보드 PDF 생성 (외부 라이브러리 없이 벡터 PDF 직접 작성).

인쇄할 때는 반드시 "실제 크기(100%)" 로 인쇄하고, 인쇄 후 칸 크기를 자로 측정해서
config/boards/*.yaml 의 square_mm 에 넣는다.
"""
from __future__ import annotations

from pathlib import Path

from core.profile import BoardSpec

MM = 72.0 / 25.4  # PDF 단위(pt) / mm
A4_MM = (297.0, 210.0)  # 가로 방향


def make_board_pdf(board: BoardSpec, out: str | Path, page_mm: tuple[float, float] = A4_MM) -> Path:
    """보드 사양(내부 코너 수, 칸 크기)대로 실제 크기 체커보드를 A4 PDF 로 만든다.

    인자:
        board: 체커보드 사양 (BoardSpec: 내부 코너 수, 칸 크기 mm).
        out: 저장할 PDF 경로.
        page_mm: 용지 크기 (가로, 세로) mm. 기본 A4.

    반환:
        저장한 경로.

    예외:
        ValueError: 보드가 용지에 들어가지 않을 때.
    """
    cols, rows = board.inner_cols + 1, board.inner_rows + 1
    sq = board.square_mm
    bw, bh = cols * sq, rows * sq
    pw, ph = page_mm
    if bw > pw - 20 or bh > ph - 20:
        raise ValueError(f"보드({bw:.0f}x{bh:.0f} mm)가 용지({pw:.0f}x{ph:.0f} mm)에 여백 10 mm 로 들어가지 않습니다.")
    x0 = (pw - bw) / 2
    y0 = (ph - bh) / 2
    ops = ["0 g"]
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                x = (x0 + c * sq) * MM
                y = (ph - (y0 + (r + 1) * sq)) * MM
                ops.append(f"{x:.3f} {y:.3f} {sq * MM:.3f} {sq * MM:.3f} re")
    ops.append("f")
    ops += _scale_bar_ops(x0, y0, ph)
    label = (f"Checkerboard {board.inner_cols}x{board.inner_rows} inner corners ({cols}x{rows} squares), "
             f"square {sq:g} mm, board {bw:g} x {bh:g} mm")
    note = "PRINT AT 100% / ACTUAL SIZE (no 'fit to page'). Measure squares after printing and put the value in square_mm."
    ops += _text_ops(x0, ph - (y0 + bh + 6), 8, label)
    ops += _text_ops(x0, ph - (y0 + bh + 10), 8, note)
    content = "\n".join(ops).encode("ascii")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pw * MM:.3f} {ph * MM:.3f}] "
         f"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>").encode(),
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    buf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(buf))
        buf += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(buf)
    buf += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        buf += f"{off:010d} 00000 n \n".encode()
    buf += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(buf))
    return out


def _text_ops(x_mm: float, y_mm: float, size: float, text: str) -> list[str]:
    """PDF 페이지 좌표(mm, 왼쪽 아래 원점)에 Helvetica 글자를 쓰는 PDF 명령들을 만든다.

    인자:
        x_mm, y_mm: 글자 기준선 시작 위치 (mm, PDF 좌표계: 아래에서 위로).
        size: 글자 크기 (pt).
        text: ASCII 문자열 (괄호/역슬래시는 자동 이스케이프).

    반환:
        PDF 콘텐츠 스트림에 넣을 명령 문자열 목록.
    """
    t = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return ["BT", f"/F1 {size:g} Tf", f"{x_mm * MM:.2f} {y_mm * MM:.2f} Td", f"({t}) Tj", "ET"]


def _scale_bar_ops(x0: float, y0: float, ph: float, length_mm: int = 100) -> list[str]:
    """보드 위쪽 여백에 인쇄 배율 확인용 눈금자(기본 100 mm, 1 mm/5 mm/10 mm 눈금)를 그린다.

    인쇄 후 이 눈금자를 자로 재서 정확히 100 mm 이면 100% 로 인쇄된 것이다.

    인자:
        x0, y0: 보드 왼쪽 위 모서리 (mm, 용지 왼쪽 위 기준).
        ph: 용지 높이 (mm).
        length_mm: 눈금자 길이 (mm).

    반환:
        PDF 콘텐츠 스트림에 넣을 명령 문자열 목록.
    """
    base = y0 - 6.0                      # 눈금자 기준선 (보드 위 6 mm, 용지 위 기준)
    yb = (ph - base) * MM                # PDF 좌표 (pt)
    ops = ["0 G", "0.25 w", f"{x0 * MM:.3f} {yb:.3f} m {(x0 + length_mm) * MM:.3f} {yb:.3f} l S"]
    for i in range(length_mm + 1):
        h = 4.0 if i % 10 == 0 else 2.5 if i % 5 == 0 else 1.5
        x = (x0 + i) * MM
        ops.append(f"{x:.3f} {yb:.3f} m {x:.3f} {yb + h * MM:.3f} l S")
    for i in range(0, length_mm + 1, 10):
        ops += _text_ops(x0 + i - (0.8 if i < 10 else 1.6 if i < 100 else 2.4), ph - base + 5.0, 6, str(i))
    ops += _text_ops(x0 + length_mm + 3, ph - base, 7,
                     f"<- this ruler must measure exactly {length_mm} mm (scale check)")
    return ops
