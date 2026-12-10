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
    label = (f"Checkerboard {board.inner_cols}x{board.inner_rows} inner corners, "
             f"square {sq:g} mm - print at 100% (actual size), then measure squares")
    ops += ["BT", "/F1 8 Tf", f"{x0 * MM:.2f} {(ph - y0 - bh - 6) * MM:.2f} Td",
            f"({label}) Tj", "ET"]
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
