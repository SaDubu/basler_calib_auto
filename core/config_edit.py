"""설정 YAML 의 값 몇 개만 바꿔 쓰기 (주석과 나머지 줄은 그대로 둔다).

YAML 을 읽어서 통째로 다시 쓰면 사람이 적은 주석이 사라지므로, 해당 줄의 값만 바꾼다.
웹에서 열어 둔 값만 다룬다: 촬영 설정(노출·게인)과 체커보드 사양(안쪽 코너 수·칸 크기).

    save_acquisition("aca2500-14gm", {"exposure_us": 8000.0})
    save_board(BoardSpec("checker_default", 9, 6, 24.9))
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml

from .errors import ProfileError
from .profile import CONFIG_DIR, BoardSpec, load_profile, validate_board, validate_profile

ACQUISITION_KEYS = ("exposure_us", "gain_db")  # 웹에서 바꿀 수 있는 촬영 설정
BOARD_KEYS = ("inner_cols", "inner_rows", "square_mm")  # 웹에서 바꿀 수 있는 보드 사양


def update_yaml_values(path: Path, values: dict[str, float], section: str | None = None) -> None:
    """YAML 파일에서 이름이 같은 줄의 숫자만 바꾼다. 쓰기 전에 결과를 다시 읽어 확인하고, 임시 파일로 바꿔 넣는다.

    인자:
        path: 고칠 YAML 파일.
        values: {항목 이름: 새 숫자}.
        section: 항목이 들어 있는 최상위 섹션 이름 (예: 'acquisition'). None 이면 최상위 항목.

    예외:
        ProfileError: 항목을 찾지 못했거나, 바꾼 내용이 의도와 다르거나, 파일을 쓰지 못했을 때 (원본은 그대로).
    """
    try:
        with open(path, encoding="utf-8", newline="") as f:   # newline="": 원래 줄바꿈(CRLF/LF)을 지킨다
            text = f.read()
    except OSError as e:
        raise ProfileError(f"설정 파일을 읽지 못했습니다: {path} ({e})") from e
    start, end, indent = 0, len(text), ""
    if section is not None:
        head = re.search(rf"^{re.escape(section)}:[^\n]*\n", text, re.M)
        if head is None:
            raise ProfileError(f"{path}: [{section}] 섹션을 찾지 못했습니다.")
        start, indent = head.end(), r"[ \t]+"
        following = re.search(r"^[^\s#]", text[start:], re.M)   # 다음 최상위 항목 앞까지가 이 섹션
        end = start + following.start() if following else len(text)
    body = text[start:end]
    for key, value in values.items():
        pattern = re.compile(rf"^({indent}{re.escape(key)}:[ \t]*)([^\s#]+)([ \t]*)", re.M)
        match = pattern.search(body)
        if match is None:
            raise ProfileError(f"{path}: {key} 줄을 찾지 못했습니다.")
        new = repr(value)
        # 뒤에 붙은 주석의 세로 줄이 흐트러지지 않게 빈칸 수를 맞춘다
        gap = match[3] and " " * max(1, len(match[2]) + len(match[3]) - len(new))
        body = body[:match.start()] + match[1] + new + gap + body[match.end():]
    changed = text[:start] + body + text[end:]

    data = yaml.safe_load(changed) or {}
    written = data.get(section) if section is not None else data
    if any((written or {}).get(k) != v for k, v in values.items()):
        raise ProfileError(f"{path}: 값을 안전하게 바꾸지 못해 저장하지 않았습니다.")
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            f.write(changed)
        os.replace(tmp, path)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise ProfileError(f"설정 파일을 저장하지 못했습니다: {path} ({e})") from e


def save_acquisition(name: str, values: dict[str, float], config_dir: Path = CONFIG_DIR) -> None:
    """프로파일의 촬영 설정(노출·게인)을 파일에 저장한다.

    인자:
        name: 프로파일 이름.
        values: 바꿀 값 (ACQUISITION_KEYS 중 일부).
        config_dir: 설정 폴더.

    예외:
        ProfileError: 열어 두지 않은 항목이거나, 값이 범위를 벗어났거나, 저장하지 못했을 때.
    """
    if not set(values) <= set(ACQUISITION_KEYS):
        raise ProfileError(f"웹에서 바꿀 수 없는 항목입니다: {sorted(set(values) - set(ACQUISITION_KEYS))}")
    prof = load_profile(name, config_dir)
    for key, value in values.items():
        setattr(prof.acquisition, key, float(value))
    validate_profile(prof)
    update_yaml_values(Path(config_dir) / "cameras" / f"{name}.yaml",
                       {k: float(v) for k, v in values.items()}, "acquisition")


def save_board(board: BoardSpec, config_dir: Path = CONFIG_DIR) -> None:
    """체커보드의 안쪽 코너 수와 칸 크기를 파일에 저장한다.

    인자:
        board: 새 보드 사양 (이름 = 파일 이름).
        config_dir: 설정 폴더.

    예외:
        ProfileError: 값이 잘못되었거나 저장하지 못했을 때.
    """
    path = Path(config_dir) / "boards" / f"{board.name}.yaml"
    validate_board(board, str(path))
    update_yaml_values(path, {k: getattr(board, k) for k in BOARD_KEYS})
