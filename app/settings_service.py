"""설정 탭: 사용자가 바꿀 수 있는 설정(촬영 설정, 체커보드)의 조회와 저장.

모노·스테레오·멀티 뷰가 각자 들고 있는 설정을 한 번에 맞추는 일만 한다. 카메라에 적용하는 일은 CalibService,
파일을 고치는 일은 core.config_edit 가 맡는다. 센서 사양·합격 기준·보정 결과는 여기서 바꿀 수 없다.

    settings = SettingsService(mono, stereo, multi)
    settings.try_acquisition({"exposure_us": 8000})                  # 카메라에만 적용해 보기
    settings.save_acquisition("aca2500-14gm", {"exposure_us": 8000})  # 파일에 저장
    settings.save_board(9, 6, 24.9)
"""
from __future__ import annotations

import logging
from typing import Any

from core import BoardSpec, ProfileError, save_board
from core.profile import validate_board

from .errors import ServiceError

log = logging.getLogger(__name__)


def check_same_board(recorded: dict | None, board: BoardSpec) -> None:
    """저장된 결과의 사진을 다시 쓸 때, 그때의 보드와 지금 보드가 같은지 확인한다.
    보드가 다르면 예전 사진과 새 사진의 기준 길이가 섞여 보정이 틀어진다.

    인자:
        recorded: 결과에 적힌 보드 사양 (meta.board). 기록이 없으면 확인하지 않는다.
        board: 지금 쓰는 보드 사양.

    예외:
        ServiceError: 코너 수나 칸 크기가 다를 때.
    """
    if not recorded or any(recorded.get(k) is None for k in ("inner_cols", "inner_rows", "square_mm")):
        return
    old = BoardSpec("", recorded["inner_cols"], recorded["inner_rows"], recorded["square_mm"])
    if old.label() != board.label():
        raise ServiceError(f"이 결과는 다른 체커보드({old.label()})로 찍었습니다. 지금 설정은 {board.label()}입니다. "
                           "설정 탭에서 보드를 맞추거나 처음부터 새로 촬영하세요.")


class SettingsService:
    """설정 탭의 중심 객체. 바꾼 값이 모노·스테레오·멀티 뷰에 똑같이 적용되게 한다."""

    def __init__(self, mono, stereo, multi):
        """설정을 함께 쓰는 서비스들을 받는다.

        인자:
            mono: CalibService (프로파일과 연결된 카메라).
            stereo: StereoService.
            multi: MultiViewService.
        """
        self.mono = mono
        self.stereo = stereo
        self.multi = multi

    def view(self) -> dict[str, Any]:
        """설정 탭에 보여 줄 모든 값.

        반환:
            {active, profiles, board, calibration_config, camera}. camera 는 지금 카메라에 적용된 촬영 설정과 범위.
        """
        return {**self.mono.profiles(), "camera": self.mono.acquisition_status()}

    def try_acquisition(self, values: dict[str, float]) -> dict:
        """촬영 설정을 카메라에만 적용한다 (저장하지 않음).

        인자:
            values: 바꿀 값 (exposure_us, gain_db 중 일부).

        반환:
            적용한 뒤의 촬영 설정 상태 (CalibService.acquisition_status).
        """
        if not values:
            raise ServiceError("바꿀 값이 없습니다.")
        return self.mono.try_acquisition(values)

    def save_acquisition(self, name: str, values: dict[str, float]) -> dict:
        """촬영 설정을 프로파일에 저장한다. 스테레오와 멀티 뷰는 다음에 연결할 때 저장된 값을 읽는다.

        인자:
            name: 프로파일 이름.
            values: 저장할 값 (exposure_us, gain_db 중 일부).

        반환:
            view() 결과.
        """
        if not values:
            raise ServiceError("저장할 값이 없습니다.")
        self.mono.save_acquisition(name, values)
        return self.view()

    def save_board(self, inner_cols: int, inner_rows: int, square_mm: float, force: bool = False) -> dict:
        """체커보드 사양을 저장하고 모노·스테레오·멀티 뷰에 바로 적용한다 (서버를 다시 켤 필요 없음).
        이미 저장된 보정 결과는 바뀌지 않는다.

        인자:
            inner_cols: 가로 안쪽 코너 수.
            inner_rows: 세로 안쪽 코너 수.
            square_mm: 한 칸의 실제 크기 (mm).
            force: True 면 계산하지 않은 중지 세션이 있어도 진행한다.

        반환:
            view() 결과.

        예외:
            ServiceError: 값이 잘못되었거나 촬영 중일 때. ConfirmRequired: 계산하지 않은 사진이 있는 중지 세션.
        """
        board = BoardSpec(self.mono.board.name, int(inner_cols), int(inner_rows), float(square_mm))
        # 한쪽만 바뀌는 일이 없게, 둘 다 바꿀 수 있는지 먼저 확인하고 파일 저장까지 끝난 뒤 적용한다
        self.mono.check_board_change(force)
        self.stereo.check_board_change(force)
        try:
            validate_board(board, "체커보드")
            save_board(board, self.mono.config_dir)
        except ProfileError as e:
            raise ServiceError(str(e)) from e
        self.mono.set_board(board, force)
        self.stereo.set_board(board, force)
        self.multi.set_board(board)
        log.info("체커보드 설정 변경: %s", board.label())
        return self.view()
