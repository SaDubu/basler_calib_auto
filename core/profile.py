"""카메라 프로파일 / 앱 설정 로더.

카메라·렌즈에 따라 달라지는 값은 코드에 두지 않고 config/ 아래 YAML 에 둔다.
- config/app.yaml            : 활성 카메라·보드 선택
- config/cameras/<name>.yaml : 카메라 프로파일
- config/boards/<name>.yaml  : 체커보드 사양
- config/calibration.yaml    : 자동 촬영 / 이상치 제거 기준
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .errors import ProfileError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"


# 허용 픽셀 포맷. 컬러 포맷이면 카메라가 (H, W, 3) BGR uint8 영상을 돌려준다.
MONO_FORMATS = ("Mono8", "Mono12", "Mono12Packed")
COLOR_FORMATS = ("BayerRG8", "BayerGB8", "BayerGR8", "BayerBG8", "RGB8", "BGR8")


def is_color_format(pixel_format: str) -> bool:
    """픽셀 포맷이 컬러(Bayer / RGB / BGR)인지.

    인자:
        pixel_format: 프로파일의 acquisition.pixel_format 값.

    반환:
        컬러면 True, 흑백(Mono*)이면 False.
    """
    return pixel_format in COLOR_FORMATS


@dataclass
class CameraSection:
    """프로파일 [camera]: 모델명, 시리얼, IP, 인터페이스."""
    model: str | None = None  # 모델명 (연결된 카메라와 다르면 경고)
    serial: str | None = None  # 시리얼 (지정하면 그 카메라만 연다)
    ip: str | None = None  # IP (지정하면 시리얼보다 우선)
    interface: str = "GigE"  # GigE / USB3


@dataclass
class SensorSection:
    """프로파일 [sensor]: 해상도, 픽셀 크기, 셔터 종류."""
    width: int = 0  # 가로 해상도 (px)
    height: int = 0  # 세로 해상도 (px)
    pixel_size_um: float = 0.0  # 픽셀 크기 (µm)
    shutter: str = "rolling"  # rolling / global (참고용 기록, 정지 판정 기준에는 쓰지 않음)


@dataclass
class LensSection:
    """프로파일 [lens]: 렌즈 공칭 초점거리."""
    focal_length_mm: float | None = None  # 렌즈 공칭 초점거리 (mm), 근사 K 계산용


@dataclass
class AcquisitionSection:
    """프로파일 [acquisition]: 픽셀 포맷, 노출, 게인. 프레임 속도는 파일에 적지 않는다."""
    pixel_format: str = "Mono8"  # 흑백: Mono8 / Mono12 / Mono12Packed, 컬러: BayerRG8 등 / RGB8 / BGR8
    exposure_us: float = 5000.0  # 노출 시간 (µs)
    gain_db: float = 0.0  # 게인 (dB)
    frame_rate: float = 10.0  # 지금 프레임 속도 (fps). 카메라를 열 때 자동으로 정해 넣는다 (core/frame_speed.py)


@dataclass
class GigESection:
    """프로파일 [gige]: 패킷 크기, 패킷 간 지연, 하트비트 타임아웃, 프레임 보관 시간."""
    packet_size: int = 1500  # GevSCPSPacketSize (점보 프레임이면 9000)
    inter_packet_delay: int = 0  # GevSCPD (틱). 프레임 속도와 함께 자동으로 정해 넣는다
    heartbeat_timeout_ms: int = 3000  # 연결 끊김 판정 시간 (ms)
    # 스트림 그래버 FrameRetention (ms): 한 프레임을 다 받기까지 기다리는 시간. 패킷 간 지연을 크게 주면
    # 한 프레임 전송에 200 ms(pylon 기본값) 넘게 걸려 모든 프레임이 실패로 처리되므로 넉넉히 둔다
    frame_retention_ms: int = 1000


@dataclass
class CameraProfile:
    """카메라 프로파일 전체 (config/cameras/<이름>.yaml 한 파일)."""
    name: str  # 프로파일 이름 (파일 이름)
    camera: CameraSection = field(default_factory=CameraSection)  # [camera] 섹션
    sensor: SensorSection = field(default_factory=SensorSection)  # [sensor] 섹션
    lens: LensSection = field(default_factory=LensSection)  # [lens] 섹션
    acquisition: AcquisitionSection = field(default_factory=AcquisitionSection)  # [acquisition] 섹션
    gige: GigESection = field(default_factory=GigESection)  # [gige] 섹션

    @property
    def image_size(self) -> tuple[int, int]:
        """(width, height)

        반환:
            (가로, 세로) px.
        """
        return (self.sensor.width, self.sensor.height)

    @property
    def is_color(self) -> bool:
        """컬러 카메라 설정인지 (pixel_format 이 Bayer / RGB / BGR 이면 True).

        반환:
            True 면 grab() 결과가 (H, W, 3) BGR, False 면 (H, W) 흑백.
        """
        return is_color_format(self.acquisition.pixel_format)

    def approx_camera_matrix(self) -> np.ndarray:
        """캘리브레이션 전 가이드/기울기 추정용 근사 카메라 행렬.

        fx = fy = 초점거리(mm) / 픽셀크기(mm), 주점 = 화면 중앙.

        반환:
            3x3 numpy 배열 (float64).

        예외:
            ProfileError: lens.focal_length_mm 또는 sensor.pixel_size_um 이 없을 때.

        사용 예:
            K = load_profile().approx_camera_matrix()   # 12 mm / 2.2 µm → fx ≈ 5455
        """
        f_mm = self.lens.focal_length_mm
        if not f_mm or not self.sensor.pixel_size_um:
            raise ProfileError(
                f"[{self.name}] lens.focal_length_mm 와 sensor.pixel_size_um 가 필요합니다."
            )
        f_px = f_mm / (self.sensor.pixel_size_um / 1000.0)
        cx = (self.sensor.width - 1) / 2.0
        cy = (self.sensor.height - 1) / 2.0
        return np.array([[f_px, 0, cx], [0, f_px, cy], [0, 0, 1]], dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """프로파일을 dict 로 (결과 파일에 함께 기록).

        반환:
            섹션별 중첩 dict.
        """
        return asdict(self)


@dataclass
class BoardSpec:
    """체커보드 사양 (config/boards/<이름>.yaml): 내부 코너 수, 칸 크기(mm)."""
    name: str  # 보드 이름 (파일 이름)
    inner_cols: int  # 내부 코너 가로 개수
    inner_rows: int  # 내부 코너 세로 개수
    square_mm: float  # 칸 한 변 길이 (mm, 실측값)
    type: str = "checkerboard"  # 패턴 종류 (현재 checkerboard 만)

    @property
    def pattern_size(self) -> tuple[int, int]:
        """OpenCV patternSize (cols, rows)

        반환:
            (inner_cols, inner_rows) — OpenCV patternSize 형식.
        """
        return (self.inner_cols, self.inner_rows)

    def object_points(self) -> np.ndarray:
        """보드 좌표계 3D 코너 좌표 (N,3), 단위 mm, z=0.

        반환:
            (inner_rows*inner_cols, 3) float32 배열. 첫 코너가 원점, 가로로 먼저 증가.
        """
        obj = np.zeros((self.inner_rows * self.inner_cols, 3), np.float32)
        grid = np.mgrid[0 : self.inner_cols, 0 : self.inner_rows].T.reshape(-1, 2)
        obj[:, :2] = grid * self.square_mm
        return obj

    def label(self) -> str:
        """사람이 읽는 보드 설명.

        반환:
            '안쪽 코너 9 × 6, 칸 25 mm' 형식의 문자열.
        """
        return f"안쪽 코너 {self.inner_cols} × {self.inner_rows}, 칸 {self.square_mm:g} mm"

    def to_dict(self) -> dict[str, Any]:
        """보드 사양을 dict 로.

        반환:
            dict (name, inner_cols, inner_rows, square_mm, type).
        """
        return asdict(self)


def _read_yaml(path: Path) -> dict:
    """YAML 파일을 읽어 dict 로 돌려준다 (없거나 형식이 틀리면 ProfileError).

    인자:
        path: YAML 파일 경로.

    반환:
        최상위 dict.

    예외:
        ProfileError: 파일이 없거나 최상위가 dict 가 아닐 때.
    """
    if not path.is_file():
        raise ProfileError(f"설정 파일이 없습니다: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ProfileError(f"설정 파일 형식이 잘못되었습니다: {path}")
    return data


def _section(cls, data: dict | None, where: str):
    """YAML 의 한 섹션을 dataclass 로 바꾼다. 모르는 항목(오타)이 있으면 ProfileError.

    인자:
        cls: 만들 dataclass (CameraSection 등).
        data: YAML 섹션 dict (None 이면 기본값).
        where: 오류 메시지에 쓸 위치 설명 (파일 + 섹션).

    반환:
        cls 인스턴스.

    예외:
        ProfileError: 모르는 항목이 있을 때.
    """
    data = data or {}
    known = set(cls.__dataclass_fields__)
    unknown = set(data) - known
    if unknown:
        raise ProfileError(f"{where}: 알 수 없는 항목 {sorted(unknown)}")
    return cls(**data)


def load_app_config(config_dir: Path = CONFIG_DIR) -> dict:
    """config/app.yaml (활성 카메라·보드, 데이터 폴더, 서버, 임시 카메라 목록)을 읽는다.

    인자:
        config_dir: 설정 폴더 경로 (기본: 프로젝트의 config/). 테스트에서는 복사본 폴더를 넘긴다.

    반환:
        app.yaml 내용 dict.

    예외:
        ProfileError: 파일이 없을 때.

    사용 예:
        load_app_config()['active_camera']   # 'aca2500-14gm'
    """
    return _read_yaml(Path(config_dir) / "app.yaml")


def load_calibration_config(config_dir: Path = CONFIG_DIR) -> dict:
    """config/calibration.yaml (자동 촬영·이상치 제거·합격 기준값)을 읽는다.

    인자:
        config_dir: 설정 폴더 경로 (기본: 프로젝트의 config/). 테스트에서는 복사본 폴더를 넘긴다.

    반환:
        calibration.yaml 내용 dict (capture, guide, detection, outlier, coverage, acceptance).
    """
    return _read_yaml(Path(config_dir) / "calibration.yaml")


def list_profiles(config_dir: Path = CONFIG_DIR) -> list[str]:
    """config/cameras/ 에 있는 프로파일 이름 목록.

    인자:
        config_dir: 설정 폴더 경로 (기본: 프로젝트의 config/). 테스트에서는 복사본 폴더를 넘긴다.

    반환:
        프로파일 이름 목록 (확장자 제외, 정렬됨).
    """
    return sorted(p.stem for p in (Path(config_dir) / "cameras").glob("*.yaml"))


def load_profile(name: str | None = None, config_dir: Path = CONFIG_DIR) -> CameraProfile:
    """카메라 프로파일을 읽고 검증한다. name 이 없으면 app.yaml 의 active_camera.

    인자:
        name: 프로파일 이름 (config/cameras/<name>.yaml). None 이면 app.yaml 의 active_camera.
        config_dir: 설정 폴더 경로 (기본: 프로젝트의 config/). 테스트에서는 복사본 폴더를 넘긴다.

    반환:
        검증된 CameraProfile.

    예외:
        ProfileError: 파일 없음, 모르는 섹션/항목, 값 범위 오류.

    사용 예:
        prof = load_profile()                 # 활성 프로파일
        prof = load_profile('aca2500-14gm')   # 이름 지정
    """
    config_dir = Path(config_dir)
    if name is None:
        name = load_app_config(config_dir).get("active_camera")
        if not name:
            raise ProfileError("app.yaml 에 active_camera 가 없습니다.")
    path = config_dir / "cameras" / f"{name}.yaml"
    data = _read_yaml(path)
    where = str(path)
    unknown = set(data) - {"camera", "sensor", "lens", "acquisition", "gige"}
    if unknown:
        raise ProfileError(f"{where}: 알 수 없는 섹션 {sorted(unknown)}")
    prof = CameraProfile(
        name=name,
        camera=_section(CameraSection, data.get("camera"), f"{where} [camera]"),
        sensor=_section(SensorSection, data.get("sensor"), f"{where} [sensor]"),
        lens=_section(LensSection, data.get("lens"), f"{where} [lens]"),
        acquisition=_section(AcquisitionSection, data.get("acquisition"), f"{where} [acquisition]"),
        gige=_section(GigESection, data.get("gige"), f"{where} [gige]"),
    )
    validate_profile(prof)
    return prof


def validate_profile(p: CameraProfile) -> None:
    """프로파일 값의 범위·단위를 검사한다. 문제를 모두 모아 ProfileError 로 알려준다.

    인자:
        p: 검사할 프로파일.

    예외:
        ProfileError: 문제가 하나라도 있으면 (모든 문제를 한 번에 나열).
    """
    errs = []
    s, a = p.sensor, p.acquisition
    if s.width <= 0 or s.height <= 0:
        errs.append("sensor.width/height 는 양수여야 합니다.")
    if not (0 < s.pixel_size_um < 50):
        errs.append("sensor.pixel_size_um 범위(0~50 µm)를 벗어났습니다.")
    if s.shutter not in ("rolling", "global"):
        errs.append("sensor.shutter 는 rolling / global 중 하나여야 합니다.")
    if p.lens.focal_length_mm is not None and not (1 <= p.lens.focal_length_mm <= 300):
        errs.append("lens.focal_length_mm 범위(1~300 mm)를 벗어났습니다.")
    if a.pixel_format not in MONO_FORMATS + COLOR_FORMATS:
        errs.append("acquisition.pixel_format 은 " + " / ".join(MONO_FORMATS + COLOR_FORMATS)
                    + " 중 하나여야 합니다.")
    if not (10 <= a.exposure_us <= 10_000_000):
        errs.append("acquisition.exposure_us 범위(10 µs ~ 10 s)를 벗어났습니다.")
    if not (0 <= a.gain_db <= 48):
        errs.append("acquisition.gain_db 범위(0~48 dB)를 벗어났습니다.")
    if not (0 < a.frame_rate <= 1000):
        errs.append("acquisition.frame_rate 는 0 보다 커야 합니다.")
    if not (576 <= p.gige.packet_size <= 16000):
        errs.append("gige.packet_size 범위(576~16000)를 벗어났습니다.")
    if errs:
        raise ProfileError(f"[{p.name}] 프로파일 검증 실패:\n  - " + "\n  - ".join(errs))


def load_board(name: str | None = None, config_dir: Path = CONFIG_DIR) -> BoardSpec:
    """보드 사양을 읽고 검사한다 (이름이 없으면 app.yaml 의 active_board).

    인자:
        name: 보드 이름 (config/boards/<name>.yaml). None 이면 app.yaml 의 active_board.
        config_dir: 설정 폴더 경로 (기본: 프로젝트의 config/). 테스트에서는 복사본 폴더를 넘긴다.

    반환:
        BoardSpec.

    예외:
        ProfileError: 파일 없음, 체커보드가 아님, 코너 수가 3 미만이거나 가로세로가 같음, 칸 크기가 0 이하.

    사용 예:
        board = load_board()   # 9x6 코너, 25 mm
    """
    config_dir = Path(config_dir)
    if name is None:
        name = load_app_config(config_dir).get("active_board")
        if not name:
            raise ProfileError("app.yaml 에 active_board 가 없습니다.")
    path = config_dir / "boards" / f"{name}.yaml"
    data = _read_yaml(path)
    try:
        b = BoardSpec(name=name, **data)
    except TypeError as e:
        raise ProfileError(f"{path}: {e}") from e
    validate_board(b, str(path))
    return b


def validate_board(b: BoardSpec, where: str) -> None:
    """체커보드 사양이 쓸 수 있는 값인지 검사한다.

    인자:
        b: 검사할 보드 사양.
        where: 오류 문구 앞에 붙일 위치 (파일 경로 등).

    예외:
        ProfileError: 체커보드가 아님, 코너 수가 3~50 밖이거나 가로세로가 같음, 칸 크기가 0 초과 1000 이하가 아님.
    """
    if b.type != "checkerboard":
        raise ProfileError(f"{where}: 현재는 checkerboard 만 지원합니다.")
    if not (3 <= b.inner_cols <= 50 and 3 <= b.inner_rows <= 50):
        raise ProfileError(f"{where}: 안쪽 코너 수는 가로·세로 모두 3 ~ 50 이어야 합니다.")
    if b.inner_cols == b.inner_rows:
        raise ProfileError(f"{where}: 가로·세로 코너 수가 같으면 방향이 모호합니다 (홀수 x 짝수 권장).")
    if not (0 < b.square_mm <= 1000):
        raise ProfileError(f"{where}: 칸 크기는 0 mm 보다 크고 1000 mm 이하여야 합니다.")
