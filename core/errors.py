"""core 패키지 공통 예외."""


class CameraError(Exception):
    """카메라 관련 오류의 기본 클래스."""


class CameraNotFoundError(CameraError):
    """조건에 맞는 카메라를 찾지 못함."""


class CameraNotOpenError(CameraError):
    """카메라를 열지 않은 상태에서 촬영/설정을 시도함."""


class GrabError(CameraError):
    """프레임 취득 실패 (타임아웃, 불완전 프레임 등)."""


class ProfileError(Exception):
    """카메라 프로파일 / 설정 파일 오류."""
