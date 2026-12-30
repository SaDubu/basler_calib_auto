"""프레임 속도 자동 계산: 카메라 기종과 함께 쓰는 대수에 맞춰, 프레임이 깨지지 않는 가장 빠른 속도를 정한다.

사람이 fps 를 정하지 않는다. 카메라를 열 때(CameraBase.use_max_speed) 아래 값으로 맞추고, 센서나 노출 때문에
그만큼 빨리 찍지 못하면 카메라가 알려 주는 실제 최대 속도를 쓴다.

기준 (docs/gige_bandwidth 실측, acA2500-14gm, 1GbE 한 포트, 패킷 1500):
    - 4대 x 5 fps = 약 101 MB/s 가 30초 동안 손실·재전송 0 이었다. 그보다 빠른 5.4 fps 에서는 1~2장이 깨졌다.
      그래서 한 포트로 보내는 합계를 이 값까지만 쓴다.
    - 2대를 패킷 간 지연 없이 최대로 돌리면 7~13% 가 깨지고, 지연 12 µs 를 주면 0 이었다. 지연은 다른 카메라들의
      패킷이 지나갈 시간이다.
    - 실측한 것은 acA2500 1·2·4대뿐이다. 다른 대수와 a2A2048 은 같은 식으로 계산한 값이다.

    plan = plan_speed(load_profile("aca2500-14gm"), sharing=4)   # 5 fps, 36000 ns
"""
from __future__ import annotations

from dataclasses import dataclass

from .profile import CameraProfile

LINK_BYTES_PER_S = 100_800_000  # 1GbE 한 포트에 싣는 영상 데이터 합계 (byte/s, 손실 0 을 확인한 값)
NS_PER_BYTE = 8  # 1GbE 가 1 byte 를 보내는 시간 (ns)
BYTES_PER_PIXEL = {"Mono12": 2.0, "Mono12Packed": 1.5, "RGB8": 3.0, "BGR8": 3.0}  # 나머지(Mono8, Bayer 8bit)는 1


@dataclass(frozen=True)
class SpeedPlan:
    """카메라 한 대에 걸 속도."""
    fps: float  # 네트워크가 감당하는 프레임 속도 (fps). 센서와 노출의 한계는 카메라가 따로 알려 준다
    packet_delay_ns: int  # 패킷 사이에 쉬는 시간 (ns)


def plan_speed(profile: CameraProfile, sharing: int = 1) -> SpeedPlan:
    """한 네트워크 포트를 나눠 쓰는 카메라 수에 맞는 최대 속도를 계산한다.

    인자:
        profile: 카메라 프로파일 (해상도, 픽셀 포맷, 패킷 크기를 쓴다).
        sharing: 포트를 함께 쓰는 카메라 수 (자기 포함).

    반환:
        SpeedPlan.
    """
    sharing = max(1, int(sharing))
    width, height = profile.image_size
    frame_bytes = width * height * BYTES_PER_PIXEL.get(profile.acquisition.pixel_format, 1.0)
    return SpeedPlan(fps=LINK_BYTES_PER_S / sharing / frame_bytes,
                     packet_delay_ns=(sharing - 1) * profile.gige.packet_size * NS_PER_BYTE)
