"""프레임 속도 자동 계산 테스트: 기종·대수별 값, 실제 카메라의 틱과 최대 속도 반영, 노출 변경 (실제 카메라 불필요)."""
import pytest

from core import FakeCamera, load_board, load_profile, plan_speed
from core.camera import Camera
from core.frame_speed import LINK_BYTES_PER_S
from core.rig import StereoRig, load_rig


class NodeCamera(Camera):
    """노드 값을 dict 로 흉내 내는 실제 카메라 클래스."""

    def __init__(self, profile, nodes):
        """프로파일과 노드 값을 받는다.

        인자:
            profile: 카메라 프로파일.
            nodes: {노드 이름: 값}. 여기에 있는 노드만 읽고 쓸 수 있다.
        """
        super().__init__(profile)
        self.nodes = nodes

    def get(self, name):
        """노드 값을 읽는다.

        인자:
            name: 노드 이름.

        반환:
            값 또는 None.
        """
        return self.nodes.get(name)

    def _set_first(self, names, value):
        """있는 노드 중 첫 번째에 쓴다.

        인자:
            names: 후보 노드 이름.
            value: 쓸 값.
        """
        for name in names:
            if name in self.nodes:
                self.nodes[name] = value
                return name
        return None


@pytest.mark.parametrize(("sharing", "fps", "ticks"), [(1, 20, 0), (2, 10, 1500), (4, 5, 4500), (8, 2.5, 10500)])
def test_plan_matches_measured_ace(sharing, fps, ticks):
    """acA2500 은 손실 0 을 확인한 값(2대 10 fps, 4대 5 fps + 4500틱)이 그대로 나온다.

    인자:
        sharing: 대수.
        fps: 기대하는 속도.
        ticks: 기대하는 지연 (8 ns 틱).
    """
    plan = plan_speed(load_profile("aca2500-14gm"), sharing)
    assert plan.fps == pytest.approx(fps, abs=0.01) and plan.packet_delay_ns == ticks * 8


def test_plan_uses_frame_size_and_format():
    """영상이 작으면 빨라지고 픽셀당 바이트가 많으면 느려지며, 어떤 대수에서도 합계가 한도를 넘지 않는다."""
    prof = load_profile("a2a2048-37gmbas")
    assert plan_speed(prof).fps == pytest.approx(32.0, abs=0.1)
    assert plan_speed(prof, 2).fps == pytest.approx(16.0, abs=0.1)
    for n in range(1, 9):
        assert n * plan_speed(prof, n).fps * 2048 * 1536 <= LINK_BYTES_PER_S * 1.000001
    prof.acquisition.pixel_format = "Mono12"
    assert plan_speed(prof).fps == pytest.approx(16.0, abs=0.1)


def test_real_camera_uses_its_own_limit_and_tick():
    """센서가 더 느리면 카메라가 알려 준 속도를 쓰고, 노출을 바꾸면 다시 읽는다. 지연은 그 카메라의 틱으로 바꿔 건다."""
    ace = NodeCamera(load_profile("aca2500-14gm"), {
        "AcquisitionFrameRateEnable": False, "AcquisitionFrameRateAbs": 1.0, "ResultingFrameRateAbs": 14.6,
        "GevSCPD": 0, "GevTimestampTickFrequency": 125_000_000, "ExposureTimeAbs": 5000.0})
    ace.use_max_speed()
    assert ace.nodes["AcquisitionFrameRateEnable"] is True and ace.nodes["AcquisitionFrameRateAbs"] == pytest.approx(20, abs=0.01)
    assert ace.profile.acquisition.frame_rate == 14.6
    ace.nodes["ResultingFrameRateAbs"] = 4.0            # 노출 250 ms 면 카메라가 이렇게 알려 준다
    ace.set_exposure(250_000)
    assert ace.profile.acquisition.frame_rate == 4.0

    ace2 = NodeCamera(load_profile("a2a2048-37gmbas"), {
        "AcquisitionFrameRate": 1.0, "BslResultingAcquisitionFrameRate": 16.0, "GevSCPD": 0,
        "GevTimestampTickFrequency": 1_000_000_000})
    ace2.link_share = 2
    ace2.use_max_speed()
    assert ace2.nodes["GevSCPD"] == 12000               # 1 ns 틱
    del ace2.nodes["GevTimestampTickFrequency"]
    assert ace2.delay_tick_ns() == 1.0                  # 주파수를 못 읽으면 모델 이름으로


def test_every_mode_sets_speed_without_a_setting():
    """한 대는 열기만 해도, 스테레오는 두 대가 나눠 쓰는 것으로 속도가 정해진다. 파일의 frame_rate 는 쓰지 않는다."""
    prof = load_profile("aca2500-14gm")
    prof.acquisition.frame_rate = 1.0
    with FakeCamera(prof, board=load_board()) as cam:
        assert cam.profile.acquisition.frame_rate == pytest.approx(20, abs=0.01)
    assert [c.link_share for c in StereoRig(load_rig("mavs_lite")).cams.values()] == [2, 2]
