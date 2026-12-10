"""검출된 체커보드 코너로 보드의 위치와 기울기를 추정한다.

캘리브레이션 전에는 프로파일의 근사 카메라 행렬(초점거리 / 픽셀 크기)을 쓴다.
가이드 판정용이므로 몇 도 정도의 오차는 문제 없다.

기울기 정의 (보드 법선 n = R[:, 2], 카메라에서 멀어지는 방향):
  yaw   > 0 : 보드 왼쪽이 더 멀다 (오른쪽이 가깝다)
  pitch > 0 : 보드 아래쪽이 더 멀다 (위쪽이 가깝다)
  roll      : 화면 안에서 돌아간 각도 (보드 가로축과 화면 가로축 사이)
  tilt      : 정면에서 기울어진 전체 각도 (= 법선과 카메라 광축 사이 각)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from core.profile import BoardSpec
from .patterns import Detection


@dataclass
class BoardPose:
    """보드 자세 추정 결과: rvec/tvec, 좌우(yaw)·상하(pitch)·화면 안 회전(roll) 각도, 거리."""
    rvec: np.ndarray  # 회전 벡터 (rad)
    tvec: np.ndarray  # 위치 (mm)
    yaw_deg: float  # 좌우 기울기 (°)
    pitch_deg: float  # 상하 기울기 (°)
    roll_deg: float  # 화면 안 회전 (°)
    tilt_deg: float  # 정면 대비 전체 기울기 (°)
    distance_mm: float  # 카메라에서 보드 중심까지 거리 (mm)

    @property
    def normal(self) -> np.ndarray:
        """보드 면의 법선 벡터.

        반환:
            단위 법선 벡터 (3,).
        """
        return normal_from_rvec(self.rvec)


def normal_from_rvec(rvec: np.ndarray) -> np.ndarray:
    """회전 벡터(rvec)에서 보드 면의 법선(카메라 좌표계)을 구한다.

    인자:
        rvec: 회전 벡터 (Rodrigues, 3개 값, 단위 rad). 보드 좌표계 → 카메라 좌표계.

    반환:
        카메라 좌표계의 단위 법선 (3,).
    """
    n = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3))[0][:, 2]
    return n if n[2] >= 0 else -n


def yaw_pitch_from_normal(n: np.ndarray) -> tuple[float, float]:
    """법선 벡터를 yaw(좌우 기울기), pitch(상하 기울기) 각도(°)로 바꾼다.

    인자:
        n: 보드 면 법선 (3,).

    반환:
        (yaw°, pitch°).
    """
    yaw = float(np.degrees(np.arctan2(n[0], n[2])))
    pitch = float(np.degrees(np.arctan2(-n[1], n[2])))
    return yaw, pitch


def angle_between(n1: np.ndarray, n2: np.ndarray) -> float:
    """두 법선 사이 각도(°). 목표 기울기와 현재 기울기의 차이 판정에 쓴다.

    인자:
        n1: 첫 법선.
        n2: 둘째 법선.

    반환:
        0~90° (면의 앞뒤는 구분하지 않음).
    """
    c = float(np.clip(np.dot(n1, n2) / (np.linalg.norm(n1) * np.linalg.norm(n2)), -1, 1))
    return float(np.degrees(np.arccos(c)))


def image_roll_deg(det: Detection) -> float:
    """화면 안 회전각 (-90~90). 코너 순서가 180° 뒤집혀도 같은 값이 나오게 접는다.

    인자:
        det: 체커보드 검출 결과 (Detection). None 이면 검출 실패.

    반환:
        -90~90°.
    """
    c = det.corners.reshape(-1, 2)
    cols = det.pattern_size[0]
    v = c[cols - 1] - c[0]
    a = float(np.degrees(np.arctan2(v[1], v[0])))
    a = (a + 90) % 180 - 90
    return a


def estimate_pose(det: Detection, board: BoardSpec, K: np.ndarray,
                  dist: np.ndarray | None = None) -> BoardPose | None:
    """검출 코너와 실제 보드 치수로 solvePnP 를 풀어 보드 자세(기울기·위치)를 추정한다.
    캘리브레이션 전이므로 근사 카메라 행렬 K 를 쓴다. 실패하면 None.

    인자:
        det: 체커보드 검출 결과 (Detection). None 이면 검출 실패.
        board: 체커보드 사양 (BoardSpec: 내부 코너 수, 칸 크기 mm).
        K: 카메라 행렬 3x3 (fx, fy, cx, cy 단위 px). 캘리브레이션 전에는 프로파일의 근사 행렬.
        dist: 왜곡 계수 (k1, k2, p1, p2, k3). None 이면 왜곡 없음.

    반환:
        BoardPose 또는 None.

    사용 예:
        pose = estimate_pose(det, board, prof.approx_camera_matrix())
        print(pose.yaw_deg, pose.pitch_deg, pose.distance_mm)
    """
    obj = board.object_points()
    ok, rvec, tvec = cv2.solvePnP(obj, det.corners.reshape(-1, 1, 2), K,
                                  np.zeros(5) if dist is None else dist,
                                  flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = rvec.reshape(3), tvec.reshape(3)
    n = normal_from_rvec(rvec)
    yaw, pitch = yaw_pitch_from_normal(n)
    center = cv2.Rodrigues(rvec)[0] @ obj.mean(axis=0) + tvec
    return BoardPose(rvec=rvec, tvec=tvec, yaw_deg=yaw, pitch_deg=pitch,
                     roll_deg=image_roll_deg(det), tilt_deg=angle_between(n, np.array([0, 0, 1.0])),
                     distance_mm=float(np.linalg.norm(center)))
