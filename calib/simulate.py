"""카메라 없이 가이드 촬영을 시험하기 위한 '가상의 손'.

FakeCamera(pose_provider=SimulatedHand(session)) 로 쓰면, 보드가 현재 가이드 목표 쪽으로
천천히 움직였다가 멈추는 영상을 만든다. 목표마다 조금씩 어긋나게 놓아서 실제처럼 만든다.
"""
from __future__ import annotations

import cv2
import numpy as np


class SimulatedHand:
    """가상의 손: 현재 가이드 목표 쪽으로 보드를 조금씩 옮기고 도착하면 멈춘다 (FakeCamera 의 pose_provider)."""
    def __init__(self, session, seed: int = 0, speed: float = 0.35,
                 tilt_jitter_deg: float = 4.0, shift_jitter_mm: float = 10.0):
        """세션과 움직임 설정(속도, 기울기/위치 흔들림)을 받고 시작 자세를 정한다.

        인자:
            session: 가이드 촬영 세션 (GuidedSession).
            seed: 난수 시드. None 이면 매번 다른 값.
            speed: 한 프레임에 남은 거리의 몇 %를 움직일지 (0~1).
            tilt_jitter_deg: 목표 자세에 더할 기울기 오차 최대값 (°).
            shift_jitter_mm: 목표 위치에 더할 위치 오차 최대값 (mm).

        사용 예:
            hand = SimulatedHand(session)
            cam = FakeCamera(prof, board=board, pose_provider=hand)
        """
        self.session = session  # 따라갈 가이드 세션
        self.rng = np.random.default_rng(seed)  # 목표 오차용 난수 생성기
        self.speed = speed  # 프레임당 이동 비율 (0~1)
        self.tilt_jitter = tilt_jitter_deg  # 기울기 오차 최대값 (°)
        self.shift_jitter = shift_jitter_mm  # 위치 오차 최대값 (mm)
        self._goal_for = None  # _goal 을 만든 목표 id
        self._goal = None  # 이번 목표에서 실제로 멈출 자세 (rvec, tvec)
        t0 = session.targets[len(session.targets) // 2]
        self.r = np.array(t0.rvec, float) + np.radians([8, -8, 3])  # 현재 보드 회전 벡터
        self.t = np.array(t0.tvec, float) + np.array([150, 80, 200])  # 현재 보드 위치 (mm)

    def _make_goal(self, target):
        """목표 자세에 약간의 오차를 더한 '사람이 실제로 놓을 자세'를 만든다.

        인자:
            target: 현재 GuideTarget.

        반환:
            (rvec, tvec).
        """
        R = cv2.Rodrigues(np.asarray(target.rvec, float))[0]
        j = np.radians(self.rng.uniform(-self.tilt_jitter, self.tilt_jitter, 3))
        j[2] *= 0.5
        Rj = R @ cv2.Rodrigues(j)[0]
        t = np.asarray(target.tvec, float) + self.rng.uniform(-self.shift_jitter, self.shift_jitter, 3)
        return cv2.Rodrigues(Rj)[0].reshape(3), t

    def __call__(self):
        """다음 프레임의 보드 자세 (rvec, tvec). 목표가 바뀌면 새 도착 자세를 정하고 그쪽으로 이동한다.

        반환:
            (rvec, tvec) — FakeCamera 가 이 자세로 보드를 그린다.
        """
        target = self.session.current
        if target is None:
            return self.r, self.t
        if self._goal_for != target.id or self._goal is None:
            self._goal_for = target.id
            self._goal = self._make_goal(target)
        gr, gt = self._goal
        dr, dt = gr - self.r, gt - self.t
        if np.linalg.norm(dr) < 1e-3 and np.linalg.norm(dt) < 0.3:
            self.r, self.t = gr.copy(), gt.copy()      # 도착하면 완전히 멈춘다
        else:
            self.r = self.r + dr * self.speed
            self.t = self.t + dt * self.speed
        return self.r.copy(), self.t.copy()
