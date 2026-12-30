"""모노 결과 조회와 왜곡 보정 미리보기 (CalibService 에서 떼어 낸 부분).

결과 파일을 읽고 쓰는 일은 calib.repository.MonoResultRepository 가 맡고, 여기서는 웹에 보여 줄 모양으로 바꾸고
현재 카메라 프레임을 결과로 펴 본다. 카메라나 세션은 모르고, 프레임은 FramePublisher 에서 받는다.

    view = ResultViewer(MonoResultRepository("data/results"), publisher)
    view.rows()                                   # svc.results() 와 같다
    jpg = view.undistort_preview(serial, version)
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from calib import ResultIntegrityError
from calib.repository import MonoResultRepository
from .errors import ServiceError
from .streaming import FramePublisher


class ResultViewer:
    """모노 결과 목록·상세·사용 버전 지정과 왜곡 보정 영상. CalibService 가 하나 만들어 self.result_view 로 쓴다."""

    def __init__(self, repo: MonoResultRepository, pub: FramePublisher[np.ndarray]):
        """결과 저장소와 프레임을 받을 곳을 정한다.

        인자:
            repo: 모노 결과 저장소.
            pub: 최신 원본 프레임을 가진 공개 객체 (왜곡 보정 미리보기용).
        """
        self.repo = repo  # 결과 저장소 (목록·경로·읽기·사용 버전)
        self.pub = pub  # 최신 원본 프레임
        self._undist_cache: tuple | None = None  # (결과·크기, 왜곡 보정 맵). 프레임마다 다시 계산하지 않게

    def rows(self) -> list[dict]:
        """결과 버전 목록: RMS, 장수, 합격 여부, 사용 중 여부, 무결성 검사 결과.

        반환:
            [{serial, version, active, rms, n_images, coverage, passed, fx, fy, integrity}] (최신 버전부터).
        """
        return self.repo.rows()

    def path(self, serial: str, version: str) -> Path:
        """목록에 있는 결과만 허용 (경로 조작 방지).

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').

        반환:
            버전 폴더 경로.

        예외:
            FileNotFoundError: 목록에 없을 때.
        """
        return self.repo.path(serial, version)

    def detail(self, serial: str, version: str) -> dict:
        """결과 한 버전의 상세. 파일이 변경되었으면 integrity=False 와 이유를 함께 돌려준다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').

        반환:
            {serial, version, integrity, integrity_error, active, camera_matrix, dist_coeffs, rms, image_size, report, files}.

        예외:
            FileNotFoundError: 버전이 없을 때.
        """
        repo = self.repo
        integrity, err = True, None
        try:
            r = repo.load(serial, version, verify=True)
        except ResultIntegrityError as e:
            integrity, err = False, str(e)
            r = repo.load(serial, version, verify=False)
        return {
            "serial": serial, "version": version, "integrity": integrity, "integrity_error": err,
            "active": repo.active(serial) == version,
            "camera_matrix": np.asarray(r["camera_matrix"]).tolist(),
            "dist_coeffs": np.asarray(r["dist_coeffs"]).ravel().tolist(),
            "rms": r["rms"], "image_size": r["image_size"], "report": r["report"],
            "files": repo.files(serial, version),
        }

    def activate(self, serial: str, version: str) -> dict:
        """결과 버전을 '사용할 버전'으로 지정한다. 변경된(무결성 실패) 결과는 거부한다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').

        반환:
            {version, set_at}.

        예외:
            ServiceError: 결과가 변경되었을 때. FileNotFoundError: 버전이 없을 때.
        """
        try:
            return self.repo.set_active(serial, version)
        except ResultIntegrityError as e:
            raise ServiceError(f"변경된 결과는 사용할 수 없습니다: {e}") from e

    def undistort_preview(self, serial: str, version: str, width: int = 1100) -> bytes:
        """현재 카메라 프레임을 이 결과로 왜곡 보정한 이미지 (JPEG).

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름, 예: 'TEMP-0001').
            version: 결과 버전 폴더 이름 (예: '20261209_114644').
            width: 결과 이미지 가로 크기 (px).

        반환:
            JPEG 바이트.

        예외:
            ServiceError: 프레임이 없거나 해상도가 다를 때.
        """
        frame = self.pub.latest_raw()
        return self._undistort_jpeg(serial, version, frame, width)

    def check_undistort(self, serial: str, version: str) -> None:
        """왜곡 보정 영상을 시작하기 전에 결과가 있고 해상도가 현재 카메라와 맞는지 확인한다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름).
            version: 결과 버전 폴더 이름.

        예외:
            FileNotFoundError: 결과가 없을 때. ServiceError: 프레임이 없거나 해상도가 다를 때.
        """
        self.path(serial, version)
        frame = self.pub.latest_raw()
        if frame is None:
            raise ServiceError("카메라 프레임이 없습니다.")
        self._undistort_maps(serial, version, frame.shape[:2], 200)

    def _undistort_maps(self, serial: str, version: str, frame_shape: tuple[int, int],
                        width: int) -> tuple[np.ndarray, np.ndarray, float]:
        """결과(K, 왜곡 계수)로 축소 해상도용 왜곡 보정 맵을 만든다. 같은 결과·크기면 다시 계산하지 않는다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름).
            version: 결과 버전 폴더 이름.
            frame_shape: 원본 프레임 (높이, 너비).
            width: 출력 가로 크기 (px).

        반환:
            (map1, map2, 축소 비율).

        예외:
            ServiceError: 현재 카메라 해상도가 결과와 다를 때.
        """
        key = (serial, version, tuple(frame_shape), width)
        if self._undist_cache is not None and self._undist_cache[0] == key:
            return self._undist_cache[1]
        r = self.repo.load(serial, version, verify=False)
        if (frame_shape[1], frame_shape[0]) != tuple(r["image_size"]):
            raise ServiceError("현재 카메라 해상도가 결과의 해상도와 다릅니다.")
        s = width / frame_shape[1]
        size = (int(round(frame_shape[1] * s)), int(round(frame_shape[0] * s)))
        K = np.asarray(r["camera_matrix"], float).copy()
        K[:2] *= s
        dist = np.asarray(r["dist_coeffs"], float)
        newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, size, 0.0, size)
        m1, m2 = cv2.initUndistortRectifyMap(K, dist, None, newK, size, cv2.CV_16SC2)
        self._undist_cache = (key, (m1, m2, s))
        return m1, m2, s

    def _undistort_jpeg(self, serial: str, version: str, frame: np.ndarray | None,
                        width: int) -> bytes:
        """원본 프레임 한 장을 축소 후 미리 만든 맵으로 왜곡 보정해서 JPEG 로 만든다.

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름).
            version: 결과 버전 폴더 이름.
            frame: 원본 프레임 (없으면 ServiceError).
            width: 출력 가로 크기 (px).

        반환:
            JPEG 바이트.

        예외:
            ServiceError: 프레임이 없거나 해상도가 다를 때.
        """
        if frame is None:
            raise ServiceError("카메라 프레임이 없습니다.")
        m1, m2, s = self._undistort_maps(serial, version, frame.shape[:2], width)
        small = cv2.resize(frame, (m1.shape[1], m1.shape[0]), interpolation=cv2.INTER_AREA)
        und = cv2.remap(small, m1, m2, cv2.INTER_LINEAR)
        ok, buf = cv2.imencode(".jpg", und, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buf.tobytes()

    def undistort_live(self, serial: str, version: str, after_id: int,
                       width: int = 1100) -> tuple[int, bytes | None]:
        """새 프레임이 들어올 때까지 기다렸다가 왜곡 보정한 JPEG 를 돌려준다 (실시간 영상용).

        인자:
            serial: 카메라 시리얼 (결과 폴더 이름).
            version: 결과 버전 폴더 이름.
            after_id: 마지막으로 보낸 프레임 번호.
            width: 출력 가로 크기 (px).

        반환:
            (프레임 번호, JPEG 바이트). 시간 안에 새 프레임이 없으면 (같은 번호, None).

        예외:
            ServiceError: 해상도가 결과와 다를 때.
        """
        fid, frame = self.pub.wait_raw(after_id)
        if fid == after_id or frame is None:
            return after_id, None
        return fid, self._undistort_jpeg(serial, version, frame, width)
