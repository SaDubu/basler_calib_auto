"""Basler 카메라 (pypylon) 래퍼.

모든 카메라 접근은 이 클래스를 통해서만 한다. (카메라는 한 프로세스만 열 수 있다)

acA2500-14gm 같은 ace GigE(구형) 모델은 노드 이름이 SFNC 2.x 이전 방식이다.
  ExposureTimeAbs / GainRaw / AcquisitionFrameRateAbs
신형 모델은 ExposureTime / Gain / AcquisitionFrameRate 를 쓴다.
_set_first() 로 두 방식을 모두 시도해서 카메라를 바꿔도 코드 수정이 필요 없게 한다.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

import numpy as np

from .errors import CameraError, CameraNotFoundError, CameraNotOpenError, GrabError
from .profile import CameraProfile

log = logging.getLogger(__name__)


def _pylon():
    """pypylon 모듈을 불러온다 (설치 안 되어 있으면 CameraError). 필요할 때만 import 해서 pypylon 없이도 나머지가 동작하게 한다.

    반환:
        (pylon 모듈, genicam 모듈).

    예외:
        CameraError: pypylon 이 설치되어 있지 않을 때.
    """
    try:
        from pypylon import pylon, genicam  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise CameraError("pypylon 이 설치되어 있지 않습니다. pip install pypylon") from e
    return pylon, genicam


def list_devices() -> list[dict[str, str]]:
    """연결된 카메라 목록 (카메라를 열지 않음).

    반환:
        장치마다 {model, serial, device_class, friendly_name, ip} dict 목록. 없으면 빈 목록.

    예외:
        CameraError: pypylon 이 없을 때.

    사용 예:
        for d in list_devices(): print(d['model'], d['serial'], d.get('ip'))
    """
    pylon, _ = _pylon()
    out = []
    for d in pylon.TlFactory.GetInstance().EnumerateDevices():
        info = {
            "model": d.GetModelName(),
            "serial": d.GetSerialNumber(),
            "device_class": d.GetDeviceClass(),
            "friendly_name": d.GetFriendlyName(),
        }
        try:
            info["ip"] = d.GetIpAddress()
        except Exception:
            pass
        out.append(info)
    return out


class Camera:
    """pypylon 기반 카메라.

    사용 예:
        prof = load_profile()
        with Camera(prof) as cam:
            img = cam.grab()
    """

    def __init__(self, profile: CameraProfile):
        """프로파일만 저장한다. 실제 연결은 open() 에서.

        인자:
            profile: 사용할 카메라 프로파일. camera.ip / camera.serial 로 열 카메라를 고른다.
        """
        self.profile = profile  # 적용할 카메라 프로파일
        self._cam = None  # pylon InstantCamera (열리기 전에는 None)
        self._stream_thread: threading.Thread | None = None  # 연속 취득 스레드 (스트림 중이 아니면 None)
        self._stream_stop = threading.Event()  # 스트림 스레드 종료 신호
        self._latest: np.ndarray | None = None  # 가장 최근 프레임
        self._latest_id = 0  # 프레임 번호 (새 프레임마다 +1)
        self._lock = threading.Lock()  # _latest / _latest_id 보호
        self._grab_lock = threading.Lock()  # 단일 촬영(GrabOne) 동시 호출 방지

    # ------------------------------------------------------------------ 연결
    def open(self) -> None:
        """프로파일의 IP/시리얼(없으면 첫 카메라)로 카메라를 열고 프로파일 설정을 적용한다. 모델이 다르면 경고.

        예외:
            CameraNotFoundError: 카메라를 찾지 못했을 때. CameraError: pypylon 이 없을 때.

        사용 예:
            cam = Camera(load_profile())
            cam.open(); img = cam.grab(); cam.close()
        """
        if self._cam is not None:
            return
        pylon, genicam = _pylon()
        tl = pylon.TlFactory.GetInstance()
        c = self.profile.camera
        di = pylon.DeviceInfo()
        if c.ip:
            di.SetIpAddress(c.ip)
        elif c.serial:
            di.SetSerialNumber(str(c.serial))
        try:
            if c.ip or c.serial:
                dev = tl.CreateDevice(di)
            else:
                dev = tl.CreateFirstDevice()
        except genicam.GenericException as e:
            raise CameraNotFoundError(
                f"카메라를 찾지 못했습니다 (ip={c.ip}, serial={c.serial}): {e}"
            ) from e
        cam = pylon.InstantCamera(dev)
        cam.Open()
        self._cam = cam
        model = cam.GetDeviceInfo().GetModelName()
        if c.model and c.model.lower() not in model.lower():
            log.warning("프로파일 모델(%s)과 연결된 카메라(%s)가 다릅니다.", c.model, model)
        log.info("카메라 연결: %s", self.info())
        self.apply_profile()

    def close(self) -> None:
        """스트림을 멈추고 카메라 연결을 닫는다."""
        self.stop_stream()
        if self._cam is not None:
            try:
                if self._cam.IsGrabbing():
                    self._cam.StopGrabbing()
                self._cam.Close()
            finally:
                self._cam = None

    def __enter__(self):
        """with 문 시작: 카메라를 연다.

        반환:
            self (열린 카메라).
        """
        self.open()
        return self

    def __exit__(self, *exc):
        """with 문 끝: 카메라를 닫는다.

        인자:
            *exc: with 블록에서 난 예외 정보 (쓰지 않음).
        """
        self.close()

    @property
    def is_open(self) -> bool:
        """카메라가 열려 있는지.

        반환:
            열려 있으면 True.
        """
        return self._cam is not None and self._cam.IsOpen()

    def _require(self):
        """열린 pylon 카메라 객체를 돌려준다. 안 열려 있으면 CameraNotOpenError.

        반환:
            pylon InstantCamera 객체.

        예외:
            CameraNotOpenError: open() 전에 부르면.
        """
        if self._cam is None:
            raise CameraNotOpenError("카메라가 열려 있지 않습니다. open() 을 먼저 호출하세요.")
        return self._cam

    # ------------------------------------------------------------------ 노드 접근
    def _node(self, name: str):
        """GenICam 파라미터 노드를 이름으로 찾는다 (없으면 None).

        인자:
            name: GenICam 노드 이름 (예: 'ExposureTime').

        반환:
            노드 객체 또는 None.
        """
        cam = self._require()
        try:
            node = cam.GetNodeMap().GetNode(name)
        except Exception:
            return None
        return node

    def _set_first(self, names: list[str], value: Any) -> str | None:
        """names 중 존재하고 쓰기 가능한 첫 노드에 값을 쓴다. 범위를 벗어나면 잘라낸다.

        인자:
            names: 후보 노드 이름 목록 (카메라 모델마다 이름이 달라서 여러 개를 준다).
            value: 쓸 값. 숫자는 노드 범위·증분에 맞게 잘라낸다.

        반환:
            실제로 값을 쓴 노드 이름, 하나도 없으면 None.
        """
        _, genicam = _pylon()
        for n in names:
            node = self._node(n)
            if node is None or not genicam.IsWritable(node):
                continue
            v = value
            if hasattr(node, "GetMin") and hasattr(node, "GetMax"):
                lo, hi = node.GetMin(), node.GetMax()
                if isinstance(node.GetValue(), int):
                    v = int(round(v))
                    inc = node.GetInc() if hasattr(node, "GetInc") else 1
                    if inc > 1:
                        v = lo + ((v - lo) // inc) * inc
                v = min(max(v, lo), hi)
                if v != value:
                    log.warning("%s=%s 는 범위 [%s, %s] 밖이라 %s 로 적용", n, value, lo, hi, v)
            node.SetValue(v)
            return n
        log.warning("노드를 찾지 못해 적용하지 않음: %s", names)
        return None

    def get(self, name: str) -> Any:
        """카메라 파라미터 값을 읽는다 (없거나 못 읽으면 None).

        인자:
            name: GenICam 노드 이름.

        반환:
            값 (숫자/문자열) 또는 None.
        """
        node = self._node(name)
        return None if node is None else node.GetValue()

    # ------------------------------------------------------------------ 설정
    def apply_profile(self, profile: CameraProfile | None = None) -> None:
        """프로파일 값을 카메라에 적용.

        인자:
            profile: 새 프로파일. None 이면 지금 프로파일을 다시 적용.
        """
        if profile is not None:
            self.profile = profile
        a, g = self.profile.acquisition, self.profile.gige
        self._set_first(["PixelFormat"], a.pixel_format)
        self._set_first(["ExposureAuto"], "Off")
        self._set_first(["GainAuto"], "Off")
        self.set_exposure(a.exposure_us)
        self.set_gain(a.gain_db)
        self._set_first(["AcquisitionFrameRateEnable"], True)
        self._set_first(["AcquisitionFrameRateAbs", "AcquisitionFrameRate"], a.frame_rate)
        self._set_first(["TriggerMode"], "Off")
        # GigE 전송 설정 (USB 카메라에는 노드가 없으므로 경고만 남는다)
        self._set_first(["GevSCPSPacketSize"], g.packet_size)
        self._set_first(["GevSCPD"], g.inter_packet_delay)
        try:
            tl = self._require().GetTLNodeMap()
            hb = tl.GetNode("HeartbeatTimeout")
            if hb is not None:
                hb.SetValue(int(g.heartbeat_timeout_ms))
        except Exception:
            pass

    def set_exposure(self, us: float) -> None:
        """노출 시간(µs)을 설정한다.

        인자:
            us: 노출 시간 (µs).
        """
        self._set_first(["ExposureTimeAbs", "ExposureTime"], float(us))

    def set_gain(self, db: float) -> None:
        """게인(dB)을 설정한다.

        인자:
            db: 게인 (dB).
        """
        # 구형 ace 는 GainRaw(정수). 정확한 dB 변환은 모델마다 달라서 근사로 처리한다.
        name = self._set_first(["Gain"], float(db))
        if name is None:
            node = self._node("GainRaw")
            if node is not None:
                lo, hi = node.GetMin(), node.GetMax()
                raw = lo + (hi - lo) * min(max(db, 0.0), 24.0) / 24.0
                self._set_first(["GainRaw"], raw)

    def set_roi(self, x: int, y: int, w: int, h: int) -> None:
        """관심 영역(ROI)을 설정한다: 크기를 먼저 바꾸고 위치를 바꾼다.

        인자:
            x: ROI 왼쪽 위 x (px).
            y: ROI 왼쪽 위 y (px).
            w: ROI 가로 크기 (px).
            h: ROI 세로 크기 (px).
        """
        self._set_first(["OffsetX"], 0)
        self._set_first(["OffsetY"], 0)
        self._set_first(["Width"], w)
        self._set_first(["Height"], h)
        self._set_first(["OffsetX"], x)
        self._set_first(["OffsetY"], y)

    def info(self) -> dict[str, Any]:
        """모델, 시리얼, 해상도, 픽셀 포맷, 노출, 펌웨어, IP 등 카메라 정보.

        반환:
            {model, serial, device_class, width, height, pixel_format, exposure_us, firmware?, ip?}.

        예외:
            CameraNotOpenError: 열려 있지 않을 때.
        """
        cam = self._require()
        d = cam.GetDeviceInfo()
        out = {
            "model": d.GetModelName(),
            "serial": d.GetSerialNumber(),
            "device_class": d.GetDeviceClass(),
            "width": self.get("Width"),
            "height": self.get("Height"),
            "pixel_format": self.get("PixelFormat"),
            "exposure_us": self.get("ExposureTimeAbs") or self.get("ExposureTime"),
        }
        for k, n in (("firmware", "DeviceFirmwareVersion"), ("ip", "GevCurrentIPAddress")):
            try:
                out[k] = self.get(n)
            except Exception:
                pass
        return out

    def current_settings(self) -> dict[str, Any]:
        """결과 파일에 함께 저장할 실제 적용값.

        반환:
            노드 이름 → 현재 값 dict (읽을 수 있는 것만).
        """
        names = ["PixelFormat", "ExposureTimeAbs", "ExposureTime", "GainRaw", "Gain",
                 "AcquisitionFrameRateAbs", "AcquisitionFrameRate", "Width", "Height",
                 "OffsetX", "OffsetY", "GevSCPSPacketSize", "GevSCPD"]
        out = {}
        for n in names:
            try:
                v = self.get(n)
            except Exception:
                v = None
            if v is not None:
                out[n] = v
        return out

    # ------------------------------------------------------------------ 촬영
    def _to_array(self, res) -> np.ndarray:
        """pylon 취득 결과를 numpy 배열(복사본)로 바꾼다.

        인자:
            res: pylon GrabResult.

        반환:
            (H, W) uint8 (Mono8) 또는 uint16 (Mono12) 배열 복사본.
        """
        arr = res.GetArray()
        if arr.dtype != np.uint8 and self.profile.acquisition.pixel_format != "Mono8":
            arr = (arr >> 4).astype(np.uint8)  # Mono12 -> 8bit (검출/표시용)
        return arr.copy()

    def grab(self, timeout_ms: int = 2000) -> np.ndarray:
        """단일 프레임. 스트림 중이면 최신 프레임을 기다려서 반환한다.

        인자:
            timeout_ms: 최대 대기 시간 (ms).

        반환:
            (H, W) 이미지 배열.

        예외:
            GrabError: 타임아웃 또는 취득 실패. CameraNotOpenError: 열려 있지 않을 때.

        사용 예:
            with Camera(load_profile()) as cam:
                img = cam.grab()
        """
        if self._stream_thread is not None:
            return self._wait_new_frame(timeout_ms)
        pylon, _ = _pylon()
        cam = self._require()
        with self._grab_lock:
            res = cam.GrabOne(timeout_ms, pylon.TimeoutHandling_Return)
            if res is None or not res.IsValid():
                raise GrabError("프레임 취득 타임아웃")
            try:
                if not res.GrabSucceeded():
                    raise GrabError(f"프레임 취득 실패: {res.GetErrorDescription()}")
                return self._to_array(res)
            finally:
                res.Release()

    def start_stream(self) -> None:
        """백그라운드 연속 취득. latest_frame() 으로 최신 프레임을 읽는다.

        예외:
            CameraNotOpenError: 열려 있지 않을 때.

        사용 예:
            cam.start_stream()
            fid, img = cam.latest_frame()   # fid 가 바뀌면 새 프레임
        """
        if self._stream_thread is not None:
            return
        pylon, _ = _pylon()
        cam = self._require()
        cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        self._stream_stop.clear()

        def run():
            """스트림 스레드 본체: 계속 프레임을 받아 최신 프레임만 보관한다. 불완전 프레임은 버린다."""
            fails = 0
            while not self._stream_stop.is_set() and cam.IsGrabbing():
                try:
                    res = cam.RetrieveResult(2000, pylon.TimeoutHandling_Return)
                except Exception as e:
                    log.error("RetrieveResult 오류: %s", e)
                    time.sleep(0.2)
                    continue
                if res is None or not res.IsValid():
                    continue
                try:
                    if res.GrabSucceeded():
                        fails = 0
                        img = self._to_array(res)
                        with self._lock:
                            self._latest = img
                            self._latest_id += 1
                    else:  # 불완전 프레임(GigE 패킷 손실 등)은 버린다
                        fails += 1
                        if fails % 10 == 1:
                            log.warning("불완전 프레임 버림: %s", res.GetErrorDescription())
                finally:
                    res.Release()

        self._stream_thread = threading.Thread(target=run, name="camera-stream", daemon=True)
        self._stream_thread.start()

    def stop_stream(self) -> None:
        """스트림 스레드를 멈추고 카메라 취득을 중지한다."""
        if self._stream_thread is None:
            return
        self._stream_stop.set()
        self._stream_thread.join(timeout=3)
        self._stream_thread = None
        if self._cam is not None and self._cam.IsGrabbing():
            self._cam.StopGrabbing()

    def latest_frame(self) -> tuple[int, np.ndarray | None]:
        """(프레임 번호, 이미지). 아직 프레임이 없으면 (0, None).

        반환:
            (프레임 번호, 이미지). 아직 없으면 (0, None). 번호는 새 프레임마다 1씩 증가.
        """
        with self._lock:
            return self._latest_id, self._latest

    def _wait_new_frame(self, timeout_ms: int) -> np.ndarray:
        """스트림 중에 새 프레임이 들어올 때까지 기다려서 돌려준다 (타임아웃 시 GrabError).

        인자:
            timeout_ms: 최대 대기 시간 (ms).

        반환:
            새 프레임 이미지.

        예외:
            GrabError: 시간 안에 새 프레임이 없을 때.
        """
        start_id, _ = self.latest_frame()
        t_end = time.monotonic() + timeout_ms / 1000
        while time.monotonic() < t_end:
            fid, img = self.latest_frame()
            if fid != start_id and img is not None:
                return img
            time.sleep(0.005)
        raise GrabError("스트림에서 새 프레임을 받지 못했습니다 (타임아웃)")
