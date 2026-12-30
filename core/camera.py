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

from .base import CameraBase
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


class Camera(CameraBase):
    """pypylon 기반 카메라 (CameraBase 상속).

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
        super().__init__(profile)  # 프로파일, 최신 프레임 보관함, 스트림 표시, stream_error, incomplete_frames
        self._cam = None  # pylon InstantCamera (열리기 전에는 None)
        self._grab_lock = threading.Lock()  # 단일 촬영(GrabOne) 동시 호출 방지
        self._gain_raw_warned = False  # GainRaw 근사 변환 안내를 한 번만 남기기 위한 표시
        self._conv = None  # 컬러 변환기 (pylon ImageFormatConverter, 컬러 포맷일 때 처음 쓸 때 만든다)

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
        try:
            cam.Open()
        except genicam.GenericException as e:
            raise CameraError(f"카메라를 열지 못했습니다 (다른 프로그램이 사용 중인지 확인): {e}") from e
        self._cam = cam
        self.stream_error = None
        try:
            model = cam.GetDeviceInfo().GetModelName()
            if c.model and c.model.lower() not in model.lower():
                log.warning("프로파일 모델(%s)과 연결된 카메라(%s)가 다릅니다.", c.model, model)
            log.info("카메라 연결: %s", self.info())
            self.apply_profile()
        except Exception:
            # 열기는 됐는데 설정 적용에서 실패하면 카메라를 닫아서 점유가 남지 않게 한다
            self.close()
            raise

    def close(self) -> None:
        """스트림을 멈추고 카메라 연결을 닫는다."""
        self.stop_stream()
        if self._cam is not None:
            try:
                if self._cam.IsGrabbing():
                    self._cam.StopGrabbing()
                self._cam.Close()
            except Exception as e:  # 카메라가 이미 빠졌으면 닫기도 실패할 수 있다. 객체는 버린다
                log.warning("카메라 닫기 오류 (무시): %s", e)
            finally:
                self._cam = None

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
        _, genicam = _pylon()
        try:
            node = cam.GetNodeMap().GetNode(name)
            # pypylon 26 부터는 없는 노드도 None 대신 PlaceholderParameter 를 돌려주므로 사용 가능 여부로 거른다
            if node is None or not genicam.IsAvailable(node):
                return None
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
        s, a, g = self.profile.sensor, self.profile.acquisition, self.profile.gige
        # ace 2 의 기본값은 가운데 ROI (오프셋 8, 8). MAVS 는 보정과 촬영의 오프셋이 0 인지 확인하므로 항상 0 에서 시작한다
        self.set_roi(0, 0, s.width, s.height)
        self._set_first(["PixelFormat"], a.pixel_format)
        self._set_first(["ExposureAuto"], "Off")
        self._set_first(["GainAuto"], "Off")
        self.set_exposure(a.exposure_us)
        self.set_gain(a.gain_db)
        self._set_first(["TriggerMode"], "Off")
        # GigE 전송 설정 (USB 카메라에는 노드가 없으므로 경고만 남는다)
        self._set_first(["GevSCPSPacketSize"], g.packet_size)
        self.use_max_speed()   # 프레임 속도와 패킷 간 지연은 기종과 대수에 맞춰 자동으로 정한다
        try:
            tl = self._require().GetTLNodeMap()
            hb = tl.GetNode("HeartbeatTimeout")
            if hb is not None:
                hb.SetValue(int(g.heartbeat_timeout_ms))
        except Exception:
            pass
        try:
            fr = self._require().GetStreamGrabberNodeMap().GetNode("FrameRetention")
            if fr is not None:
                fr.SetValue(int(g.frame_retention_ms))
        except Exception:
            pass

    def set_inter_packet_delay(self, ticks: int) -> None:
        """GigE 패킷 간 지연(GevSCPD, 틱)을 바꾼다. 스트림을 멈춘 상태에서 부른다.

        인자:
            ticks: 패킷 간 지연 (1 틱의 길이는 delay_tick_ns).
        """
        self._set_first(["GevSCPD"], int(ticks))
        if self.profile is not None:
            self.profile.gige.inter_packet_delay = int(ticks)

    def set_exposure(self, us: float) -> None:
        """노출 시간(µs)을 설정한다.

        인자:
            us: 노출 시간 (µs).
        """
        self._set_first(["ExposureTimeAbs", "ExposureTime"], float(us))
        self.refresh_frame_rate()   # 노출이 길면 그만큼 느려진다

    def set_gain(self, db: float) -> None:
        """게인(dB)을 설정한다.

        인자:
            db: 게인 (dB).
        """
        # 신형은 Gain(dB), 일부 구형은 GainAbs(dB). 둘 다 없으면 GainRaw(정수)로 근사 변환한다
        # (정확한 dB 변환은 모델마다 달라서, 0 dB = 최소값, 24 dB = 최대값으로 비례 환산).
        _, genicam = _pylon()
        for n in ("Gain", "GainAbs"):
            node = self._node(n)
            if node is not None and genicam.IsWritable(node):
                self._set_first([n], float(db))
                return
        node = self._node("GainRaw")
        if node is None or not genicam.IsWritable(node):
            log.warning("게인 노드(Gain/GainAbs/GainRaw)를 찾지 못해 적용하지 않음")
            return
        lo, hi = node.GetMin(), node.GetMax()
        raw = lo + (hi - lo) * min(max(db, 0.0), 24.0) / 24.0
        if not self._gain_raw_warned and db > 0:
            log.info("이 카메라는 GainRaw 만 있어 게인 %.1f dB 를 근사값 %d 로 적용합니다.", db, int(raw))
            self._gain_raw_warned = True
        self._set_first(["GainRaw"], raw)

    def setting_limits(self) -> dict[str, tuple[float, float]]:
        """카메라 노드가 알려 주는 노출(µs)·게인(dB) 범위.

        반환:
            {항목: (최소, 최대)}. 못 읽은 항목은 뺀다. GainRaw 만 있는 카메라의 게인은 set_gain 의 환산 범위(0~24 dB).
        """
        names = {"exposure_us": ("ExposureTimeAbs", "ExposureTime"), "gain_db": ("Gain", "GainAbs")}
        out: dict[str, tuple[float, float]] = {}
        for key, candidates in names.items():
            node = next((n for n in map(self._node, candidates) if n is not None), None)
            if node is None:
                continue
            try:
                out[key] = (float(node.GetMin()), float(node.GetMax()))
            except Exception as e:
                log.debug("%s 범위를 읽지 못함: %s", key, e)
        if "gain_db" not in out and self._node("GainRaw") is not None:
            out["gain_db"] = (0.0, 24.0)
        return out

    def set_frame_rate(self, fps: float) -> None:
        """프레임 속도(fps)를 설정한다. 센서나 노출이 허락하는 것보다 높게 주면 카메라가 낼 수 있는 최대로 찍는다.

        인자:
            fps: 프레임 속도 (fps).
        """
        self._set_first(["AcquisitionFrameRateEnable"], True)
        self._set_first(["AcquisitionFrameRateAbs", "AcquisitionFrameRate"], float(fps))

    def _read_first(self, names: tuple[str, ...]) -> float | None:
        """names 중 읽을 수 있는 첫 노드의 숫자 값.

        인자:
            names: 후보 노드 이름 (모델마다 이름이 다르다).

        반환:
            값. 하나도 읽지 못하면 None.
        """
        for name in names:
            try:
                value = self.get(name)
            except Exception as e:
                log.debug("%s 를 읽지 못함: %s", name, e)
                continue
            if value:
                return float(value)
        return None

    def max_frame_rate(self) -> float | None:
        """카메라가 계산해 주는 실제 속도 (센서, 노출, 전송 설정을 모두 반영한 값).

        반환:
            fps. 읽지 못하면 None.
        """
        return self._read_first(("ResultingFrameRateAbs", "BslResultingAcquisitionFrameRate", "ResultingFrameRate"))

    def delay_tick_ns(self) -> float:
        """패킷 간 지연 1 틱의 길이 (ace Classic 은 8 ns, ace 2 는 1 ns). 카메라의 틱 주파수에서 구한다.

        반환:
            나노초. 주파수를 읽지 못하면 모델 이름으로 정한다.
        """
        hz = self._read_first(("GevTimestampTickFrequency",))
        if hz:
            return 1e9 / hz
        return 1.0 if (self.profile.camera.model or "").lower().startswith("a2a") else 8.0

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
            "gain_db": self.get("Gain"),        # ace 2 계열 (dB). GainRaw 만 있는 카메라는 None
            "gain_raw": self.get("GainRaw"),    # ace 클래식 계열 (장치 단위)
            "offset_x": self.get("OffsetX"),
            "offset_y": self.get("OffsetY"),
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

        컬러 포맷(Bayer / RGB8 / BGR8)은 pylon ImageFormatConverter 로 BGR8 로 바꾼다
        (Bayer 디모자이크 포함). 흑백 12bit 는 8bit 로 줄인다.

        인자:
            res: pylon GrabResult.

        반환:
            흑백이면 (H, W) uint8, 컬러면 (H, W, 3) uint8 BGR 배열 복사본.
        """
        if self.profile.is_color:
            return self._converter().Convert(res).GetArray().copy()
        arr = res.GetArray()
        if arr.dtype != np.uint8 and self.profile.acquisition.pixel_format != "Mono8":
            arr = (arr >> 4).astype(np.uint8)  # Mono12 -> 8bit (검출/표시용)
        return arr.copy()

    def _converter(self):
        """컬러 변환기(pylon ImageFormatConverter, 출력 BGR8)를 처음 한 번 만들어 재사용한다.

        반환:
            pylon.ImageFormatConverter (OutputPixelFormat = BGR8packed).
        """
        conv = self._conv
        if conv is None:
            pylon, _ = _pylon()
            conv = pylon.ImageFormatConverter()
            conv.OutputPixelFormat = pylon.PixelType_BGR8packed
            conv.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned
            self._conv = conv
        return conv

    def grab(self, timeout_ms: int = 2000) -> np.ndarray:
        """단일 프레임. 스트림 중이면 최신 프레임을 기다려서 반환한다.

        인자:
            timeout_ms: 최대 대기 시간 (ms).

        반환:
            (H, W) 흑백 또는 (H, W, 3) BGR 컬러 이미지 배열 (프로파일 pixel_format 에 따라).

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
        self.stream_error = None

        def removed() -> bool:
            """카메라가 빠졌는지 (케이블/PoE 전원 끊김 → 하트비트 타임아웃 후 True).

            반환:
                장치가 제거되었으면 True.
            """
            try:
                return bool(cam.IsCameraDeviceRemoved())
            except Exception:
                return False

        def run():
            """스트림 스레드 본체: 계속 프레임을 받아 최신 프레임만 보관한다. 불완전 프레임은 버린다.
            카메라가 빠지면 stream_error 에 이유를 남기고 끝낸다 (서비스가 보고 연결 끊김으로 처리).
            """
            fails = 0
            errors = 0
            while not self._stream_stop.is_set():
                if not cam.IsGrabbing() or removed():
                    self.stream_error = "카메라 연결이 끊겼습니다 (케이블/PoE 전원 확인)."
                    log.error(self.stream_error)
                    return
                try:
                    res = cam.RetrieveResult(2000, pylon.TimeoutHandling_Return)
                    # Windows의 저해상도 시계와 영상 복사·색 변환 시간이 좌우 차이에 섞이지 않게 한다.
                    recv_ns = time.perf_counter_ns()
                except Exception as e:
                    errors += 1
                    if errors % 25 == 1:   # 같은 오류로 로그가 넘치지 않게 (약 5초에 한 번)
                        log.error("RetrieveResult 오류 (%d회): %s", errors, e)
                    time.sleep(0.2)
                    continue
                errors = 0
                if res is None or not res.IsValid():
                    continue
                try:
                    if res.GrabSucceeded():
                        fails = 0
                        img = self._to_array(res)
                        try:
                            cam_ts = int(res.TimeStamp)
                        except Exception:
                            cam_ts = 0
                        self._frames.put(img, recv_ns, cam_ts)
                    else:  # 불완전 프레임(GigE 패킷 손실 등)은 버린다
                        self.incomplete_frames += 1
                        fails += 1
                        if fails % 10 == 1:
                            log.warning("불완전 프레임 버림: %s", res.GetErrorDescription())
                finally:
                    res.Release()

        self._stream_thread = threading.Thread(target=run, name="camera-stream", daemon=True)
        self._stream_thread.start()

    def stop_stream(self) -> None:
        """스트림 스레드를 멈추고 카메라 취득을 중지한다."""
        if not self._join_stream_thread():
            return
        try:
            if self._cam is not None and self._cam.IsGrabbing():
                self._cam.StopGrabbing()
        except Exception as e:  # 카메라가 이미 빠진 경우 등
            log.warning("StopGrabbing 오류 (무시): %s", e)

    # ------------------------------------------------------------------ 트리거 (스테레오 동기화)
    def set_free_run(self) -> None:
        """트리거를 끄고 frame_rate 대로 계속 찍는다 (기본 상태)."""
        self._set_first(["TriggerSelector"], "FrameStart")
        self._set_first(["TriggerMode"], "Off")
        self._set_first(["AcquisitionFrameRateEnable"], True)

    def set_trigger(self, source: str, activation: str = "RisingEdge") -> None:
        """한 장씩 트리거로 찍게 한다 (FrameStart 트리거).

        인자:
            source: 트리거 입력. 'Software'(PC 명령), 'Line1'(외부 신호 입력), 'Action1'(액션 커맨드) 등.
            activation: 외부 신호 기준 ('RisingEdge' / 'FallingEdge'). Software 일 때는 무시된다.

        사용 예:
            cam.set_trigger('Line1')        # 다른 카메라 출력선으로 트리거
        """
        self._set_first(["TriggerSelector"], "FrameStart")
        self._set_first(["TriggerMode"], "On")
        self._set_first(["TriggerSource"], source)
        if source.startswith("Line"):
            self._set_first(["TriggerActivation"], activation)
        # 트리거 주기가 프레임 속도 제한에 걸리지 않게 끈다
        self._set_first(["AcquisitionFrameRateEnable"], False)

    def set_output_line(self, line: str, source: str = "ExposureActive") -> None:
        """I/O 선 하나를 출력으로 쓰고 무엇을 내보낼지 정한다 (주 카메라 → 보조 카메라 트리거 배선용).

        인자:
            line: 출력으로 쓸 선 이름 (예: 'Line2'. ace 2 는 Line2/Line3 이 GPIO).
            source: 내보낼 신호 (예: 'ExposureActive' = 노출 중 High).
        """
        self._set_first(["LineSelector"], line)
        self._set_first(["LineMode"], "Output")
        self._set_first(["LineSource"], source)

    def software_trigger(self) -> None:
        """소프트웨어 트리거를 한 번 보낸다 (TriggerSource=Software 일 때 한 장 찍힘)."""
        cam = self._require()
        try:
            cam.ExecuteSoftwareTrigger()
        except Exception:
            node = self._node("TriggerSoftware")
            if node is None:
                raise
            node.Execute()

    def set_action_keys(self, device_key: int, group_key: int, group_mask: int) -> None:
        """액션 커맨드를 받을 키를 설정한다 (TriggerSource='Action1' 과 함께 쓴다).

        인자:
            device_key: 장치 키 (PC 가 보내는 명령과 같아야 함).
            group_key: 그룹 키.
            group_mask: 그룹 마스크.
        """
        self._set_first(["ActionSelector"], 1)
        self._set_first(["ActionDeviceKey"], int(device_key))
        self._set_first(["ActionGroupKey"], int(group_key))
        self._set_first(["ActionGroupMask"], int(group_mask))
