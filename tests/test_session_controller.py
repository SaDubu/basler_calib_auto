"""SessionController 분리 확인: CalibService 의 세션 메서드·속성이 그대로 동작하고 상태가 한 곳(sessions)에 있는지."""
import time

from app.errors import ConflictError as ErrConflict
from app.errors import ServiceError as ErrService
from app.service import SESSION_CAPTURING, SESSION_IDLE, SESSION_STOPPED, CalibService, ConflictError, ServiceError
from app.session_controller import SessionController


def test_service_delegates_session_to_controller(tmp_path):
    """세션 시작·중지·상태가 SessionController 에 들어가고, 예전 이름(svc.session_state 등)으로도 읽고 쓸 수 있다.

    인자:
        tmp_path: 파일을 쓸 임시 폴더 (pytest).
    """
    assert ServiceError is ErrService and ConflictError is ErrConflict   # 예전 import 경로 유지
    svc = CalibService(fake=True, data_root=tmp_path, auto_connect=True)
    svc.start()
    try:
        assert isinstance(svc.sessions, SessionController) and svc.sessions.host is svc
        t0 = time.time()
        while svc.cam is None and time.time() - t0 < 10:
            time.sleep(0.05)
        assert svc.session_state == SESSION_IDLE
        svc.start_session()
        assert svc.session is svc.sessions.session and svc.session_state == SESSION_CAPTURING
        assert svc.sessions.busy and svc.status()["session"]["dir"] == str(svc.session.out_dir)
        try:
            svc.sessions.start_session()
            raise AssertionError("촬영 중에 두 번째 세션이 시작됨")
        except ServiceError:
            pass
        svc.stop_session()
        assert svc.sessions.session_state == SESSION_STOPPED and not svc.sessions.busy
        svc.session_state = SESSION_IDLE                 # 예전 이름으로 쓰면 controller 값이 바뀐다
        assert svc.sessions.session_state == SESSION_IDLE
        svc._reset_session()
        assert svc.session is None and svc.last_calibration is None
    finally:
        svc.stop()
