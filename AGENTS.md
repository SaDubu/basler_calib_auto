# basler_calib_auto 개발 원칙

이 저장소에서 새 기능을 만들거나 기존 코드를 수정할 때는 현재 계층을 유지하고 객체지향적으로 설계한다. 작업 전 관련 클래스와 호출부, 테스트를 확인한다.

## 책임과 의존 방향

- 웹 요청은 `web/`에서 `app/*_routes.py`로 전달한다. 라우터는 요청과 응답을 다루고 업무 상태와 처리 순서는 담당 서비스가 관리한다. 서비스 조립과 의존성 주입은 `app/server.py`의 `create_app()`에서 한다.
- 카메라 연결과 스트림은 `core/`에서 관리한다. 모노·스테레오·멀티 뷰의 장치 점유 전환은 `ModeArbiter`를 통한다. 보정과 촬영 판정은 `calib/`, 라벨링은 `annotate/`에 둔다. 두 패키지는 서로 독립적으로 유지하고 `core/`에서 상위 계층을 참조하지 않는다.
- 스테레오 취득과 짝짓기는 `StereoRig`와 `FramePairer`, 촬영 흐름은 `StereoService`, 가이드 촬영 상태와 판정은 `calib.stereo_session.StereoSession`이 맡는다.

## 기능 확장

- 상태와 수명 주기가 있는 기능은 책임이 분명한 객체로 캡슐화한다. 기존 객체의 조합을 우선하고 교체 가능한 구현에는 프로젝트의 공통 인터페이스와 등록 방식을 활용한다. 상태 없는 수치 계산은 작은 순수 함수로 유지할 수 있다.
- 새 카메라는 `CameraBase`, 카메라 묶음은 `CameraGroup`을 기준으로 설계한다. 멀티 뷰 실행 방식은 `RunMode`와 `@register_mode`로 추가하고 실행 일정은 `SlotScheduler`, 자동 저장은 `AutoSaver`가 관리한다.
- 라벨 도형은 `Shape`와 `@register_shape`, 결과 조회는 `ResultRepository`의 모노·스테레오 구현을 활용한다. 새 동작을 여러 서비스의 조건문에 중복하지 않는다.
- MAVS로 전달할 원본 쌍은 `calib/raw_pairs.py`의 저장 규약을 따른다. 좌우 순서, 보정 버전·해시, 원본 영상과 `capture.yaml`의 대응을 유지한다. 변경 시 `tests/test_raw_pairs.py`와 관련 서비스 테스트로 확인하고 필요하면 MAVS 입력 호환성도 검증한다.
