# 스테레오 웹 화면 만들기 안내서

작성: 2026-12-14 · 대상: 지금 PC 폴더의 코드 (스테레오·컬러 작업 반영, 커밋 전 상태)

스테레오는 지금 명령줄(`python -m app.cli stereo-guided`)에서 OpenCV 창으로만 쓸 수 있다.
이 문서는 같은 기능을 웹 화면에서 쓰려면 **어느 파일을 어떻게 고치면 되는지**를 순서대로 적은 것이다.
계산·판정·저장 로직(`calib/stereo*.py`, `core/rig.py`, `core/sync.py`)은 이미 완성되어 있어서 손댈 필요가 없다.
새로 만들 것은 거의 전부 `app/` 와 `web/` 쪽이다.

---

## 0. 큰 그림

```
브라우저 (web/index.html + app.js)
  ├─ 모노 탭들 ── /api/...         ── CalibService   (app/service.py, 지금 그대로)
  └─ 스테레오 탭 ─ /api/stereo/...  ── StereoService  (app/stereo_service.py, 새로 만듦)
                                         ├─ StereoRig / FakeStereoRig   (core/rig.py, core/fake_stereo.py)
                                         ├─ StereoSession               (calib/stereo_session.py)
                                         └─ save_stereo_result 등       (calib/stereo_io.py)
공통으로 쓰는 것: app/streaming.py (JPEG 발행·대기·배너·fps), app/guided.render (화면 한 장 그리기)
```

원칙 (HG 님 규칙 그대로):

- 스테레오 코드는 따로 둔다. `CalibService` 안에 `if stereo:` 를 넣지 않는다.
- 두 서비스가 같이 쓸 수 있는 부분은 꺼내서 공유한다. 복사해서 붙이지 않는다.
- 결과 값은 웹에서 보기·다운로드만 한다. 수정·삭제 API 는 만들지 않는다.
- 함수마다 한국어 docstring 을 단다. 카메라 코드는 `core/` 에 둔다.

---

## 1. 만드는 순서

각 단계가 끝날 때마다 `python -m pytest -q` 가 전부 통과하는지 확인하고 다음으로 넘어간다.

| 단계 | 할 일 | 끝났는지 확인 |
|---|---|---|
| W-1 | `app/streaming.py` 분리 (모노 동작 그대로) | 기존 테스트 58개 통과 |
| W-2 | 두 화면 그리기 함수를 CLI 에서 꺼냄 (`stereo_render`) | `stereo-guided --fake` 창이 전과 같음 |
| W-3 | `app/stereo_service.py` (`StereoService`) | 서비스 단위 테스트: 가짜 리그로 10쌍 자동 촬영 → 자동 계산 → 저장 |
| W-4 | `app/server.py` 에 `/api/stereo/...` 경로 + 웹소켓 | TestClient 로 API 흐름 테스트 |
| W-5 | `web/` 스테레오 탭 (연결·라이브·진행) | `serve --fake` 로 브라우저에서 끝까지 |
| W-6 | 결과 탭 (목록·지표·정렬 미리보기) | 결과 열람·다운로드, 수정 API 없음 테스트 |

---

## 2. W-1 `app/streaming.py` (새 파일, 공유)

지금 `CalibService` 안에 섞여 있는 "화면 JPEG 를 만들어 두고 기다리는 쪽에 알리는" 부분을 꺼낸다.

옮길 것 (`app/service.py` 기준):

| 지금 (`CalibService`) | 옮길 곳 (`FramePublisher` 클래스 예시) |
|---|---|
| `_frame_cond`, `_jpeg`, `_jpeg_id`, `_raw` | 같은 이름의 속성 |
| `_publish(vis, raw)` | `publish(vis, raw)` |
| `latest_jpeg()`, `wait_jpeg(after_id, timeout)`, `latest_raw()` | 그대로 |
| `banner`, `_banner_until`, `_set_banner()` | `set_banner()`, `current_banner()` |
| `_fps` 계산 (`_run` 안의 지수 평균) | `tick()` 이 fps 를 갱신 |

그 다음 `CalibService` 는 `self.pub = FramePublisher(jpeg_quality)` 를 갖고, 기존 메서드(`latest_jpeg` 등)는 `self.pub` 에 넘기기만 하는 얇은 함수로 남긴다.
`server.py` 를 안 고쳐도 되고 기존 테스트도 그대로 통과한다.

카메라 연결·끊김·재연결(`_open_camera`, `_on_camera_lost`, `_try_reconnect`)은 모노는 카메라 1대, 스테레오는 리그 1개라서 모양이 조금 다르다.
처음에는 **스테레오 쪽에 따로 작성**하고, 두 코드가 거의 같아지면 그때 공통 함수로 묶는 것을 권한다.
억지로 먼저 묶으면 모노 쪽이 복잡해진다.

## 3. W-2 두 화면 그리기 함수 꺼내기

`app/stereo_cli.py` 의 `run_stereo_guided()` 안에 왼쪽·오른쪽을 그려서 나란히 붙이는 코드가 있다.

```python
vl = render(pair.left,  st.left,  session.view_session("left"),  scale, banner, show_keys=False)
vr = render(pair.right, st.right, session.view_session("right"), scale, None,   show_keys=False)
vis = np.hstack([vl, vr])  # + 안내 문구
```

이 부분을 `stereo_render(pair, st, session, width, banner, show_keys)` 함수로 꺼낸다.
놓을 곳은 `app/guided.py` 옆의 `app/stereo_draw.py` 를 권한다. 그리기 도구 전체를 `app/draw.py` 로 옮기는 일(계획서 §10.3)은 필요해질 때 해도 된다.
CLI 와 웹 서비스가 이 함수 하나를 같이 쓴다.

- 웹용은 `show_keys=False` 로 키 안내(S/SPACE/C/Q)를 빼고, 버튼으로 대신한다.
- 화면 한 장 그리기(`app.guided.render`)는 이미 모노·스테레오가 공유한다. 컬러 프레임도 그대로 받는다.

## 4. W-3 `app/stereo_service.py` (새 파일)

`CalibService` 와 같은 구조로 만들되, 카메라 대신 리그, `GuidedSession` 대신 `StereoSession` 을 쓴다.

### 4.1 상태 (속성)

| 속성 | 뜻 | 모노 대응 |
|---|---|---|
| `rig_profile` | `load_rig(name)` 결과 (`RigProfile`) | `profile` |
| `rig` | 열린 `StereoRig` / `FakeStereoRig` 또는 None | `cam` |
| `session` | `StereoSession` 또는 None | `session` |
| `session_state` | idle / capturing / calibrating / done / stopped | 같음 |
| `last_state` | 마지막 `StereoFrameState` | `last_state` |
| `last_calibration` | 마지막 계산 요약 (baseline, 지표, 합격, 저장 위치) | 같음 |
| `intrinsics` | 모노 결과에서 가져온 `{역할: (K, D)}` (선택) | 없음 |
| `pub` | `FramePublisher` (W-1) | 같음 |
| `_lock` | 세션 상태 보호 (RLock) | 같음 |

### 4.2 메서드

| 메서드 | 하는 일 | 참고할 코드 |
|---|---|---|
| `start()` / `stop()` | 처리 스레드 시작·종료. **리그는 열지 않는다** (아래 5.1) | `CalibService.start/stop` |
| `rigs()` | `list_rigs()` + 각 리그의 카메라 역할·프로파일·시리얼 | `core/rig.py` |
| `connect(rig_name)` | 리그 열기. fake 면 `FakeStereoRig(..., pose_provider=self._fake_pose)` | `CalibService._open_camera`, `cmd_stereo_guided` |
| `disconnect()` | 리그 닫기 | `_close_camera` |
| `_run()` | 처리 루프: `rig.latest_pair()` → `_process(pair)` → `pub.publish()` | `CalibService._run` |
| `_on_rig_lost()` | `rig.stream_error` 가 생기면 (한쪽 케이블·전원 끊김) 리그를 닫고 자동 재연결 예약, 세션은 유지 | `_on_camera_lost`, `_try_reconnect` |
| `_process(pair)` | 세션 중이면 `session.feed(pair)` → `stereo_render`, 아니면 두 화면 미리보기 | `CalibService._process` |
| `start_session(left_result, right_result)` | 모노 결과를 고르면 내부 파라미터로 넘김 → `StereoSession(...)` 생성 | `cmd_stereo_guided`, `_mono_intrinsics` |
| `stop_session()`, `skip()`, `force_capture()` | 각각 `session.skip()`, `session.capture(pair)` | 모노와 같음 |
| `calibrate_now()` | 계산을 **별도 스레드**로 시작 (`_calibrate_worker`) | `CalibService._start_calibration` |
| `_calibrate_worker()` | `session.calibrate()` → `save_stereo_result(...)` → `last_calibration` 갱신 | `stereo_cli._save` |
| `status()` | 웹소켓용 dict: 연결, 리그 정보, 진행, `last_state.to_dict()`, 짝 통계 | `CalibService.status` |
| `results()`, `result_detail()`, `result_path()` | `data/results_stereo/<리그>/` 목록·상세 (`load_stereo_result(verify=True)`) | `CalibService.results` 등 |
| `rectify_preview(rig, version)` | 저장된 결과로 지금 영상을 정렬해서 나란히 + 수평선 | `CalibService._undistort_jpeg`, `calib.stereo.rectify_maps` |

`_mono_intrinsics()` 는 지금 `app/stereo_cli.py` 안에서 argparse 인자를 받는다.
경로 두 개를 받는 함수(`mono_intrinsics(left_path, right_path)`)로 바꿔서 CLI 와 서비스가 같이 쓰게 한다.

### 4.3 가짜 리그 (`--fake`)

CLI 는 세션을 먼저 만들고 `FakeStereoRig(pose_provider=SimulatedHand(session))` 로 넘긴다.
웹은 리그를 먼저 열고 세션은 나중에 시작하므로, 모노의 `_fake_pose` 처럼 **나중에 결정하는 함수**를 넘긴다.

```python
def _fake_pose(self):
    """세션 중이면 가상의 손, 아니면 두 화면 가운데에 보드."""
    if self._fake_hand is not None and self.session_state == "capturing":
        return self._fake_hand()
    return self._idle_pose          # 첫 목표 자세 근처
```

세션을 시작할 때 `self._fake_hand = SimulatedHand(self.session, speed=...)` 로 정한다.

## 5. 주의할 점

### 5.1 카메라는 한 번에 한 곳에서만 열린다

GigE 카메라는 한 프로그램(한 연결)만 제어할 수 있다.
모노 서비스가 카메라를 잡고 있으면 스테레오 리그가 같은 카메라를 열 수 없고, 반대도 마찬가지다.

- 화면에 **모노 / 스테레오 모드**를 두고, 모드를 바꿀 때 다른 쪽을 먼저 끊는다.
- `StereoService.connect()` 는 `CalibService` 가 연결되어 있으면 409 (확인 필요)를 내고, 브라우저가 확인을 받은 뒤 `force=true` 로 다시 보낸다. 이 흐름은 모노의 `ConfirmRequired` 와 같다.
- 서버가 처음 뜰 때 모노가 자동 연결(`auto_connect`)하므로, 스테레오는 자동 연결하지 않는다.

### 5.2 잠금과 멈춤 (가장 중요)

오늘 코드 리뷰에서 고친 문제와 같은 종류다.

- **`session.calibrate()` 는 수 초~수십 초** 걸린다. 처리 스레드나 요청 처리 안에서 직접 부르지 말고, 별도 스레드에서 돌린다. 계산하는 동안 `_lock` 을 잡고 있지 않는다. 시작할 때 쌍 목록만 복사하고 잠금을 푼다.
- **`session.capture(pair)` 도 무겁다.** 두 화면을 정밀 검출(`findChessboardCornersSB`)하므로 2048×1536 에서는 한 쌍에 수백 ms 이상 걸릴 수 있다 (실제 PC 에서 재 볼 것). `_process` 안에서 잠금을 잡은 채 부르면, 그동안 `status()` 가 기다린다.
- `status()` 는 잠금을 짧게 잡고 값만 복사해서 돌려준다.
- 웹소켓은 모노처럼 `await asyncio.to_thread(stereo.status)` 로 부른다. `async def` 안에서 서비스 메서드를 그냥 부르면 서버 전체가 멈춘다.
- 일반 API 는 `def` (async 아님)로 만들면 FastAPI 가 알아서 별도 스레드에서 돌린다. 지금 `server.py` 의 `_call()` 을 그대로 쓴다.

### 5.3 대역폭 (카메라 → PC, PC → 브라우저)

- **카메라 → PC**: 두 대가 한 줄(PoE 스위치 1포트)을 나눠 쓰면 15 fps 이하로 둔다 (`BayerRG8` 2048×1536 은 한 대에 약 47 MB/s). 카메라마다 전용 포트면 여유가 있다. 패킷이 깨지면 `gige.inter_packet_delay` 를 올린다.
- **PC → 브라우저**: 두 화면을 **한 장으로 붙인 JPEG 스트림 하나**를 권한다. 예를 들어 화면당 550 px, 합쳐서 1100 px 로 하면 모노와 같은 크기다.
  - 짝이 맞는 두 화면이 항상 같은 순간으로 보이고, `<img>` 하나와 `/api/stereo/stream.mjpg` 하나로 끝난다.
  - 왼쪽·오른쪽을 따로 스트림하면 두 연결의 시점이 어긋나 보이고 대역폭도 늘어난다.
- 원본 해상도 영상을 브라우저로 보내지 않는다. 저장은 서버(PC) 폴더에만 한다.

### 5.4 짝 맞추기 (pairing)

- `rig.latest_pair()` 는 짝이 안 맞으면 `None` 을 돌려준다. 처리 루프는 이때 잠깐 기다렸다 다시 본다 (모노의 `frame is None` 처리와 같음).
- 같은 쌍을 두 번 처리하지 않도록 `pair.pair_id` 로 확인한다 (모노의 `fid == last_id`).
- `status()` 에 짝 통계를 넣어 화면에 보여 준다. `rig.pairer.stats()` 의 짝 수(`pairs`)·버린 수(`rejected`)·허용 시각 차(`max_dt_ms`)와, 동기 방식(hardware / action / software)이다. 마지막 쌍의 실제 시각 차는 `last_state.dt_ms` 에 있다.
  소프트웨어 짝짓기는 시각이 완전히 같다고 보장하지 못하므로, 화면에 "정지 상태에서만 촬영" 안내를 띄운다.
- `StereoFrameState.dt_ok` 가 False 면 촬영하지 않는다. 그 이유를 안내 문구로 보여 준다 (이미 `hints` 에 들어 있음).

### 5.5 캐시

- `/`, `/static/*` 화면 파일은 지금 미들웨어(`no_cache_web`)가 `no-cache` 를 붙인다. 스테레오 화면을 `web/` 안에 두면 따로 할 일이 없다.
- 새 JPEG·MJPEG 응답에는 모노처럼 `headers={"Cache-Control": "no-store"}` 를 꼭 붙인다.
- 새 JS 파일을 추가하면 `index.html` 에서 `/static/stereo.js` 처럼 같은 경로 아래로 불러온다.

### 5.6 기타

- 프레임은 컬러 카메라면 (H, W, 3) 이다. 그리기·JPEG 는 그대로 되고, 판정은 내부에서 흑백으로 바꾼다. 따로 할 일은 없다.
- `app/server.py`, `app/service.py`, `app/cli.py`, `web/*`, `tests/test_server.py` 는 줄 끝이 CRLF 다. 편집기가 줄 끝을 바꾸지 않게 한다. 바뀌면 git diff 가 파일 전체로 나온다.
- 결과 폴더 키는 시리얼이 아니라 리그 이름이다 (`data/results_stereo/<리그>/<버전>/`).

## 6. W-4 `app/server.py` 경로

`create_app(service=None, stereo_service=None, ...)` 에 스테레오 서비스를 받게 하고, `lifespan` 에서 두 서비스를 같이 `start()` / `stop()` 한다.
`cmd_serve` (`app/cli.py`) 와 `run()` 은 `StereoService(fake=args.fake, ...)` 를 만들어 넘긴다.
경로가 많아지면 `app/stereo_routes.py` 에 `APIRouter` 로 모아 `app.include_router(...)` 하는 방식이 깔끔하다.

| 메서드 | 경로 | 서비스 메서드 | 비고 |
|---|---|---|---|
| GET | `/api/stereo/rigs` | `rigs()` | 리그 목록·카메라 역할 |
| POST | `/api/stereo/connect` | `connect(rig, force)` | 모노 연결 중이면 409 |
| POST | `/api/stereo/disconnect` | `disconnect()` | |
| GET | `/api/stereo/frame.jpg` | `pub.latest_jpeg()` | `no-store` |
| GET | `/api/stereo/stream.mjpg` | `pub.wait_jpeg()` 반복 | 모노 `stream()` 복사 대신 공통 생성기 함수로 |
| POST | `/api/stereo/session/start` | `start_session(left_result, right_result)` | 모노 결과 선택은 선택 사항 |
| POST | `/api/stereo/session/stop` · `/skip` · `/capture` | 각 메서드 | |
| POST | `/api/stereo/calibrate` | `calibrate_now()` | 바로 돌려주고 계산은 뒤에서 |
| GET | `/api/stereo/session/images/{name}` | 쌍 썸네일 | 이름 형식 검사 (경로 탈출 방지) |
| WS | `/ws/stereo/status` | `status()` | `asyncio.to_thread` 필수 |
| GET | `/api/stereo/results` | `results()` | |
| GET | `/api/stereo/results/{rig}/{version}` | `result_detail()` | 무결성 검사 결과 포함 |
| GET | `.../files/{name}`, `.../download.zip` | `result_path()` | 모노와 같은 방식 |
| GET | `.../rectify.mjpg` | `rectify_preview()` | 정렬 + 수평선 실시간 |

**만들지 않는 것**: PUT / PATCH / DELETE. 결과 값을 바꾸는 경로는 없어야 한다.

MJPEG 생성기와 결과 파일·zip 응답은 모노 코드와 거의 같다. 복사하지 말고 `server.py` 안의 작은 함수(예: `mjpeg_response(wait_fn, request, max_frames)`)로 꺼내 둘 다 쓰게 한다.

## 7. W-5 `web/` 화면

| 파일 | 바꿀 것 |
|---|---|
| `index.html` | 상단 탭에 **스테레오** 추가 (`data-tab="stereo"`). 안에 영상 `<img id="stereoStream">` 하나, 오른쪽 카드 4개: ① 리그 선택·연결 ② 1단계 내부 파라미터 ③ 2단계 쌍 촬영 ④ 판정·안내 |
| `app.js` (또는 새 `stereo.js`) | 모노의 `api()`, `act()`, `toast()`, `esc()`, `fmt()` 를 그대로 쓰고, 스테레오 전용 `loadRigs()`, `connectStereoWs()`, `renderStereoStatus(s)`, `loadStereoResults()`, `showStereoResult()` 를 추가 |
| `style.css` | 판정 칩을 왼쪽/오른쪽 두 줄로 보여 줄 스타일 정도 |

화면 흐름 (계획서 §6):

1. **리그 선택·연결**: 리그 드롭다운 → 연결. 연결되면 왼쪽·오른쪽 시리얼, 동기 방식, 짝 시간 차, 버린 프레임 수를 보여 준다. 처음 연결했을 때 "왼쪽 렌즈를 손으로 가려 보세요"로 좌우가 바뀌지 않았는지 확인하게 한다.
2. **1단계 내부 파라미터**: 카메라별로 기존 모노 결과를 고른다. `/api/results` 목록에서 시리얼이 같은 것만 보여 준다. 고르지 않으면 쌍 사진으로 함께 계산한다. 상태는 "재사용 / 함께 계산"으로 표시한다.
3. **2단계 쌍 촬영**: 시작·중지·건너뛰기·강제 촬영·지금 계산 버튼, 진행 막대(n / target_pairs), 판정 칩 2줄(왼쪽·오른쪽 × 위치·기울기·수평·정지·선명) + 시각 차, 안내 문구, 거리 3단계 표시.
4. **완료**: 영상 위에 결과 요약(베이스라인, 합격/불합격)을 띄운다. 모노의 `_done_panel` 과 같다.

웹소켓 메시지 모양은 `StereoFrameState.to_dict()` 가 이미 정해 두었다 (`left`, `right`, `dt_ms`, `dt_ok`, `order_px`, `hints`, `all_ok`). 이것을 그대로 그리면 된다.

## 8. W-6 결과 화면 (보기 전용)

- 목록: 리그·버전·날짜·베이스라인·합격 여부·무결성(✓/✗).
- 상세: K1·D1·K2·D2·R·T 표, 베이스라인(mm)·두 카메라 사이 각도, 검증 지표 5개 표(값 / 기준 / 합격), 쌍별 오차 그래프(모노 `errorChart` 재사용), 경고 문구(`report.warnings`), 사용한 모노 결과(버전·해시).
- 정렬 미리보기: 지금 영상을 정렬해서 나란히 놓고 수평선 여러 줄을 겹쳐 그린다. 같은 점이 같은 선 위에 있으면 정상이다.
- 다운로드: `stereo.yaml`, `report.json`, `left.yaml` / `right.yaml` (ROS), zip.
- 편집 기능은 넣지 않는다. 무결성 검사가 실패한 결과는 회색으로 보여 주고 "사용" 버튼을 막는다.

## 9. 테스트 (가짜 스테레오 리그)

`tests/test_stereo_web.py` 를 새로 만든다. `tests/test_server.py` 의 방식을 그대로 따른다.

| 테스트 | 확인할 것 |
|---|---|
| 연결·스트림 | `/api/stereo/connect` (fake) → `frame.jpg` 가 JPEG, 가로가 두 화면 합친 크기 |
| 카메라 충돌 | 모노 연결 중 스테레오 연결 → 409, `force=true` 면 모노가 끊기고 스테레오 연결 |
| 전체 흐름 | 세션 시작 → 가상의 손으로 `target_pairs` 쌍 자동 촬영 → 자동 계산 → `results_stereo` 에 저장, 베이스라인이 정답과 3 mm 이내 |
| 멈춤 없음 | 계산 중에도 `/ws/stereo/status` 가 1초 안에 응답 |
| 결과 보기 전용 | PUT/PATCH/DELETE 가 404/405, 파일을 바꾸면 무결성 ✗ |
| 경로 탈출 | `images/..%2F...`, `files/..%2F..` 가 404 |

속도를 위해 시험용 작은 카메라·리그 설정을 쓴다. `tests/test_stereo.py` 의 `cfgdir` 픽스처(960×720, `test_rig`)를 그대로 가져오면 된다.
웹 서비스 테스트는 `fake_speed` 를 올리고 `target_pairs` 를 10 정도로 줄인다.

브라우저 확인은 `python -m app.cli serve --fake` 로 서버를 띄우고 스테레오 탭에서 끝까지 진행해 본다.

## 10. 작업량 감 (참고)

| 단계 | 대략 |
|---|---|
| W-1 streaming 분리 | 반나절 |
| W-2 그리기 함수 | 1시간 |
| W-3 서비스 | 1~2일 (가장 큼) |
| W-4 경로 | 반나절 |
| W-5 화면 | 1~2일 |
| W-6 결과 화면 | 1일 |
| 테스트 | 각 단계에 포함 |

막히는 곳이 있으면 단계 이름(W-3 등)과 함께 물어보면 그 부분만 같이 보겠다.
