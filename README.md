# basler_calib_auto

Basler acA2500-14gm 카메라 캘리브레이션 자동화 프로그램. 자세한 설계는 [PLAN.md](PLAN.md) 참고.

**처음 설치하고 쓰는 방법은 [사용설명서 (docs/MANUAL.md)](docs/MANUAL.md)를 보세요.** 카메라 네트워크 설정, 촬영 순서, 다른 기기에서 접속하기, 문제 해결이 들어 있습니다.

## 설치 (Windows)

```bat
cd E:\project\snap_\basler_calib_auto
py -3 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## 폴더 구조

```
config/          설정 (사람이 수정)
  app.yaml         활성 카메라 프로파일 / 보드 선택
  cameras/         카메라별 프로파일 (카메라를 바꾸면 여기에 파일 추가)
  rigs/            스테레오 리그 설정 (왼쪽/오른쪽 카메라 시리얼, 설계 간격·각도, 동기 방식)
  boards/          체커보드 사양 (A4 9x6 코너, 25 mm 기본값)
  calibration.yaml 자동 촬영 / 이상치 제거 / 합격 기준
core/            카메라 관련 코드 전부 (카메라 공통 부모 base.py, pypylon 래퍼 camera.py, FakeCamera,
                 프로파일 로더, 카메라 검색/선택, 카메라 묶음 공통 부모 group.py,
                 스테레오 리그 rig.py / 동기화 sync.py / 가짜 스테레오 리그 fake_stereo.py,
                 멀티 카메라(최대 8대) multi.py)
calib/           캘리브레이션 알고리즘 (검출, 계산, 이상치 제거, 결과 저장, 보드 PDF)
                 화면 판정 view_check.py 는 모노·스테레오 공용, 스테레오는 stereo*.py
app/cli.py       명령줄 도구 (스테레오 명령은 app/stereo_cli.py)
app/server.py    웹 서버 (FastAPI): API 경로
app/service.py   웹 서버의 중심: 카메라 단독 점유, 프레임 처리 스레드, 프로파일 선택. 나머지 일은 아래 객체에 맡긴다 (app/delegation.py)
app/mono_results.py  모노 결과 조회·왜곡 보정 영상, app/acquisition.py 노출·게인, app/mono_view.py 화면 그리기
app/session_controller.py  모노 가이드 촬영 세션 (시작·중지·다시 찍기·계산·저장), app/errors.py 웹 오류 종류
app/multiview_*.py  멀티 뷰 (카메라 최대 8대 격자 화면), 격자 합성은 app/grid.py
app/device_modes.py 모노·스테레오·멀티 뷰 사이 카메라 점유 전환
app/camera_hub.py   카메라 한 대 연결·끊김·자동 재연결 (모노 서비스가 사용)
app/mono_routes.py  모노 API 라우터 (스테레오·멀티 뷰도 각자 *_routes.py)
app/annotate_*.py   라벨링 웹 API, app/auth*.py 로그인·역할
app/modules.py      서버와 함께 켜고 끄는 모듈 목록 (모노·스테레오·멀티 뷰·MAVS). 새 모듈은 app/server.py 에서 등록
app/model_*.py      3D 모델 조회 (MAVS 결과 폴더를 읽기만 함)
app/modeling_*.py   MAVS 모델링 실행 (장면 목록·요청 큐·예열), 프로세스 연결은 app/mavs_process.py
annotate/        라벨링 (카메라와 무관): 도형 shapes.py, 라벨 정의 schema.py, 작업·검수 workflow.py,
                 데이터셋 저장·COCO 내보내기 dataset.py
config/labels/   라벨 카테고리·도형·추가 정보 정의
web/             웹 화면 (HTML/CSS/JS, 빌드 도구 없음). web/vendor/three 는 three.js 0.188.0 (MIT)
tests/           합성 이미지 테스트 (카메라 불필요)
data/            캡처 이미지, 결과 (git 제외)
```

## 사용법

```bat
.venv\Scripts\python -m app.cli profile                 :: 프로파일 / 근사 카메라 행렬 확인
.venv\Scripts\python -m app.cli board-pdf               :: A4 체커보드 PDF 생성 (100% 인쇄)
.venv\Scripts\python -m app.cli devices                 :: 카메라 검색
.venv\Scripts\python -m app.cli grab                    :: 한 장 촬영 (--fake: 카메라 없이)
.venv\Scripts\python -m app.cli capture                 :: 미리보기, SPACE 저장, Q 종료
.venv\Scripts\python -m app.cli guided                  :: 가이드 화면 + 기울기 감지 자동 촬영 (--fake: 시뮬레이션)
.venv\Scripts\python -m app.cli calibrate --images data\captures\<폴더>
.venv\Scripts\python -m pytest -q                       :: 테스트
```

카메라 없이 전체 흐름 확인:

```bat
.venv\Scripts\python -m app.cli synth --n 25 --out data\synth\demo
.venv\Scripts\python -m app.cli calibrate --images data\synth\demo
```

pylon 카메라 에뮬레이터로 core.Camera(pypylon 경로) 확인:

```bat
set PYLON_CAMEMU=1
.venv\Scripts\python -m app.cli devices
```

## 가이드 자동 촬영 (`guided`)

- 주황 점선: 다음에 보드를 놓을 위치와 기울기 (기울임 목표는 사다리꼴). 3x3 위치 x 5포즈(정면, 왼쪽/오른쪽/위쪽/아래쪽을 약 30° 멀리)
- 청록 실선: 지금 검출된 보드. 조건을 모두 만족하면 초록색으로 바뀌고 자동 촬영
- 자동 촬영 조건: 겹침(IoU) ≥ 0.6, 기울기 차이 ≤ 10°, 화면 회전 ≤ 30°, 약 0.3초 정지(코너 이동 < 4 px), 선명도
- 그림 안내: 옮길 방향은 보드 중심에서 목표로 향하는 주황 화살표 하나, 기울일 때는 뒤로 밀 모서리를 빨강("뒤로"), 반대쪽을 초록("앞으로")으로 표시
- 왼쪽 위: 상태 칩(위치/기울기/수평/정지/선명), 짧은 안내 한 줄, 기울기 게이지(청록 점을 주황 원 안으로). 오른쪽 아래: 진행 지도
- 목표 장수(25장)에 도달하면 자동으로 캘리브레이션 + 이상치 제거. 빼면 비는 영역이 생기면 그 목표를 빨간색으로 표시해 재촬영
- 키: S 건너뛰기, SPACE 강제 촬영, C 지금 캘리브레이션, Q 종료
- 기준값은 `config/calibration.yaml` 의 `guide`, `capture` 에서 조정
- 판정 로직은 `calib/capture_policy.py` (UI 와 분리, 웹 화면도 같은 로직 사용)

## 웹 화면 (`serve`)

```bat
.venv\Scripts\python -m pip install -r requirements.txt     :: fastapi, uvicorn 추가됨
.venv\Scripts\python -m app.cli serve --fake                 :: 임시 카메라 목록만 (실제 카메라 검색 안 함)
.venv\Scripts\python -m app.cli serve                        :: 실제 카메라 검색 + 임시 카메라 목록
```

브라우저에서 `http://localhost:8000` (다른 PC 에서는 `http://<이 PC IP>:8000`, Windows 방화벽에서 8000 포트 허용 필요).

- **촬영 탭**: 카메라 선택 → 연결 → 촬영 시작. 영상 위 가이드는 OpenCV 창(`guided`)과 같다. 목표 장수가 차면 자동으로 캘리브레이션하고 결과를 저장한다. 건너뛰기 / 강제 촬영 / 지금 캘리브레이션 버튼.
- **카메라 목록**: pylon 으로 찾은 실제 카메라 + `config/app.yaml` 의 `placeholder_cameras`(임시 항목, 기본은 비어 있음). 임시 항목을 고르면 합성 영상(가상의 손이 가이드를 따라감)이 나온다. `serve --fake` 로 실행하고 임시 항목이 없으면 '연습용 가상 카메라'(FAKE-0001) 하나가 나온다.
- **결과 탭** (조회 전용): 버전 목록, K / 왜곡 계수 / RMS / 사진별 오차 그래프 / 제거된 사진 / 사용한 설정, 무결성(변경 감지) 표시. 할 수 있는 동작은 "이 버전을 사용"(`data/results/<시리얼>/active.json`), 다운로드(zip, calibration.yaml), 왜곡 보정 미리보기뿐이다. 수정/삭제 API 는 없다.
- **설정 탭**: 바꿀 수 있는 값은 노출·게인(카메라에 바로 적용해 보고 저장하면 `config/cameras/<이름>.yaml` 에 기록)와 체커보드의 안쪽 코너 수·칸 크기(저장하면 `config/boards/<이름>.yaml` 에 기록, 다음 촬영부터 적용). 파일의 주석은 그대로 남는다. 센서·렌즈·전송 사양과 합격 기준은 조회 전용이고 YAML 파일에서 고친다.
- 서버 설정은 `config/app.yaml` 의 `server` (host, port, 영상 크기, JPEG 품질, 자동 연결).
- 주요 API: `GET /api/camera/devices`, `POST /api/camera/connect`, `GET /api/stream.mjpg`, `POST /api/session/start|stop|skip|capture`, `POST /api/calibrate`, `WS /ws/status`, `GET /api/results`, `GET /api/results/{시리얼}/{버전}`. 전체 목록은 `http://localhost:8000/docs`.

## 스테레오 (웹 화면 + 명령줄)

웹: `python -m app.cli serve [--fake]` 후 **스테레오** / **스테레오 결과** 탭. 사용 순서는 `docs/STEREO_TEST_MANUAL.md`. 아래는 명령줄 방식.

설계와 검증 기준은 `docs/STEREO_PLAN.md`. 리그 설정은 `config/rigs/<이름>.yaml` (기본: `app.yaml` 의 `active_rig`).

```bat
.venv\Scripts\python -m app.cli stereo-guided --fake          :: 두 화면 가이드 + 자동 촬영 시뮬레이션 → 계산 → 저장
.venv\Scripts\python -m app.cli stereo-guided                 :: 실제 리그 (rigs/*.yaml 의 시리얼로 좌우 확인)
.venv\Scripts\python -m app.cli stereo-synth --n 20 --out data\stereo_synth\demo
.venv\Scripts\python -m app.cli stereo-calib --pairs data\stereo_synth\demo
.venv\Scripts\python -m app.cli stereo-pairs --scene scene_001 --pattern both   :: 체커보드 없이 동기 원본 쌍 + capture.yaml 저장 (3D 복원 입력, 웹 스테레오 탭에서도 가능)
:: 카메라별 내부 파라미터를 모노 결과로 쓰려면 --left-result / --right-result 에 모노 결과 폴더를 준다
```

결과는 `data/results_stereo/<리그 이름>/<날짜_시간>/` 에 모노와 같은 규칙(새 버전, 읽기 전용, 해시)으로 저장된다:
`stereo.yaml` (K1, D1, K2, D2, R, T, E, F, R1, R2, P1, P2, Q), `report.json` (검증 지표, 쌍별 오차), `left.yaml` / `right.yaml` (ROS camera_info 형식).

## 멀티 뷰 (카메라 최대 8대 동시 보기)

웹: `python -m app.cli serve [--fake]` 후 **멀티 뷰** 탭. 카메라를 골라 연결하면 1 / 2 / 4 / 6 / 8 칸 격자로 보여준다
(3대 → 4칸). 칸마다 자기 카메라 프로파일을 쓰고, 노출·게인은 지금 연결에만 바꿀 수 있다. 설정은 `config/app.yaml` 의 `multiview`.
프레임 속도와 패킷 간 지연은 카메라 기종과 대수에 맞춰 프레임이 깨지지 않는 최대로 자동 설정된다 (모노·스테레오 포함, `core/frame_speed.py`).
칸마다 따로 실행·정지하고, 실행 방식(연속 / 주기 촬영 / 수동 한 장 / 외부 신호)과 시작 지연을 다르게 줄 수 있다
(각 칸 위 버튼, 칸 설정 → 실행). 트리거로 찍는 칸은 찍힐 때마다 데이터셋에 자동 저장할 수 있다.
구조와 앞으로의 확장 계획은 `docs/EXTENSIBILITY.md`.

## 라벨링 (저작도구)

멀티 뷰 탭 **데이터셋에 저장** 으로 칸별 원본을 모은 뒤 **라벨링** 탭에서 사각형·다각형·키포인트 라벨을 달고,
검수 요청 → 1차 승인 → 2차 승인(또는 반려) 순서로 검수한다. 완료된 사진은 COCO JSON 으로 내보낸다.
라벨 정의는 `config/labels/default.yaml`, 저장 위치는 `data/dataset/`. 여러 사람이 쓸 때는
`python -m app.cli user add 이름 --role worker|reviewer|admin` 으로 사용자를 만들고 `config/app.yaml` 의 `auth.enabled: true`.

## 3D 모델 (MAVS 모델링과 결과 보기)

**3D 모델** 탭에서 원본 장면과 설정을 고르고 **모델링 실행**을 누르면, 끝난 뒤 결과가 바로 열린다.

- 장면은 스테레오 탭에서 저장한 원본 쌍(`data/mavs_data/sessions/`)과 MAVS 폴더의 `capture.yaml` 이 있는 폴더다.
- 설정: **자동**은 실제 촬영이면 정밀, 합성 장면이면 기본. **정밀**은 공구 윤곽·곡면까지, **기본**은 반구·육면체·관통홀 판만.
- 서버가 시작되면 MAVS 를 별도 프로세스(`python -m mavs worker`, MAVS 자신의 `.venv`)로 켜고 한 장면으로 예열한다.
  다른 탭은 예열을 기다리지 않는다. 프로세스가 도중에 끝나면 다음 실행 때 다시 켠다. 서버를 끄면 함께 꺼진다.
- 요청은 하나씩 차례로 처리하고 결과는 `<models.root>/web/<장면>_<날짜_시간>/` 에 새로 만든다.
- 설정은 `config/app.yaml` 의 `modeling` (`enabled: false` 면 MAVS 를 켜지 않는다).
- API: `GET /api/modeling` (상태·최근 작업), `GET /api/modeling/scenes`, `POST /api/modeling/jobs` `{"scene": ..., "preset": "auto"}`.

명령줄로 만든 결과도 내보내면 같은 탭에 나온다.

```bat
:: MAVS 폴더에서 (step 은 python -m pip install -r requirements-cad.txt 설치 필요)
python -m mavs export outputs\<결과 폴더> --format glb stl step
```

- 3D 화면 아래에 모델을 만든 좌우 원본 사진이 나온다. 누르면 크게 보고 원본 파일을 받을 수 있다. 웹에서 만든 결과는
  `origin.json` 에 장면을 적어 두고, 기록이 없는 결과는 이름이 같은 장면이 하나일 때만 찾는다.
  API: `GET /api/models/{모델}/originals`, `GET /api/models/{모델}/originals/left|right?w=1200` (`w` 를 빼면 원본 파일).
- 회전·확대, 원본 색 / 물체별 색 / 측정·추정 구분 보기, 물체를 누르면 추정 치수와 STEP 받기.
- 찾는 폴더는 `config/app.yaml` 의 `models.root` (기본 `../MAVS/outputs`, 아래 3단계까지). 바꾸면 서버를 다시 시작한다.
- API: `GET /api/models`, `GET /api/models/{모델}`, `GET /api/models/{모델}/files/{파일}` (조회 전용, `scene.json` 에 적힌 파일만).

## 결과

- `data/results/<카메라 시리얼>/<날짜_시간>/` 에 버전별로 저장 (덮어쓰지 않음)
  - `calibration.yaml` : 카메라 행렬, 왜곡 계수 (OpenCV FileStorage 형식)
  - `report.json` : 사진별 오차, 제거된 사진, 반복 기록, 사용한 프로파일/보드
  - `manifest.json` : 파일 해시. 결과 파일을 손으로 고치면 불러올 때 오류
- 재투영 오차가 큰 사진은 자동으로 빼고 다시 계산하며, 뺀 사진은 원본 폴더의 `rejected/` 로 옮긴다.

웹 화면에는 로그인 기능이 없으므로, 모르는 사람이 있는 네트워크에서는 `serve --host 127.0.0.1` 로 이 PC 에서만 접속하게 한다.
