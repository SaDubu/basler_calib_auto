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
  boards/          체커보드 사양 (A4 9x6 코너, 25 mm 기본값)
  calibration.yaml 자동 촬영 / 이상치 제거 / 합격 기준
core/            카메라 관련 코드 전부 (pypylon 래퍼, FakeCamera, 프로파일 로더, 카메라 검색/선택)
calib/           캘리브레이션 알고리즘 (검출, 계산, 이상치 제거, 결과 저장, 보드 PDF)
app/cli.py       명령줄 도구
app/server.py    웹 서버 (FastAPI): API 경로
app/service.py   웹 서버의 중심: 카메라 단독 점유, 프레임 처리 스레드, 세션/결과 관리
web/             웹 화면 (HTML/CSS/JS, 빌드 도구 없음)
Dockerfile, docker-compose.yml   서버 배포용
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
- 판정 로직은 `calib/capture_policy.py` (UI 와 분리, 웹 UI 에서도 재사용 예정)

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
- **설정 보기 탭**: 프로파일·보드·기준값 조회, 사용할 프로파일 선택 (값 수정은 YAML 파일에서).
- 서버 설정은 `config/app.yaml` 의 `server` (host, port, 영상 크기, JPEG 품질, 자동 연결).
- 주요 API: `GET /api/camera/devices`, `POST /api/camera/connect`, `GET /api/stream.mjpg`, `POST /api/session/start|stop|skip|capture`, `POST /api/calibrate`, `WS /ws/status`, `GET /api/results`, `GET /api/results/{시리얼}/{버전}`. 전체 목록은 `http://localhost:8000/docs`.

## 서버 배포 (Docker, Linux 서버)

```sh
docker compose up -d --build      # 기본은 임시 카메라만 (BCA_ARGS=--fake)
```

- GigE 카메라 검색을 위해 `network_mode: host` 로 실행한다 (Linux). 서버가 카메라와 같은 네트워크(L2)에 있어야 한다.
- `config/` 와 `data/` 는 호스트 폴더를 연결한다 (설정은 호스트에서 수정, 결과는 컨테이너를 지워도 남음).
- 실제 카메라를 쓸 때는 `docker-compose.yml` 의 `BCA_ARGS` 를 `""` 로 바꾼다.
- 현재 인증 기능은 없다. 사내망에서만 쓰거나, 외부에 열 때는 앞단에 로그인(리버스 프록시 등)을 둔다.

## 결과

- `data/results/<카메라 시리얼>/<날짜_시간>/` 에 버전별로 저장 (덮어쓰지 않음)
  - `calibration.yaml` : 카메라 행렬, 왜곡 계수 (OpenCV FileStorage 형식)
  - `report.json` : 사진별 오차, 제거된 사진, 반복 기록, 사용한 프로파일/보드
  - `manifest.json` : 파일 해시. 결과 파일을 손으로 고치면 불러올 때 오류
- 재투영 오차가 큰 사진은 자동으로 빼고 다시 계산하며, 뺀 사진은 원본 폴더의 `rejected/` 로 옮긴다.

## 아직 안 된 것 (다음 단계)

- Docker 이미지 실제 빌드/서버 시험
- 웹 접속 인증 (필요 시)
