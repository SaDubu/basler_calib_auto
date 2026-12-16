# 사용설명서: Basler 카메라 캘리브레이션 자동화

이 문서는 이 프로그램을 **새 PC에 처음 설치해서 쓰는 사람**을 위한 설명서입니다. 설치, 카메라 연결과
네트워크 설정, 촬영, 결과 확인, 다른 기기에서 화면을 보는 방법, 문제 해결까지 순서대로 설명합니다.
IP 주소·어댑터 이름은 모두 예시이니 자기 PC에 맞게 바꿔서 쓰세요.
설계와 내부 구조는 [PLAN.md](../PLAN.md), 명령어 요약은 [README.md](../README.md)를 참고하세요.

---

## 1. 준비물

| 항목 | 내용 |
|---|---|
| 카메라 | Basler GigE 카메라 (기본 프로파일: acA2500-14gm, 2592×1944, 흑백) |
| 렌즈 | C-mount 렌즈. 초점거리(mm)를 알아 두세요 (렌즈 몸통에 적혀 있음) |
| 전원 | PoE 인젝터(802.3af) 또는 PoE 스위치. 카메라 전용 전원 어댑터가 있으면 그것도 가능 |
| 케이블 | Cat5e 이상 랜 케이블 |
| PC | Windows 10/11. **카메라 전용 유선 랜 포트** 1개 (인터넷은 Wi-Fi나 다른 랜 포트로) |
| 체커보드 | 이 프로그램으로 만든 PDF를 **100% 크기로 인쇄**해서 평평하고 단단한 판에 붙인 것 |

보드는 인쇄 후 반드시 자로 재 보세요. 보드에 있는 100mm 눈금이 정확히 10cm여야 합니다.
다르면 `config/boards/checker_default.yaml`의 `square_mm`를 실제 칸 크기로 고칩니다.

---

## 2. 설치 (새 PC에서 처음 한 번)

### 2-1. 필요한 프로그램

1. **Python 3.12** (64비트): https://www.python.org/downloads/ 에서 설치. 설치 화면에서 "Add python.exe to PATH"를 체크합니다.
2. **Git**: https://git-scm.com/download/win (또는 저장소를 zip으로 받아도 됩니다)
3. **pylon Camera Software Suite** (권장): Basler 홈페이지 다운로드 센터에서 Windows용 설치.
   카메라 IP를 바꾸는 *pylon IP Configurator*, 영상을 확인하는 *pylon Viewer*, GigE 성능 드라이버, 방화벽 예외가 함께 설치됩니다.
   이 프로그램 자체는 pylon 없이도 카메라를 찾을 수 있지만, 처음 카메라 IP를 맞출 때 IP Configurator가 거의 필수입니다.

### 2-2. 프로그램 받기와 설치

원하는 폴더(아래 예시는 `C:\work`)에서 PowerShell을 열고 실행합니다.

```powershell
cd C:\work
git clone https://github.com/SaDubu/basler_calib_auto.git
cd basler_calib_auto
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

설치가 잘 됐는지 카메라 없이 확인합니다.

```powershell
.venv\Scripts\python -m pytest -q
```

마지막 줄에 `passed`만 나오면 정상입니다.

### 2-3. 이 PC에 맞게 설정 확인

| 파일 | 확인할 것 |
|---|---|
| `config/cameras/aca2500-14gm.yaml` | `lens.focal_length_mm`를 실제 렌즈 값으로. 다른 카메라 모델이면 이 파일을 복사해서 새 프로파일을 만들고 `config/app.yaml`의 `active_camera`를 바꿉니다 |
| `config/boards/checker_default.yaml` | 인쇄한 보드의 실제 칸 크기(`square_mm`) |
| `config/app.yaml` | `placeholder_cameras`(가상 카메라 목록)는 기본으로 비어 있어서 실제 카메라만 나옵니다. 카메라 없이 연습하려면 `serve --fake`로 실행하세요 |

### 2-4. 체커보드 만들기

```powershell
.venv\Scripts\python -m app.cli board-pdf
```

만들어진 PDF를 프린터 설정에서 "실제 크기(100%)"로 인쇄합니다 ("페이지에 맞춤"은 끄세요).

---

## 3. 카메라 연결과 네트워크 설정 (새 PC에서 처음 한 번)

### 3-1. 배선

```
PC 유선 랜 포트 ── [인젝터 DATA IN / LAN] ── 인젝터 ── [PoE OUT / DATA+POWER] ── 카메라
```

- 인젝터 방향이 바뀌면 카메라에 전원이 들어가지 않습니다.
- 카메라 뒤 LED가 초록색으로 켜지면 전원이 정상입니다.

### 3-2. 카메라용 IP 대역 정하기

카메라와 PC의 카메라용 랜 포트는 **같은 대역**이어야 하고, 이 대역은 PC가 이미 쓰는 다른 네트워크(공유기, 회사망, VPN)와
**겹치면 안 됩니다**. 먼저 PC가 쓰는 대역을 확인합니다.

```powershell
ipconfig
```

나온 IPv4 주소들과 겹치지 않는 대역을 고르세요. 예를 들어 공유기가 `192.168.0.x`나 `172.30.1.x`를 쓰고 있다면
카메라용으로 `192.168.10.x`를 쓰면 됩니다. 이 설명서는 아래 값을 예시로 씁니다.

| 장치 | IP | 서브넷 마스크 | 게이트웨이 |
|---|---|---|---|
| 카메라 | 192.168.10.2 | 255.255.255.0 | 0.0.0.0 (없음) |
| PC 카메라용 랜 포트 | 192.168.10.1 | 255.255.255.0 | 비움 |

> 주의: `100.64.x.x ~ 100.127.x.x` 대역은 Tailscale 같은 VPN이 쓰는 경우가 많습니다. 카메라에 이 대역 IP가 들어 있으면
> "socket operation on unreachable network" 오류가 나니 꼭 바꾸세요. 중고·다른 현장에서 쓰던 카메라는 예전 고정 IP가 남아 있는 경우가 많습니다.

### 3-3. PC 쪽 IP 설정

먼저 카메라가 꽂힌 랜 포트의 이름을 확인합니다 (한국어 Windows는 보통 `이더넷`, `이더넷 2` 등).

```powershell
Get-NetAdapter
```

카메라를 꽂았을 때 `Status`가 `Up`이 되는 유선 어댑터가 그것입니다. PowerShell을 **관리자 권한으로 실행**
(시작 버튼 오른쪽 클릭 → "터미널(관리자)")하고, `<어댑터 이름>`을 바꿔서 실행합니다.

```powershell
New-NetIPAddress -InterfaceAlias '<어댑터 이름>' -IPAddress 192.168.10.1 -PrefixLength 24
```

마우스로 하려면: 제어판 → 네트워크 및 공유 센터 → 어댑터 설정 변경 → 해당 어댑터 속성 → IPv4 →
"다음 IP 주소 사용" → IP `192.168.10.1`, 서브넷 `255.255.255.0`, 게이트웨이·DNS는 비움.

게이트웨이를 비워 두기 때문에 인터넷은 계속 Wi-Fi(또는 다른 랜)로 나갑니다.

### 3-4. 카메라 쪽 IP 설정

1. **pylon IP Configurator**를 실행합니다. 카메라가 목록에 보이면 (IP가 빨간색이어도 괜찮습니다) 선택합니다.
2. "Static IP"만 체크하고 (DHCP, LLA 해제) IP `192.168.10.2`, Subnet mask `255.255.255.0`, Gateway `0.0.0.0` 입력 → **Save**.
3. 목록에서 IP가 바뀌고 상태가 정상(초록)이 되면 끝입니다.

목록에 카메라가 아예 안 보이면: LED·인젝터 방향·케이블을 확인하고, Windows 방화벽이 pylon을 막고 있지 않은지 봅니다.

### 3-5. 연결 확인

**pylon Viewer를 닫은 상태에서** 실행합니다.

```powershell
.venv\Scripts\python -m app.cli devices
.venv\Scripts\python -m app.cli grab
```

카메라 모델·시리얼·IP가 나오고, `grab`이 사진 한 장을 저장하면 성공입니다.

### 3-6. (선택) 점보 프레임

켜지 않아도 동작하지만, 켜면 CPU 부담과 영상 끊김이 줄어듭니다. 랜 카드가 지원해야 하며, 관리자 PowerShell에서:

```powershell
Get-NetAdapterAdvancedProperty -Name '<어댑터 이름>' | Where-Object DisplayName -match 'Jumbo|점보'
Set-NetAdapterAdvancedProperty -Name '<어댑터 이름>' -DisplayName '점보 프레임' -DisplayValue '9014 Bytes'
```

(영문 Windows면 `'Jumbo Packet'`, 값 이름은 첫 줄 결과의 `ValidDisplayValues`에서 고릅니다.)
그 다음 카메라 프로파일의 `gige.packet_size`를 `8192`로 바꿉니다.

---

## 4. 서버 실행

```powershell
cd <설치 폴더>\basler_calib_auto
.venv\Scripts\python -m app.cli serve
```

- 실행하면 카메라를 찾아 자동으로 연결합니다.
- 이 PC의 브라우저에서 `http://localhost:8000` 으로 접속합니다.
- 끄려면 실행 창에서 `Ctrl+C`.

**카메라는 한 프로그램만 열 수 있습니다.** pylon Viewer를 켜 둔 채로 서버를 실행하면
"The device is controlled by another application" 오류가 납니다. Viewer를 닫고 화면에서 "연결"을 누르세요.

| 옵션 | 뜻 |
|---|---|
| `--host 127.0.0.1` | 이 PC에서만 접속 가능 (다른 기기 차단) |
| `--port 8080` | 포트 변경 |
| `--fake` | 실제 카메라 없이 합성 영상으로 연습 |
| `--no-connect` | 시작할 때 카메라에 자동 연결하지 않음 |

기본값은 `config/app.yaml`의 `server` 항목에 있습니다 (`host: 0.0.0.0`, `port: 8000`).

---

## 5. 같은 공유기에 연결된 다른 기기에서 보기

휴대폰, 태블릿, 다른 PC가 서버 PC와 **같은 공유기**에 연결돼 있으면 브라우저로 같은 화면을 보고 조작할 수 있습니다.
보드를 들고 카메라 앞에 서 있을 때 휴대폰으로 가이드를 보면 편합니다.

1. 서버를 `--host` 없이 실행합니다 (기본값 `0.0.0.0` = 다른 기기의 접속도 받음).
2. 서버 PC가 공유기에서 받은 IP를 확인합니다.

   ```powershell
   ipconfig
   ```

   Wi-Fi(또는 공유기에 연결된 유선 랜) 항목의 **IPv4 주소**를 봅니다. 예: `192.168.0.23`.
   카메라용 `192.168.10.1`이 아닙니다.
3. 다른 기기의 브라우저에서 `http://<그 IPv4 주소>:8000` 으로 접속합니다. 예: `http://192.168.0.23:8000`.

**방화벽 열기**: 다른 기기에서 접속이 안 되면 서버 PC의 관리자 PowerShell에서 8000번 포트를
같은 네트워크(공유기 안쪽)에만 열어 줍니다.

```powershell
New-NetFirewallRule -DisplayName 'basler_calib_auto 8000' -Direction Inbound -Protocol TCP -LocalPort 8000 -RemoteAddress LocalSubnet -Action Allow
```

처음 `serve`를 실행할 때 Windows가 "Python의 네트워크 접근 허용" 창을 띄우면 허용을 눌러도 됩니다.

**IP가 바뀌는 문제**: 공유기는 재부팅 등으로 PC의 IP를 바꿀 수 있습니다. 매번 같은 주소로 접속하려면
공유기 관리 페이지에서 이 PC에 고정 IP(DHCP 예약)를 지정하세요.

**주의 (보안)**: 이 웹 화면에는 로그인 기능이 없습니다. 같은 네트워크에 있는 사람은 누구나 촬영을 시작하거나
결과를 볼 수 있습니다. 카페·공용 Wi-Fi처럼 모르는 사람이 있는 네트워크에서는 `--host 127.0.0.1`로 실행하세요.

여러 기기에서 동시에 봐도 됩니다. 카메라는 서버 한 곳만 잡고, 영상은 모든 브라우저가 나눠 받습니다.

---

## 6. 화면 구성

위쪽 탭 3개: **촬영**, **결과**, **설정 보기**.

### 촬영 탭

| 영역 | 내용 |
|---|---|
| 카메라 | 카메라 목록, ↻(목록 새로고침), 연결, 연결 끊기. 연결되면 위쪽 칩에 모델·시리얼·fps 표시 |
| 가이드 촬영 | **카메라~보드 거리(cm)** 입력, 촬영 시작, 중지, 이 목표 건너뛰기, 지금 강제 촬영 |
| 판정 | 위치·기울기·수평·정지·선명 5가지 조건의 통과 여부 |
| 진행 지도 | 3×3 위치 × 5자세 = 45개 목표 중 어디를 찍었는지 |
| 지금 캘리브레이션 | 목표 장수 전이라도 최소 장수(15장) 이상이면 바로 계산 |

### 결과 탭

저장된 캘리브레이션 버전 목록과 상세 내용(카메라 행렬, 왜곡 계수, RMS, 사진별 오차, 제거된 사진, 사용한 설정).
할 수 있는 동작은 아래 셋뿐이고, 결과를 고치거나 지우는 기능은 없습니다.

- **이 버전을 사용**: 다른 프로그램이 쓸 기본 결과로 지정
- **다운로드**: zip 또는 calibration.yaml
- **왜곡 보정 미리보기**: 실시간 카메라 영상을 이 결과로 보정해서 보여줍니다. 다시 누르면 닫힙니다.

### 스테레오 탭 / 스테레오 결과 탭

리그(카메라 2대)를 연결해 두 화면 가이드로 촬영하고 계산합니다. 자세한 순서와 합격 기준은 `docs/STEREO_TEST_MANUAL.md` 를 보세요.

- 먼저 `config/rigs/<리그>.yaml` 에 왼쪽·오른쪽 카메라 **시리얼**을 적습니다 (비었거나 같으면 연결이 거절됨). 동기 방식 기본값은 `software` 입니다.
- 모노와 카메라는 동시에 쓸 수 없어서 전환할 때 확인 창이 뜹니다.
- "작업 거리"(cm)는 비워 두면 리그 설정의 범위를 씁니다.
- 영상이 안 들어오면 화면의 빨간 경고를 읽습니다. 재촬영이 필요하면 노란 상자에 위치가 나오고 그때 결과는 저장되지 않습니다.
- 스테레오 결과 탭은 읽기 전용이며 무결성 검사와 정렬(rectify) 미리보기를 볼 수 있습니다.

### 원본 쌍 저장 (스테레오 탭)

체커보드 없이 지금 보이는 좌우 영상을 축소·보정 없이 PNG 로 저장하고 `capture.yaml` 을 함께 기록합니다 (3D 복원 입력용). 장면 이름·패턴(켬/끔)·메모를 적고 "원본 쌍 저장". 기본 저장 위치는 `data/mavs_data/` 이며 `config/app.yaml` 의 `pairs_dir` 로 바꿉니다. 명령줄: `python -m app.cli stereo-pairs --scene scene_001 --pattern both`. 자세한 내용은 `docs/STEREO_TEST_MANUAL.md` 8b.

### 설정 보기 탭

카메라 프로파일, 보드, 촬영 기준값을 확인합니다. 값 수정은 `config/` 폴더의 YAML 파일에서 합니다.

---

## 7. 캘리브레이션 촬영 순서

1. **조명**: 보드가 밝고 고르게 보이도록 합니다. 영상이 어두우면 검출과 선명도 판정이 불안정해집니다.
   조리개를 열거나 조명을 추가하세요. 노출 시간(`exposure_us`, 기본 5ms)을 늘리면 손떨림 번짐이 커지므로 조명을 먼저 늘리는 게 좋습니다.
2. **거리 입력**: 가이드 촬영 카드의 거리 칸에 실제로 보드를 들 거리를 cm로 입력합니다 (기본 100cm).
   촬영 중에 바꿔도 0.5초 뒤 주황 가이드가 새 크기로 다시 그려집니다.
   너무 가까우면 기울인 보드가 화면에 다 들어가지 않으므로 최소 거리보다 가깝게는 입력할 수 없습니다
   (12mm 렌즈 + 9x6/25mm 보드 기준 약 58cm. 거리 칸에 마우스를 올리면 최소값이 보입니다).
3. **촬영 시작**을 누릅니다.
4. **주황 점선**에 보드를 맞춥니다.
   - 주황 점선: 다음에 보드를 놓을 위치와 기울기 (기울임 목표는 사다리꼴)
   - 청록 실선: 지금 검출된 보드. 조건이 다 맞으면 초록색이 됩니다.
   - 화면의 화살표와 안내 문구를 따라 옮기고, 빨간 모서리는 뒤로, 초록 모서리는 앞으로 기울입니다.
5. **멈춤**: 맞춘 상태로 약 0.3초 가만히 있으면 **자동으로 촬영**됩니다. 다음 목표가 바로 나옵니다.
6. 25장이 모이면 **자동으로 캘리브레이션**하고 결과를 저장합니다.
   재투영 오차가 큰 사진은 자동으로 빼고 다시 계산하며, 빠진 자리 때문에 화면에 빈 곳이 생기면
   그 목표를 빨간색으로 표시해 다시 찍게 합니다.

**잘 안 맞는 목표**는 "이 목표 건너뛰기"로 넘길 수 있습니다. 판정과 상관없이 찍으려면 "지금 강제 촬영"
(보드 전체가 검출돼 있어야 합니다).

### 자동 촬영 조건 (`config/calibration.yaml`)

| 조건 | 기준 | 설정 이름 |
|---|---|---|
| 위치 | 가이드와 겹침 ≥ 0.6 | `guide.min_iou` |
| 기울기 | 목표와 차이 ≤ 10° | `guide.max_tilt_err_deg` |
| 수평 | 화면 안 회전 ≤ 30° | `guide.max_roll_deg` |
| 정지 | 프레임 간 이동 < 4px, 4프레임 연속 | `capture.still_max_motion_px`, `capture.still_frames` |
| 선명 | 선명도 ≥ 25 | `capture.min_sharpness` |
| 거리 | 가이드 기본 거리 1000mm | `guide.working_distance_mm` |

설정 파일을 고친 뒤에는 서버를 다시 실행해야 적용됩니다.

### 합격 기준

- 최종 RMS 재투영 오차 ≤ **0.3px** (`acceptance.max_rms_px`)
- 화면 격자의 80% 이상을 보드가 덮음 (`coverage.min_coverage`)

RMS가 기준을 넘으면 결과는 저장되지만 "불합격"으로 표시됩니다. 아래 문제 해결을 참고해 다시 찍으세요.

---

## 8. 결과 파일

`data/results/<카메라 시리얼>/<날짜_시간>/` 에 버전별로 저장되고, 덮어쓰지 않습니다.

| 파일 | 내용 |
|---|---|
| `calibration.yaml` | 카메라 행렬(K), 왜곡 계수 (OpenCV FileStorage 형식) |
| `report.json` | 사진별 오차, 제거된 사진, 반복 기록, 사용한 프로파일·보드 |
| `manifest.json` | 파일 해시. 결과 파일을 손으로 고치면 불러올 때 오류가 납니다 |

촬영한 사진은 `data/captures/<날짜_시간>/`에 있고, 이상치로 빠진 사진은 그 안의 `rejected/`로 옮겨집니다.

---

## 9. 명령줄로 쓰기 (웹 화면 없이)

설치 폴더에서 실행합니다.

```powershell
.venv\Scripts\python -m app.cli devices                    # 카메라 검색
.venv\Scripts\python -m app.cli grab                       # 한 장 촬영
.venv\Scripts\python -m app.cli guided --distance 1000     # OpenCV 창 가이드 촬영 (거리 mm)
.venv\Scripts\python -m app.cli calibrate --images data\captures\<폴더>   # 찍어 둔 사진으로 다시 계산
.venv\Scripts\python -m app.cli board-pdf                  # 체커보드 PDF 만들기
```

`guided` 키: S 건너뛰기, SPACE 강제 촬영, C 지금 캘리브레이션, Q 종료.

---

## 10. 문제 해결

| 증상 | 원인과 해결 |
|---|---|
| 카메라가 목록에 없음 | LED가 꺼져 있으면 인젝터 방향과 전원 확인. 켜져 있으면 pylon IP Configurator로 카메라 IP 확인 후 3-2~3-4대로 맞추기 |
| "unreachable network" | 카메라 IP가 PC 카메라용 랜 포트와 다른 대역이거나 VPN 대역(100.x)과 겹침. 3-2~3-4대로 다시 설정 |
| "controlled by another application" | pylon Viewer 등 다른 프로그램이 카메라를 잡고 있음. 닫고 화면에서 "연결" |
| 촬영 중 "카메라 연결이 끊겼습니다" | 케이블이나 PoE 인젝터 전원이 빠짐. 다시 꽂으면 3초 간격으로 자동 재연결되고, 진행 중이던 촬영은 이어서 할 수 있음 |
| 카메라를 바꿀 때 "계산하지 않은 사진" 확인 창 | 중지한 세션의 사진이 남아 있다는 뜻. 계속하면 화면에서만 닫히고 사진 폴더는 남으므로 `app.cli calibrate --images <폴더>`로 나중에 계산 가능 |
| 화면이 바뀌었다는데 예전 그대로 | 브라우저 `Ctrl+F5` (강력 새로고침) |
| 가이드가 보드보다 너무 크거나 작음 | 거리 칸에 실제 거리를 입력. 그래도 다르면 렌즈 초점거리(`lens.focal_length_mm`) 확인 |
| "그대로 멈춤"에서 촬영이 안 됨 | 판정 칸에서 선명이 빨간색이면 조명을 밝히기. 정지가 빨간색이면 팔꿈치를 몸에 붙이거나 보드를 받침대에 올리기 |
| 보드가 검출되지 않음 | 보드 전체가 화면 안에 들어와야 함. 반사(번쩍임)가 없게 각도 조정, 조명 밝히기 |
| RMS가 0.3px를 넘음 | 손떨림·어두운 영상·휜 보드가 주원인. 보드를 단단한 판에 붙이고, 조명을 밝히고, 정지 기준(`still_max_motion_px`)을 2~3으로 낮춰 다시 촬영 |
| 영상이 끊기거나 깨진 프레임 | 점보 프레임 켜기(3-6), 또는 `gige.inter_packet_delay`를 올리기 |
| 다른 기기에서 접속 안 됨 | 같은 공유기에 연결됐는지, `ipconfig`로 PC IP가 바뀌지 않았는지, 서버를 `--host 127.0.0.1`로 띄우지 않았는지 확인. 그래도 안 되면 5장의 방화벽 규칙 추가 |
| `py` 명령이 없음 | Python 설치 시 "Add python.exe to PATH"를 체크하지 않았음. Python을 다시 설치하거나 `python -m venv .venv` 사용 |
| `pip install` 실패 | 인터넷 연결 확인. 회사망 프록시가 있으면 IT 담당자에게 pip 프록시 설정 문의 |
