# Raspberry Pi 단일 카메라 얼굴 인증

Pi 5용 독립 실행 폴더입니다. `5-result`나 `임시통합` 폴더가 없어도 이 폴더만으로
설치·등록·인증할 수 있습니다. 기존 실행본에서 Face Mesh·SFace 임베딩·무작위
얼굴 회전 검사를 포함한 소스와 설정을 가져왔습니다.

## 설치와 실행

지원 환경: **64비트 Raspberry Pi OS / Python 3.13.5 이상인 3.13 계열**,
glibc 2.28 이상. MediaPipe 1.2.3의 공식 Linux ARM64 배포 파일을 사용합니다.
Python 3.11/3.12, 3.13.4 이하, 3.14와 32비트 OS는 이 실행본의 설치 대상이
아니며, 설치 스크립트가 시스템 변경 전에 안내하고 중단합니다.

저장소 최상위에서:

```bash
cd "6. rasberry pi"
bash setup_pi.sh
bash run_pi.sh check --camera 0
bash run_pi.sh
```

설치에는 인터넷과 시스템 패키지 설치 권한이 필요합니다. 설치 스크립트는
Picamera2/libcamera·GPIO·음성 구성 요소와 `.venv-pi313` 가상환경, Python 패키지,
YuNet/SFace/Face Landmarker 모델을 준비하고 모델 실행을 점검합니다.
카메라는 설치 중 켜지지 않으며, 위 카메라 점검 또는 앱의 카메라 시작으로
명시적으로 사용합니다. `.sh` 파일은 LF 줄바꿈을 유지합니다.

화면이 있으면 `run_pi.sh`가 GUI를 실행합니다. **사용자 등록** 탭에서 이름을
입력하고 15개의 선명한 얼굴 샘플을 등록한 뒤 **인식·기록** 탭을 사용하세요.
화면이 없으면 먼저 다음 명령으로 등록하고 콘솔 인증을 실행합니다.

```bash
bash run_pi.sh enroll --name "홍길동"
bash run_pi.sh run
```

추가 명령:

```bash
bash run_pi.sh gui                       # GUI 명시 실행
bash run_pi.sh run --no-gpio --no-voice   # GPIO/음성 없이 시험
bash run_pi.sh users                     # 등록 목록
bash run_pi.sh delete --name "홍길동"    # 지정한 등록 삭제
bash run_pi.sh check --models            # 모델 실행 점검
bash run_pi.sh test                      # 테스트 (화면 없으면 GUI 테스트만 생략)
```

스크립트는 호출 위치와 관계없이 이 폴더를 기준으로 실행합니다.
`PYTHON_BIN`으로 설치 Python을 지정할 수 있지만 apt의 Picamera2/libcamera를
불러올 수 있는 인터프리터여야 합니다. 가상환경 위치를 바꾸려면 설치와 실행
양쪽에 같은 `FACE_ACCESS_VENV`를 지정하세요. Windows 가상환경은 복사하지
않습니다. 이전 Python용 `.venv-pi`는 자동 재사용하지 않습니다.

Python 3.13.5가 별도 이름으로 설치되어 있다면 다음처럼 지정하세요.

```bash
PYTHON_BIN=python3.13 bash setup_pi.sh
```

선택한 Python과 apt 시스템 Python은 모두 3.13이어야 합니다. Python만
수동으로 올리고 libcamera/Picamera2가 3.11용으로 남아 있으면 동작하지
않습니다. 설치 시 선택한 Python에서 해당 모듈을 직접 불러와 확인합니다.
Python 3.13 환경에 맞는 OS 패키지를 사용하세요.

## RGB LED와 부저 배선 및 점검

전원 케이블을 뽑고 배선하세요. 부품이 보이는 면에서 큰 USB 포트와 랜 포트가
아래, GPIO 헤더가 오른쪽에 오게 두면 헤더 맨 위의 보드 안쪽 핀이 1번입니다.
안쪽 줄은 홀수, 오른쪽 테두리 줄은 짝수입니다.
[라즈베리파이 공식 핀 배열](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#pin-layout)

| 장치 단자 | Pi 물리 핀 | 용도 |
| --- | --- | --- |
| RGB R | 11번 | GPIO17 |
| RGB G | 13번 | GPIO27 |
| RGB B | 18번 | GPIO24 |
| RGB GND | 14번 | 접지 |
| 부저 제어 신호 (`OUT`이 제어 입력으로 확인된 경우) | 15번 | GPIO22 |
| 부저 VCC (3.3V 동작이 확인된 경우) | 17번 | 3.3V 전원 |
| 부저 GND | 20번 | 접지 |

GND가 공통인 일반 4핀 RGB LED에는 R·G·B마다 전류 제한 저항을 하나씩 넣으세요.
색마다 저항이 내장된 3.3V GPIO 호환 RGB 모듈은 표대로 연결할 수 있습니다.

`Digital Buzzer Module V2.0`이라는 표기만으로는 전원 사양과 `OUT`의 방향을
확정할 수 없습니다. **3.3V 전원 및 제어 신호를 지원하고 `OUT`이 부저의 제어
입력임이 확인된 경우** 표대로 연결하세요. 사양을 확인하기 전에는 부저 연결을
보류하세요. Pi의 GPIO 신호 핀에는 5V를 인가하면 안 됩니다.

배선 후 인증 프로그램을 종료한 상태에서 `6. rasberry pi` 폴더에서 실행하세요.
GPIO 패키지가 없다면 `sudo apt install python3-gpiozero python3-lgpio`로 설치하세요.

```bash
python3 gpio_test.py led      # 빨강 → 초록 → 파랑, 각각 1초
python3 gpio_test.py buzzer   # 0.25초씩 두 번 울림
```

점검 프로그램은 `set5.json`의 GPIO 번호, LED 극성, 부저 종류를 사용합니다.
기본 부저 설정은 HIGH 신호에 반응하는 능동형(`active`)입니다. 수동형(`passive`)으로
설정하면 2kHz 신호를 사용합니다. 동작이 끝나거나 Ctrl+C를 누르면 출력을 끕니다.

## 인증 흐름과 설정

```text
YuNet 절전 대기 (320×180 / 5FPS)
  → 활성 영상 (640×480 / 목표 20FPS)
  → 정면 임베딩으로 본인 확인
  → 정면 → 무작위 좌/우 → 정면 → 무작위 좌/우 → 정면
  → 최종 본인 재확인 → 인증된 얼굴 기록 → 5단계 결과 처리
```

Face Mesh는 활성 인증에서만 실행하며 생성한 모델은 재사용합니다. 동작 중
임베딩은 기본 0.3초 간격으로 검사하고 마지막 정면에서는 매 프레임 확인합니다.
회전 중에는 standby의 정면 조건을 적용하지 않습니다. 얼굴 소실·여러 얼굴·
추적 단절·사람 변경·시간 초과는 실패 처리하며, 성공 결과는 한 번만 전달합니다.
탭이나 기준값 변경 시 이전 인증 세션은 폐기합니다.

- `stages/set1.json`: 절전 검출과 촬영 준비 조건.
- `stages/liveness.json`: 회전 각도, 유지 시간, 검사 제한 시간. 기본 단계당
  7초·전체 25초, 자세 유지 최소 3프레임·0.25초입니다.
- `set5.json`: GPIO 핀, 실패 횟수, 수동 개방과 음성 설정. 실제 배선에 맞춰 수정하세요.

좌우는 미리보기 화면을 기준으로 안내합니다. 기기에서 요청 방향이 반대라면
`yaw_sign`을 `-1`로 바꾸세요. 각도·시간은 실기기에서 조정할 시작값입니다.
등록은 신뢰할 수 있는 운영자가 직접 하는 절차이며, 등록 화면에서 출입
처리를 하지 않습니다. 기존 수동 개방 정책은 `set5.json`에 따릅니다.

## 데이터와 모델

등록·관측 DB는 이 폴더의 `stages/data/faces.sqlite3`, 보안 로그와 결과 사진은
`logs/`, 다운로드 모델은 `stages/models/`에 생성됩니다. 기존 `5-result`의
등록 데이터는 자동으로 복사하거나 합치지 않습니다. 얼굴 DB, 로그, 모델,
가상환경과 캐시는 Git에서 제외합니다. 모델의 버전·해시·라이선스 안내는
`stages/THIRD_PARTY.md`를 참고하세요.

`5-result.py`는 기존 5단계 결과 처리 모듈 이름이며, 이 폴더에 포함되어 있어
다른 폴더의 파일을 불러오지 않습니다.

## 검증 범위

2026-11-26 검증 결과:

- Windows Python **3.13.5**에서 핵심 검사 33개 통과. 실제 YuNet/SFace/
  MediaPipe 1.2.3을 로드하고 정지 이미지 반복 입력이 동작 시간 초과로
  거절되며 관측 DB에 저장되지 않는 것을 확인했습니다.
- Windows Python 3.13.14의 별도 환경에서 GUI·카메라 정리 포함 전체 테스트
  **43개 통과**, 패키지 의존성 검사와 Bash 문법 검사 통과.
- Python 3.13.5 / Linux ARM64 패키지 조합은 교차 의존성 해석으로 확인했습니다.
- 가상환경·실행 폴더의 공백과 한글 이름 전달을 검사합니다. Pi 실기기
  촬영·성능·전력은 아직 검증하지 않았습니다.

Face Mesh 좌표는 RGB 영상에서 추정한 값이며 실제 깊이 측정이 아닙니다.
무작위 동작 검사는 기울인/구부린 사진, 동작별 재생 영상, 실시간 합성이나
마스크를 차단한다고 보장하지 않습니다. 실제 기기에서 정상 이용자와
사진·화면·영상 공격을 시험한 뒤 사용하세요.
