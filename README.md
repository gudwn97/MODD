# MODD: 모바일 온디바이스 AI 기반 딥페이크 영상 탐지 시스템

**건국대학교 컴퓨터공학부 졸업프로젝트2(2026-2) 결과물**

MODD는 Android 기기에서 YouTube 일반 영상과 Shorts의 재생 화면을 분석하는 딥페이크 탐지 시스템입니다. 영상 프레임에서 얼굴을 찾고 MobileNetV3-Large 모델로 추론한 결과를 플레이어 위에 표시합니다. 화면 캡처부터 모델 추론과 결과 표시까지 기기에서 처리합니다.

## 팀원 및 담당

| 팀원 | GitHub | 담당 |
| --- | --- | --- |
| 강성진 | [@aprove012](https://github.com/aprove012) | **Android 앱과 온디바이스 연동** · YouTube 일반 영상·Shorts의 재생과 전환 감지, 화면 캡처와 프레임 품질 검사·저장, 얼굴 검출과 ONNX 추론 연동, ONNX 변환 스크립트 작성 |
| 김학건 | [@hakgeon](https://github.com/hakgeon) | **강화학습 기반 판정** · 모델 점수와 프레임 품질을 이용한 판정·보류 정책, 실시간 연속 판정 표시, Python 참조 결과와 Kotlin 구현의 일치 여부를 검증하는 테스트 |
| 안형주 | [@gudwn97](https://github.com/gudwn97) | **딥페이크 탐지 모델과 PC 추론** · ConvNeXt V2-Large 교사 모델 학습, MobileNetV3-Large 학생 모델과 최종 가중치 정리, Python 영상 추론·전처리 구현, 평가 코드 정리 |

## 주요 기능

- **실시간 탐지** · Android의 접근성 서비스와 MediaSession으로 재생 상태와 플레이어 영역을 파악합니다. MediaProjection으로 캡처한 프레임에서 ML Kit으로 얼굴을 찾고 ONNX Runtime으로 분석합니다. 기본 강화학습 정책은 연속 프레임의 모델 점수와 품질을 바탕으로 판정을 갱신합니다.
- **프레임 수집** · 품질 기준을 통과한 JPEG와 재생 위치 등의 메타데이터를 영상별로 저장합니다. 수집 결과는 앱에서 ZIP으로 내보낼 수 있습니다.
- **PC 모델 도구** · Python에서 로컬 영상 파일을 분석하고, PyTorch 가중치를 Android 앱에서 사용하는 ONNX 형식으로 변환할 수 있습니다.

화면에 표시되는 `AI 의심`과 `AI 미검출`은 화면에서 추출한 얼굴에 대한 모델 판정입니다. 얼굴이 보이지 않거나 화질이 낮으면 분석에 필요한 프레임을 확보하기 어려울 수 있습니다.

## Android 앱 실행

1. 저장소를 복제하고 Android Studio에서 `android/` 폴더를 엽니다. Windows에서는 한글이 포함되지 않은 경로에 복제합니다.

   ```bash
   git clone https://github.com/gudwn97/MODD.git
   cd MODD
   ```

2. Gradle JDK를 **JDK 21**로 설정하고 Android SDK Platform **36.1**을 설치합니다. Gradle 동기화 후 Android 7.0(API 24) 이상의 기기를 연결하고 `app`을 실행합니다. 앱은 기기에 **Frame Collector**로 표시됩니다.
3. 앱의 **접근성 서비스 설정**과 **알림 접근 권한 설정**에서 앱 권한을 켭니다. Android가 알림 표시 권한을 요청하면 허용합니다.
4. **실시간 탐지 시작**을 누르고 화면 캡처에 동의합니다. 공유 범위를 고를 수 있는 기기에서는 전체 화면을 선택합니다. YouTube 앱에서 영상이나 Shorts를 재생하면 플레이어 위에 판정이 표시됩니다.
5. 프레임을 수집하려면 **프레임 수집 시작**을 사용합니다. 수집을 마치면 **수집 데이터 ZIP으로 내보내기**를 눌러 기기의 Download 폴더에 저장합니다.

명령줄에서 단위 테스트와 디버그 빌드를 실행하려면 `android/`에서 다음 명령을 사용합니다. APK 경로는 `android/app/build/outputs/apk/debug/app-debug.apk`입니다.

```bash
# macOS / Linux
./gradlew :app:testDebugUnitTest :app:assembleDebug
```

```powershell
# Windows PowerShell
.\gradlew.bat :app:testDebugUnitTest :app:assembleDebug
```

## PC에서 영상 분석

저장소 루트에서 Python 3.10 가상환경을 만들고 의존성을 설치합니다. `sample.mp4`를 분석할 로컬 영상 경로로 바꿉니다.

```bash
python -m venv .venv
```

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m pip install -r model/requirements.txt
.\.venv\Scripts\python.exe model/scripts/run_video.py sample.mp4
```

```bash
# macOS / Linux
.venv/bin/python -m pip install -r model/requirements.txt
.venv/bin/python model/scripts/run_video.py sample.mp4
```

## 저장소 구조

| 위치 | 내용 |
| --- | --- |
| [`android/`](android/) | Kotlin Android 앱, 프레임 캡처·탐지 코드, ONNX 모델, 강화학습 정책, Android 테스트 |
| [`model/`](model/) | Python 참조 추론, ONNX 변환, PyTorch 가중치, 초기 교사 모델 실험 코드 |

세부 구현과 수집 데이터 형식은 [Android 문서](android/README.md), 모델 입력·출력과 ONNX 갱신 방법은 [모델 문서](model/README.md)를 참고하세요.

원본 `aprove012/deepfake_finder`의 Android 앱(`00da866`)과 PC 모델 도구(`642c270`)를 이 저장소의 `main`에 정리했습니다.
