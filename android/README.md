# MODD Android 앱

유튜브 일반 영상과 쇼츠에서 플레이어 영역을 캡처하는 Android 앱이다. 두 가지 모드로 동작한다.

- 탐지 모드: 기기에서 얼굴을 찾아 학생 모델(MobileNetV3-Large)로 판정하고 결과를 플레이어 위에 작게 띄운다.
- 수집 모드: PC 실험에 사용할 JPEG와 메타데이터를 저장한다. PC 영상 추론의 참조 구현은 [`model/`](../model/)에 있다.

## 탐지 흐름

1. 아래 캡처 흐름의 1~4단계로 깨끗한 프레임을 고른다.
2. ML Kit으로 가장 큰 얼굴을 찾아 박스 안쪽 15%를 잘라낸다. 검출은 긴 변 960px 축소본으로 하고 크롭은 원본 해상도에서 한다.
3. 224px로 줄여 ImageNet 정규화한 뒤 ONNX Runtime으로 raw logit을 구한다.
4. 기본 강화학습 정책은 프레임 logit, 얼굴 선명도·크기, 프레임 선명도를 사용해 판정을 내릴 시점을 결정한다. 연속 모드에서 약 200ms 간격으로 분석을 시도하고 'AI 의심', 'AI 미검출', '판단 어려움', '얼굴 없음'을 표시한다. 판정 구간이 끝나면 새 구간을 시작한다.

정책 파일을 불러오지 못하거나 `USE_RL_POLICY`를 끄면 고정 규칙을 사용한다. 초기에는 얼굴 logit 5개가 모이면 판정을 띄우고, 이후 상위 logit의 평균을 임계값 `0.4640940416336058`과 비교한다. 영상이 바뀌면 판정 상태를 초기화한다. 관련 설정은 `detect/DetectorConfig.kt`에 있다.

오버레이는 접근성 서비스의 창으로 띄우므로 별도 권한이 없고 터치는 유튜브로 전달된다. 오버레이도 화면 캡처에 찍히므로 글씨와 겹친 얼굴은 분석에서 제외한다.

Android와 PC는 각각 ML Kit과 MTCNN을 사용하므로 얼굴 박스와 영상 점수가 달라질 수 있다. 고정 규칙 임계값은 PC의 MTCNN 기준으로 보정된 값이다.

### 모델 갱신

저장소 루트에서 [ONNX 내보내기](../model/README.md#onnx-export)를 실행해 `android/app/src/main/assets/deepfake_mobilenetv3_large.onnx`를 갱신한다. 새 모델을 사용하려면 앱을 다시 빌드한다.

## 캡처 흐름

1. 접근성 서비스로 플레이어 영역, 광고, 컨트롤 노출과 쇼츠 전환을 확인한다.
2. MediaSession과 플레이어 UI에서 재생 상태와 영상 전환을 확인한다.
3. MediaProjection 프레임에서 플레이어를 자르고 레터박스를 제거한다.
4. 암전, 흐림, 중복과 낮은 해상도의 프레임을 제외한다.
5. 수집 모드에서는 영상별 세션에 JPEG, 프레임 정보와 모델 전처리 계약을 기록한다.

수집 모드에서 처음 45장은 150ms 간격으로 시도하며, 이후에는 1초부터 간격을 늘린다. 저장된 프레임이 30장에 도달하면 PC에서 처리를 시작할 수 있도록 `ready.json`을 생성한다. 영상당 최대 90장을 저장하며, 같은 영상을 계속 재생해도 수집을 다시 시작하지 않는다. 실제 저장 속도는 화면 갱신과 품질 필터에 따라 달라진다.

영상이 바뀌면 새 세션을 시작한다. 같은 영상의 화면 회전, 전체화면 전환과 뒤늦은 메타데이터 보완은 세션을 나누지 않는다. 쇼츠 전환 중에는 식별 정보가 안정될 때까지 캡처를 보류한다. 이 동작을 검증하는 회귀 테스트를 유지한다.

MediaSession이 재생 상태를 제공하지 않는 쇼츠는 화면에 보이는 플레이어와 재생 버튼 정보를 보조 신호로 사용한다. 명시적인 일시정지는 수집을 차단한다. 제목과 채널이 같고 스크롤 정보도 없는 영상은 구분에 한계가 있다.

## 사용 방법

1. 앱에서 접근성 서비스와 알림 접근 권한을 켠다.
2. 실시간 탐지 시작 또는 프레임 수집 시작을 누르고 화면 캡처를 허용한다.
3. 유튜브에서 영상이나 쇼츠를 재생한다. 탐지 모드에서는 플레이어 위쪽 가운데에 판정이 표시된다.
4. 수집 모드에서는 수집 중지 후 ZIP 내보내기로 데이터를 Download 폴더에 저장한다.

ADB로 직접 가져올 수도 있다.

```sh
adb pull /sdcard/Android/data/com.example.myapplication/files/captures
```

## 저장 형식

```text
captures/<세션>/
  meta.json        영상 정보, 수집 상태, 교사 모델 전처리 계약
  ready.json       30장 이상 확보 시 생성하는 처리 시작 마커
  frames.jsonl     파일명, 재생 위치, 품질 지표, 크롭 좌표
  frames/
    frame_00000.jpg
    frame_00001.jpg
```

JPEG의 긴 변은 최대 1080px이며 얼굴 크롭과 224px 변환은 PC에서 수행한다. 설정은 `capture/CaptureConfig.kt`에서 변경한다. 기본 저장 한도는 40개 세션과 총 1GB이며, 한도를 넘으면 오래된 세션을 정리한다.

## 주요 코드

| 코드 | 역할 |
|---|---|
| MainActivity | 권한 안내, 탐지와 수집의 시작과 중지, ZIP 내보내기 |
| FrameStorageService | 화면 캡처, 회전 대응, 크롭과 샘플링, 탐지 모드의 프레임 분석 |
| SharedContext | 서비스 간 상태 공유와 캡처 허용 조건 |
| YouTubeAccessibilityService / shortsAnalyzer | 플레이어 영역과 쇼츠 화면 탐색 |
| YouTubePlaybackTracker / PlaybackUiState | 재생 상태와 UI 신호 해석 |
| VideoIdentityTracker / ShortsIdentityTracker / ShortsScrollDetector | 영상 식별과 전환 감지 |
| capture/FrameQuality | 레터박스 제거와 프레임 품질 검사 |
| capture/FramePipeline / VideoSession | 영상별 프레임 저장과 메타데이터 기록 |
| capture/DatasetExporter | 저장 데이터 조회와 ZIP 내보내기 |
| detect/FaceCropper | ML Kit 얼굴 검출과 15% 안쪽 크롭 |
| detect/DeepfakeClassifier | 224px 변환, 정규화, ONNX Runtime 추론 |
| detect/RlVerdictPolicy / RlContinuousDisplay | 강화학습 정책으로 판정하고 연속 표시를 갱신 |
| detect/VerdictAggregator | 고정 규칙의 프레임 logit 집계와 판정 |
| detect/VerdictOverlay | 플레이어 위 판정 표시 |

## 빌드와 검증

Android SDK Platform 36.1과 Gradle 실행용 JDK 21을 설치한 뒤 `android/`에서 실행한다.

```powershell
./gradlew.bat :app:testDebugUnitTest :app:assembleDebug
```

APK는 `app/build/outputs/apk/debug/app-debug.apk`에 생성된다. 캡처 보류 원인과 프레임별 판정, 분석 시간은 다음 로그에서 확인할 수 있다.

```sh
adb logcat -s PixelAnalyzer
```
